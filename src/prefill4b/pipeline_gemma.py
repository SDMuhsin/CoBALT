"""prefill4b for Gemma3 text (MedGemma-27B, gemma-3-4b) on CBK1 artifacts with BLK1632_4 / DENSE4 matrices.

    p = PrefillGemma(packed_dir, config_dir, max_tokens=512)
    logits = p.prefill(ids)              # fp32 [vocab], last position; CUDA-graph replay after the first call

The DENSE4 prefill stack with the pieces shared with the llama stack:
the exact BLK1632_4 -> DENSE4 expansion streamed one layer ahead into a 2-slot scratch ring (`weights="stream"`, default;
"resident" / "inloop" as in pipeline_llama.py), the m-tile-fastest CTA raster, the 3-stage PS pipeline, K/V written straight
into the decode megakernel's cache layout (`kv=(runner.kcache, runner.vcache)` -> `KernelRunner.prefill_fast`).
Numerics are `ref_gemma3.py` op by op (the (1 + w) norms, QK-norm, dual RoPE, GeGLU, bf16(sqrt(H)) embedding scale, tied
head).
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prefill4b.build import ext as build_ext          # noqa: E402
from prefill4b import gemm as G                        # noqa: E402
from prefill4b.pipeline_llama import PrefillLlama, LAYOUT_DENSE4, LAYOUT_BLK1632_4, MATS, BM   # noqa: E402
from cobaltkernel import arch                          # noqa: E402

NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
         "self_attn.q_norm", "self_attn.k_norm")


class PrefillGemma(PrefillLlama):
    def __init__(self, packed_dir, config_dir, max_tokens=512, device="cuda", use_graph=True, prescale=2,
                 down_splits=2, prescale_gateup=0, kv=None, weights="stream", blobs=None, codebook="magic"):
        self.prescale = int(prescale)
        self.prescale_gateup = int(prescale_gateup)
        assert weights in ("stream", "resident", "inloop")
        self.weights_mode = weights
        os.environ.setdefault("P4_FLAGS", "-DP4_STAGES_PS=3")
        self.ext = build_ext()
        self.dev = device
        cfg = json.load(open(os.path.join(config_dir, "config.json")))
        assert arch.family_of(cfg) == "gemma3"
        self.cfg = cfg
        self.H = cfg["hidden_size"]; self.L = cfg["num_hidden_layers"]; self.nq = cfg["num_attention_heads"]
        self.nkv = cfg["num_key_value_heads"]; self.D = cfg["head_dim"]; self.I = cfg["intermediate_size"]
        self.V = cfg["vocab_size"]; self.eps = cfg.get("rms_norm_eps", 1e-6)
        self.window = arch.sliding_window(cfg)
        self.layer_types = arch.layer_types(cfg)
        self.attn_scale = arch.attn_scale(cfg)
        self.embed_scale = arch.flags(cfg)["embed_scale"]
        self.max_tokens = max_tokens
        self.Mp = (max_tokens + BM - 1) // BM * BM
        self.codebook = G.CB_MAGIC if codebook == "magic" else G.CB_LUT
        self.lut = None if codebook == "magic" else G.INT4.lut256(device)
        self.use_graph = use_graph
        self.down_splits = down_splits
        self.kv_external = kv is not None
        self.raster = int(os.environ.get("P4_RASTER", 1))
        self.slots = 2 * torch.cuda.get_device_properties(device).multi_processor_count
        eb = os.environ.get("P4_EXPAND_BLOCKS", "0")
        self.expand_blocks = int(eb[:-1]) * (self.slots // 2) if eb.endswith("x") else int(eb)
        self.split_override = {}
        for kv_ in os.environ.get("P4_SPLITS", "").split(","):
            if ":" in kv_:
                k_, v_ = kv_.split(":"); self.split_override[k_] = int(v_)
        self._load(packed_dir, blobs)
        self._alloc(kv)
        self.graph = None
        self.graph_key = None
        self.prio = int(os.environ.get("P4_SIDE_PRIO", 1))
        self.side = torch.cuda.Stream(device=device, priority=0)
        self.main = torch.cuda.Stream(device=device, priority=-1) if self.prio else None
        self.ev_exp = [torch.cuda.Event(), torch.cuda.Event()]
        self.ev_use = [torch.cuda.Event(), torch.cuda.Event()]
        self._flex = None
        self._bm_T = None

    # ------------------------------------------------------------------ weights
    def _load(self, packed_dir, blobs):
        man = json.load(open(os.path.join(packed_dir, "manifest.json")))
        assert man["fuse_qkv"] and man["fuse_gateup"] and not man.get("lm_head"), "fused qkv/gateup + tied head"
        dev = self.dev

        def blob(name):
            with open(os.path.join(packed_dir, name), "rb") as f:
                b = f.read()
            return torch.frombuffer(bytearray(b), dtype=torch.uint8).to(dev)

        self.blobs = {} if blobs is None else blobs

        def get_blob(key, fname):
            if key not in self.blobs:
                self.blobs[key] = blob(fname)
            return self.blobs[key]

        def mat(b, e, nm=None, sz=True):
            A = e["arrays"]; N, K, Gn = e["K"], e["N"], e["N"] // 128
            lay = e["layout"]
            assert lay in (LAYOUT_DENSE4, LAYOUT_BLK1632_4), f"{nm}: layout {e.get('layout_name', lay)} not served"
            stride = K // 2 if lay == LAYOUT_DENSE4 else K * 3 // 8
            data = b[A["data"]["off"]: A["data"]["off"] + N * stride].view(N, stride)
            scale = b[A["scale"]["off"]: A["scale"]["off"] + N * Gn * 2].view(torch.float16).view(N, Gn)
            zero = b[A["zero"]["off"]: A["zero"]["off"] + N * Gn].view(N, Gn)
            ps = self.prescale_gateup if nm == "gateup" else self.prescale
            d = {"N": N, "K": K, "layout": lay, "packed": data, "scale": scale.contiguous(), "zero": zero.contiguous(), "ps": ps}
            if "col_scale" in A and A["col_scale"]["bytes"]:
                ncs = A["col_scale"]["bytes"] // 2
                d["cs"] = b[A["col_scale"]["off"]: A["col_scale"]["off"] + ncs * 2].view(torch.float16).view(-1, K).contiguous()
            return d

        eb = get_blob("embed", man["embed"]["file"])
        self.emb = mat(eb, man["embed"], sz=False)
        assert self.emb["layout"] == LAYOUT_DENSE4 and self.emb["K"] == self.H and self.emb["N"] >= self.V and "cs" not in self.emb
        self.emb["data"] = self.emb["packed"]
        self.head = self.emb                                  # tied
        mb = blob(man["misc"]["file"])
        self.norms = {}
        for name, e in man["misc"]["arrays"].items():
            n = e["bytes"] // 4
            self.norms[name] = mb[e["off"]: e["off"] + e["bytes"]].view(torch.float32)[:n].to(torch.bfloat16).contiguous()
        del mb
        self.layers = []
        self.any_blk = False
        for i, lay in enumerate(man["layers"]):
            b = get_blob(i, lay["file"])
            mm = lay["matrices"]
            d = {nm: mat(b, mm[nm], nm) for nm in MATS}
            assert d["qkv"]["cs"].shape[0] == 3 and d["gateup"]["cs"].shape[0] == 2
            assert mm["qkv"]["row_ranges"]["q_proj"] == [0, self.nq * self.D]
            for nm in NORMS:
                d[nm] = self.norms[f"{i}.{nm}"]
            d["down_cs0"] = d["down_proj"]["cs"][0].contiguous()
            for nm in MATS:
                self.any_blk |= d[nm]["layout"] == LAYOUT_BLK1632_4
            self.layers.append(d)
        self.final_norm = self.norms["model.norm"]
        rp = arch.rope_params(self.cfg)
        self.inv_freq = {}
        for lt, params in rp.items():
            base = float(params["rope_theta"])
            inv = 1.0 / (base ** (torch.arange(0, self.D, 2, dtype=torch.float32) / self.D))
            if params.get("rope_type", "default") == "linear":
                inv = inv / float(params["factor"])
            else:
                assert params.get("rope_type", "default") == "default", params
            self.inv_freq[lt] = inv.to(dev).contiguous()
        self.ones_cs = torch.ones(1, self.H, dtype=torch.float16, device=dev)
        self._setup_weight_modes()

    # ------------------------------------------------------------------ forward
    def _attention(self, T, li, pos0):
        q = self.qkv[:T, : self.nq * self.D].view(T, self.nq, self.D).transpose(0, 1).unsqueeze(0)
        k = self.kcache[li, :, pos0: pos0 + T].unsqueeze(0)
        v = self.vcache[li, :, pos0: pos0 + T].unsqueeze(0)
        if self.layer_types[li] == "sliding_attention" and T > self.window:
            # sliding window active: flex_attention with a causal+window block mask
            if self._flex is None:
                from torch.nn.attention.flex_attention import flex_attention
                self._flex = torch.compile(flex_attention, dynamic=False)
            return self._flex(q, k, v, block_mask=self._block_mask(T), scale=self.attn_scale, enable_gqa=True)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale, enable_gqa=True)

    def _block_mask(self, T):
        if self._bm_T != T:
            from torch.nn.attention.flex_attention import create_block_mask
            W = self.window
            self._bm = create_block_mask(lambda b, h, qi, ki: (ki <= qi) & (qi - ki < W), 1, 1, T, T, device=self.dev)
            self._bm_T = T
        return self._bm

    def _forward(self, T, pos0=0, stamp=None):
        ext = self.ext
        S = (lambda name, fn: fn()) if stamp is None else stamp
        cur = torch.cuda.current_stream()
        stream = self.ring is not None
        if stream:
            self.ev_use[0].record(cur); self.ev_use[1].record(cur)
            with torch.cuda.stream(self.side):
                self.side.wait_event(self.ev_use[0])
                self._expand_layer(0)
                self.ev_exp[0].record(self.side)
        L0 = self.layers[0]
        Mp = self.Mp
        sq = self._pick_splits("qkv", L0["qkv"]["N"], L0["qkv"]["K"], Mp)
        so = self._pick_splits("o_proj", L0["o_proj"]["N"], L0["o_proj"]["K"], Mp)
        sd = self._pick_splits("down_proj", L0["down_proj"]["N"], L0["down_proj"]["K"], Mp)
        self.splits_used = (sq, so, sd)
        qkv_part = self.qkv_part[: sq * Mp].view(sq, Mp, -1) if sq > 1 else None
        ob_part = self.ob_part[: so * Mp].view(so, Mp, -1) if so > 1 else None
        part = self.part[: sd * Mp].view(sd, Mp, -1)
        S("embed+norm", lambda: (ext.embed(self.ids, self.emb["data"], self.emb["scale"], self.emb["zero"], self.h, self.embed_scale),
                                 ext.row_op(self.h, None, L0["input_layernorm"], self.h, L0["qkv"]["cs"], self.A3, self.As3, self.eps)))
        for li, Ld in enumerate(self.layers):
            if stream:
                cur.wait_event(self.ev_exp[li & 1])
                if li + 1 < self.L:
                    with torch.cuda.stream(self.side):
                        self.side.wait_event(self.ev_use[(li + 1) & 1])
                        self._expand_layer(li + 1)
                        self.ev_exp[(li + 1) & 1].record(self.side)
            qkv = Ld["qkv"]
            seg = [self.nq * self.D, (self.nq + self.nkv) * self.D, qkv["N"]]
            if sq == 1:
                S("qkv", lambda: G.run(ext, [self.A3[0], self.A3[1], self.A3[2]], [self.As3[0], self.As3[1], self.As3[2]], seg,
                                       self._w(li, "qkv"), self._sz(li, "qkv"), self.qkv, G.MODE_BF16, 1, self.codebook, self.lut,
                                       prescale=self.prescale, raster=self.raster, zero=qkv["zero"]))
            else:
                S("qkv", lambda: (G.run(ext, [self.A3[0], self.A3[1], self.A3[2]], [self.As3[0], self.As3[1], self.As3[2]], seg,
                                        self._w(li, "qkv"), self._sz(li, "qkv"), qkv_part, G.MODE_PARTIAL, sq, self.codebook, self.lut,
                                        prescale=self.prescale, raster=self.raster, zero=qkv["zero"]),
                                  ext.sum_partials(qkv_part, self.qkv)))
            S("rope+kv", lambda: ext.qk_rope(self.qkv, Ld["self_attn.q_norm"], Ld["self_attn.k_norm"],
                                             self.inv_freq[self.layer_types[li]], self.kcache[li], self.vcache[li],
                                             T, self.nq, self.nkv, self.D, self.eps, pos0, 0))
            box = {}
            S("attn", lambda: box.__setitem__("o", self._attention(T, li, pos0)))
            ao = box["o"].transpose(1, 2).reshape(T, self.nq * self.D)
            o = Ld["o_proj"]
            S("o_scale", lambda: ext.row_op(ao, None, None, self.h, o["cs"], self.Ao, self.Aso, self.eps))
            o_out = self.ob if so == 1 else ob_part
            S("o_proj", lambda: G.run(ext, [self.Ao[0]], [self.Aso[0]], [o["N"]], self._w(li, "o_proj"), self._sz(li, "o_proj"), o_out,
                                      G.MODE_BF16 if so == 1 else G.MODE_PARTIAL, so, self.codebook, self.lut,
                                      prescale=self.prescale, raster=self.raster, zero=o["zero"]))
            gu = Ld["gateup"]
            # h = bf16(h + rmsnorm(o, post_attn)); A2 = cs_gate/up * rmsnorm(h, pre_ff)
            S("post_attn+pre_ffn", lambda: ext.row_op(o_out, Ld["post_attention_layernorm"], Ld["pre_feedforward_layernorm"],
                                                      self.h, gu["cs"], self.A2, self.As2, self.eps))
            S("gateup", lambda: G.run(ext, [self.A2[0], self.A2[1]], [self.As2[0], self.As2[1]], [gu["N"]], self._w(li, "gateup"),
                                      self._sz(li, "gateup"), self.act, G.MODE_GEGLU, 1, self.codebook, self.lut, Ld["down_cs0"],
                                      prescale=self.prescale_gateup, raster=self.raster, zero=gu["zero"]))
            if not self.prescale:
                S("asum_down", lambda: ext.asum_of(self.act, self.Asd))
            dn = Ld["down_proj"]
            S("down", lambda: G.run(ext, [self.act], [self.Asd], [dn["N"]], self._w(li, "down_proj"), self._sz(li, "down_proj"), part,
                                    G.MODE_PARTIAL, sd, self.codebook, self.lut, prescale=self.prescale, raster=self.raster,
                                    zero=dn["zero"]))
            if li + 1 < self.L:
                Ln = self.layers[li + 1]
                S("post_ffn+next_norm", lambda: ext.row_op(part, Ld["post_feedforward_layernorm"], Ln["input_layernorm"], self.h,
                                                           Ln["qkv"]["cs"], self.A3, self.As3, self.eps))
            else:
                S("post_ffn+next_norm", lambda: ext.row_op(part, Ld["post_feedforward_layernorm"], self.final_norm, self.h,
                                                           self.ones_cs, self.hn, self.hn_as, self.eps))
            if stream:
                self.ev_use[li & 1].record(cur)
        S("lm_head", lambda: ext.lm_head(self.hn[0, T - 1], self.emb["data"], self.emb["scale"], self.emb["zero"], self.logits))

    @torch.no_grad()
    def prefill(self, ids, pos0=0, graph=None):
        T = len(ids)
        assert 0 < T <= self.max_tokens and pos0 + T <= self.Tcap
        assert pos0 == 0, "chunked prefill (pos0 > 0) needs an offset causal mask: not wired"
        self.ids.zero_()
        self.ids[:T].copy_(torch.as_tensor(ids, dtype=torch.int32))
        use_graph = self.use_graph if graph is None else graph
        if not use_graph:
            self._forward(T, pos0)
            return self.logits
        key = (T, pos0)
        if self.graph is None or self.graph_key != key:
            self.graph = None
            s = self.main or torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._forward(T, pos0)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=self.main):
                self._forward(T, pos0)
            self.graph, self.graph_key = g, key
        self.graph.replay()
        return self.logits
