"""prefill4b for the llama family (Mistral / Llama: BioMistral-7B): whole-prompt prefill on a CBK1 artifact.

    p = PrefillLlama(packed_dir, config_dir, max_tokens=512)
    logits = p.prefill(ids)              # fp32 [vocab] at the last position; CUDA-graph replay after the first call

Weights.  The shipped BioMistral artifact is BLK1632_4 (CoBALT-16:32, 3.19 bpw).  Prefill is compute-bound, not
byte-bound (the in-loop 16:32 expansion cost the cooperative prefill kernel 3.7 % *against* dense at 24 % fewer bytes),
so this stack runs the DENSE4 tensor-core GEMM of gemm_w4.cu on an EXACT dense expansion of the 16:32 planes: a pruned
position receives the group's integer zero code and dequantises to exactly 0.  Two ways to hold that expansion:

    weights="stream"   (default) the packed planes stay the only resident copy of the model (shared with the decode
                       megakernel); layer l+1 is expanded into a 2-slot scratch ring (~110 MB per slot for the 7B) on a
                       side stream while layer l's GEMMs run.  Memory cost: the ring.  Captured in the CUDA graph.
    weights="resident" every matrix expanded once at load (+3.65 GB for the 7B).  The upper bound / debugging aid.
    weights="inloop"   MEASURED NEGATIVE (kept for the record): the GEMM stages the planes and expands each k-tile in
                       shared memory (gemm_w4.cu BLK).  Bit-identical outputs, but 0.56-0.63x the dense GEMM on every
                       shape: the mainloop is issue-bound, so the ~120 extra ALU per thread per k-tile show
                       up almost 1:1.  A producer-warp (warp-specialised) expansion is the open follow-up.

    MEASURED (2g, T=512 / T=128): resident 51.6 / 21.0 ms; stream 56.2 / 27.4 ms; the streamed expansion kernel is
    DRAM-bound (203 MB per layer, 8.4 ms serial for 32 layers) and overlaps the GEMMs poorly (skipping it with the
    stream structure intact gives 51.4 / 21.2 ms = resident).

Numerics follow src/cobaltkernel/ref_llama.py op by op: RMSNorm = bf16(bf16(x * rsqrt(mean + eps)) * w), RoPE in bf16
with bf16 cos/sin, bf16 residual adds, SwiGLU = bf16(bf16(silu(g)) * u), untied lm_head, no embedding scale.
Attention = torch SDPA (flash, GQA) with a causal mask: Mistral's uniform sliding window (4096) is only reached by prompts
longer than it, which this stack refuses (asserted) rather than silently mis-masks.

Offset prefill (pos0 > 0, appending T tokens after pos0 cached positions; the prompt-cache suffix path).  RoPE at
absolute positions pos0..pos0+T-1, KV written at pos0.., and the T queries attend over all pos0+T keys of the shared
cache (keys < pos0 fully visible, causal among the new ones), so prefill(a) then prefill(b, pos0=len(a)) fills the
same cache as prefill(a + b).  The graph is POSITION-INDEPENDENT: {pos0, T} live in a device tensor read by the
RoPE/KV kernel, the attention's cu_seqlens and the last-row gather, and the graph is keyed only on (Mt = T rounded up to 64,
S = pos0 + T rounded up to 256 keys), so a fixed system prompt followed by 1..64-token suffixes replays ONE graph.
Attention there is FlashAttention-2 varlen with device cu_seqlens (bottom-right causal, native GQA): its rows are
bit-identical to the one-shot flash call, so split == one-shot exactly (see _attention_offset).  pos0 = 0 keeps the original path
(flash, is_causal, graph keyed on T).  Graphs are kept in an LRU of P4_GRAPH_CACHE (default 4) entries.
Every op runs on Mt = roundup(T, 64) rows (views of the max_tokens buffers), so max_tokens is only a capacity.
Mistral's sliding window: pos0 + T <= window is asserted (no SWA masking is implemented).

KV.  K (post-RoPE) and V are written straight into the decode megakernel's cache layout for M = 1
([L][n_kv][max_ctx][D], pf::kv_off with B = 1): pass kv=(runner.kcache, runner.vcache) and the decode kernel continues
from this prefill with no copy (KernelRunner.prefill_fast).
"""
import json
import os
import sys
from collections import OrderedDict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prefill4b.build import ext as build_ext          # noqa: E402
from prefill4b import gemm as G                        # noqa: E402

BM = 64          # the GEMM's M tile; T is padded up to a multiple of it
LAYOUT_DENSE4, LAYOUT_BLK1632_4 = 1, 6
MATS = ("qkv", "o_proj", "gateup", "down_proj")


class PrefillLlama:
    def __init__(self, packed_dir, config_dir, max_tokens=512, device="cuda", use_graph=True, prescale=2,
                 down_splits=2, prescale_gateup=0, kv=None, weights="stream", blobs=None, codebook="magic"):
        # down_splits: fixed split-K factor for down_proj (0 = pick by wave efficiency per T).  MEASURED (2g, T=128/512):
        # split-K on qkv / o_proj LOSES monotonically (qkv x1/2/4/8 at T=128: 27.5/28.2/28.7/29.8 ms) -- the partial
        # traffic costs more than the wave tail it recovers -- so the auto picker is OFF unless P4_AUTOSPLIT=1.
        self.prescale = int(prescale)            # 0 Asum/fold, 2 exact rescale (1 = bf16 prescale, rejected)
        self.prescale_gateup = int(prescale_gateup)
        assert weights in ("stream", "resident", "inloop")
        self.weights_mode = weights
        # 3-stage cp.async pipeline for the exact-rescale (PS=2) GEMMs. MEASURED (1g, isolated, BK64): qkv/o_proj/down
        # +1.5..2.5 % at M=512/2048 vs the gemma default of 2 stages; BK32xST4/5 and BK128xST2 lose. gate|up (fold
        # path, dual A) is pinned at 2 stages by shared memory. A different P4_FLAGS in the environment wins.
        os.environ.setdefault("P4_FLAGS", "-DP4_STAGES_PS=3")
        self.ext = build_ext()
        self.dev = device
        cfg = json.load(open(os.path.join(config_dir, "config.json")))
        assert cfg.get("model_type") in ("mistral", "llama"), cfg.get("model_type")
        assert cfg.get("hidden_act", "silu") == "silu" and not cfg.get("tie_word_embeddings", False)
        self.cfg = cfg
        self.H = cfg["hidden_size"]; self.L = cfg["num_hidden_layers"]; self.nq = cfg["num_attention_heads"]
        self.nkv = cfg["num_key_value_heads"]; self.D = cfg.get("head_dim", self.H // self.nq)
        self.I = cfg["intermediate_size"]; self.V = cfg["vocab_size"]; self.eps = cfg.get("rms_norm_eps", 1e-5)
        self.window = cfg.get("sliding_window") or (1 << 30)
        self.attn_scale = float(self.D) ** -0.5
        self.max_tokens = max_tokens
        self.Mp = (max_tokens + BM - 1) // BM * BM
        self.codebook = G.CB_MAGIC if codebook == "magic" else G.CB_LUT
        self.lut = None if codebook == "magic" else G.INT4.lut256(device)
        self.use_graph = use_graph
        self.down_splits = down_splits
        self.kv_external = kv is not None
        # CTA raster: m-tile fastest, so the CTAs sharing a W tile run together.  MEASURED (1g, T=512): gate|up
        # 28672x4096 (58.7 MB > L2) 3.80 -> 1.71 ms per layer; down 0.83 -> 0.76; qkv / o_proj unchanged.
        self.raster = int(os.environ.get("P4_RASTER", 1))
        self.slots = 2 * torch.cuda.get_device_properties(device).multi_processor_count    # 2 CTAs/SM (register-bound)
        # P4_EXPAND_BLOCKS: bounded grid-stride grid for the streamed expansion (0 = full grid); "k" = k blocks per SM
        eb = os.environ.get("P4_EXPAND_BLOCKS", "0")
        self.expand_blocks = int(eb[:-1]) * (self.slots // 2) if eb.endswith("x") else int(eb)
        self.split_override = {}
        for kv_ in os.environ.get("P4_SPLITS", "").split(","):      # e.g. P4_SPLITS=qkv:2,o_proj:2,down_proj:1
            if ":" in kv_:
                k_, v_ = kv_.split(":"); self.split_override[k_] = int(v_)
        self._load(packed_dir, blobs)
        self._alloc(kv)
        self.graph = None                 # the last replayed graph (compat)
        self.graph_key = None
        self.graphs = OrderedDict()       # key -> CUDAGraph, LRU
        self.graph_cache = max(1, int(os.environ.get("P4_GRAPH_CACHE", 4)))
        self._attn_impl = None            # offset-path attention backend: "cudnn" | "fold" (chosen on first use)
        # P4_SIDE_PRIO=1: expansion on the LOWEST-priority stream, GEMMs captured on a high-priority stream (the CUDA
        # graph keeps per-node priorities), so the scratch expansion only fills gaps in the GEMM waves.
        # MEASURED (2g, T=512): 58.1 -> 56.2 ms; T=128: 27.9 -> 27.4.  Default ON.
        self.prio = int(os.environ.get("P4_SIDE_PRIO", 1))
        self.side = torch.cuda.Stream(device=device, priority=0)
        self.main = torch.cuda.Stream(device=device, priority=-1) if self.prio else None
        self.ev_exp = [torch.cuda.Event(), torch.cuda.Event()]
        self.ev_use = [torch.cuda.Event(), torch.cuda.Event()]

    # ------------------------------------------------------------------ weights
    def _load(self, packed_dir, blobs):
        man = json.load(open(os.path.join(packed_dir, "manifest.json")))
        assert man["fuse_qkv"] and man["fuse_gateup"] and man.get("lm_head"), "fused qkv/gateup + untied lm_head"
        dev = self.dev

        def blob(name):
            with open(os.path.join(packed_dir, name), "rb") as f:
                b = f.read()
            return torch.frombuffer(bytearray(b), dtype=torch.uint8).to(dev)

        self.blobs = {} if blobs is None else blobs
        self.own_blobs = blobs is None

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
        assert self.emb["layout"] == LAYOUT_DENSE4 and self.emb["K"] == self.H and self.emb["N"] >= self.V
        self.emb["data"] = self.emb["packed"]
        hb = get_blob("lm_head", man["lm_head"]["file"])
        self.head = mat(hb, man["lm_head"], sz=False)
        assert self.head["layout"] == LAYOUT_DENSE4 and self.head["K"] == self.H and self.head["N"] >= self.V
        self.head["data"] = self.head["packed"]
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
            d["in_ln"] = self.norms[f"{i}.input_layernorm"]
            d["pre_ff_ln"] = self.norms[f"{i}.post_attention_layernorm"]     # Mistral's "post_attention" = pre-MLP norm
            d["down_cs0"] = d["down_proj"]["cs"][0].contiguous()
            for nm in MATS:
                self.any_blk |= d[nm]["layout"] == LAYOUT_BLK1632_4
            self.layers.append(d)
        self.final_norm = self.norms["model.norm"]
        base = float(self.cfg.get("rope_theta", 1e4))
        self.inv_freq = (1.0 / (base ** (torch.arange(0, self.D, 2, dtype=torch.float32) / self.D))).to(dev).contiguous()
        self.ones_cs = torch.ones(1, self.H, dtype=torch.float16, device=dev)
        self._setup_weight_modes()

    # ------------------------------------------------------------------ weight modes (shared with the gemma pipeline)
    def _host_sz(self, m):
        """The GEMM scale/zero table built on the host (gemm.pack_sz / pack_szr); resident / inloop modes only."""
        return {0: G.pack_sz, 1: G.pack_szb, 2: G.pack_szr}[m["ps"]](m["scale"], m["zero"], magic=(self.codebook == G.CB_MAGIC))

    def _setup_weight_modes(self):
        """stream: 2-slot per-layer rings for BOTH the dense expansion and the GEMM scale/zero tables (the tables are
        16 B per (row, 128-group) = 3.2 GB for the 27B if held for every layer -- measured as a +2.8 GB peak);
        resident: everything precomputed (the +1 byte/weight ceiling); inloop: packed planes + precomputed tables."""
        dev = self.dev
        L0 = self.layers[0]
        if self.weights_mode == "inloop":
            for d in self.layers:
                for nm in MATS:
                    d[nm]["data"] = d[nm]["packed"]; d[nm]["SZ"] = self._host_sz(d[nm])
            self.ring = self.sz_ring = None
        elif self.weights_mode == "resident" or (not self.any_blk and self.weights_mode != "stream"):
            for d in self.layers:
                for nm in MATS:
                    d[nm]["data"] = self._expand(d[nm], None); d[nm]["SZ"] = self._host_sz(d[nm])
            self.ring = self.sz_ring = None
        else:
            for d in self.layers:
                for nm in MATS:
                    assert d[nm]["N"] == L0[nm]["N"] and d[nm]["K"] == L0[nm]["K"] and d[nm]["ps"] in (0, 2)
            self.ring = {nm: [torch.empty(L0[nm]["N"], L0[nm]["K"] // 2, dtype=torch.uint8, device=dev) for _ in range(2)]
                         for nm in MATS}
            self.sz_ring = {nm: [torch.empty(L0[nm]["K"] // 128, L0[nm]["N"], 4 if L0[nm]["ps"] == 2 else 2,
                                             dtype=torch.float32, device=dev) for _ in range(2)] for nm in MATS}

    def _sz(self, li, nm):
        d = self.layers[li][nm]
        return d["SZ"] if self.sz_ring is None else self.sz_ring[nm][li & 1]

    def _expand(self, m, dst):
        """DENSE4 bytes [N, K/2] of matrix m (into dst if given)."""
        if m["layout"] == LAYOUT_DENSE4:
            if dst is None:
                return m["packed"]
            dst.copy_(m["packed"])
            return dst
        if dst is None:
            dst = torch.empty(m["N"], m["K"] // 2, dtype=torch.uint8, device=self.dev)
        self.ext.expand_blk1632(m["packed"], m["zero"], dst, self.expand_blocks)
        return dst

    def _expand_layer(self, li):
        if int(os.environ.get("P4_NOEXPAND", 0)):      # DIAGNOSTIC ONLY (wrong numerics): price the expansion's overlap
            return
        d, slot = self.layers[li], li & 1
        for nm in MATS:
            if d[nm]["layout"] != LAYOUT_DENSE4:          # a DENSE4 matrix is read in place (see _w)
                self._expand(d[nm], self.ring[nm][slot])
            self.ext.pack_sz(d[nm]["scale"], d[nm]["zero"], self.sz_ring[nm][slot], d[nm]["ps"])

    def _w(self, li, nm):
        d = self.layers[li][nm]
        if self.ring is None:
            return d["data"]
        return d["packed"] if d["layout"] == LAYOUT_DENSE4 else self.ring[nm][li & 1]

    def scratch_bytes(self):
        if self.ring is None:
            return 0
        return sum(t.numel() for v in self.ring.values() for t in v) + sum(t.numel() * 4 for v in self.sz_ring.values() for t in v)

    # ------------------------------------------------------------------ buffers
    def _alloc(self, kv):
        dev, M, H = self.dev, self.Mp, self.H
        z = lambda *s, d=torch.bfloat16: torch.zeros(*s, dtype=d, device=dev)
        self.ids = torch.zeros(M, dtype=torch.int32, device=dev)
        self.h = z(M, H)
        self.A3 = z(3, M, H); self.As3 = z(3, H // 128, M, d=torch.float32)         # qkv inputs (3 col-scaled copies)
        self.qkv = z(M, (self.nq + 2 * self.nkv) * self.D)
        if kv is None:
            self.kcache = z(self.L, self.nkv, M, self.D); self.vcache = z(self.L, self.nkv, M, self.D)
        else:
            kc, vc = kv
            # the decode runner's [L][M=1][n_kv][max_ctx][D]
            self.kcache = kc.view(self.L, self.nkv, -1, self.D); self.vcache = vc.view(self.L, self.nkv, -1, self.D)
        self.Tcap = self.kcache.shape[2]
        self.Ao = z(1, M, self.nq * self.D); self.Aso = z(1, (self.nq * self.D) // 128, M, d=torch.float32)
        self.ob = z(M, H)
        self.A2 = z(2, M, H); self.As2 = z(2, H // 128, M, d=torch.float32)         # gate/up inputs
        self.act = z(M, self.I); self.Asd = z(self.I // 128, M, d=torch.float32)
        # split-K partial buffers: capacity = max over T <= max_tokens of splits(T) * Mp(T) rows
        def cap(nm, N, K):
            best = 0
            for T in range(BM, M + 1, BM):
                best = max(best, self._pick_splits(nm, N, K, T) * T)
            return best
        self.part_cap = {nm: cap(nm, self.layers[0][nm]["N"], self.layers[0][nm]["K"]) for nm in ("qkv", "o_proj", "down_proj")}
        self.qkv_part = z(self.part_cap["qkv"], (self.nq + 2 * self.nkv) * self.D, d=torch.float32)
        self.ob_part = z(self.part_cap["o_proj"], H, d=torch.float32)
        self.part = z(self.part_cap["down_proj"], H, d=torch.float32)
        self.hn = z(1, M, H); self.hn_as = z(1, H // 128, M, d=torch.float32)
        self.logits = z(self.V, d=torch.float32)
        # offset-path graph inputs, one H2D copy: {pos0, T} | cu_seqlens_q {0, T} | cu_seqlens_k {0, pos0 + T}
        self.posT = torch.zeros(6, dtype=torch.int32, device=dev)
        self.ar_q = torch.arange(M, dtype=torch.int32, device=dev)
        self.ar_k = torch.arange(self.Tcap, dtype=torch.int32, device=dev)

    def _views(self, Mt):
        """Every activation buffer re-viewed with Mt rows (a contiguous prefix of its storage), so the GEMMs and row
        kernels run on Mt = roundup(T, 64) rows whatever max_tokens is."""
        def fv(buf, *shape):
            n = 1
            for x in shape:
                n *= x
            return buf.view(-1)[:n].view(*shape)
        H, G = self.H, self.H // 128
        return dict(ids=self.ids[:Mt], h=fv(self.h, Mt, H), A3=fv(self.A3, 3, Mt, H), As3=fv(self.As3, 3, G, Mt),
                    qkv=fv(self.qkv, Mt, self.qkv.shape[1]), Ao=fv(self.Ao, 1, Mt, self.nq * self.D),
                    Aso=fv(self.Aso, 1, (self.nq * self.D) // 128, Mt), ob=fv(self.ob, Mt, H), A2=fv(self.A2, 2, Mt, H),
                    As2=fv(self.As2, 2, G, Mt), act=fv(self.act, Mt, self.I), Asd=fv(self.Asd, self.I // 128, Mt),
                    hn=fv(self.hn, 1, Mt, H), hn_as=fv(self.hn_as, 1, G, Mt))

    # ------------------------------------------------------------------ split-K choice
    def _pick_splits(self, nm, N, K, T):
        """Split-K factor for a BM x 128 tile grid of (N/128) x (T/64) CTAs on `slots` co-resident CTA slots: the
        smallest s with wave efficiency >= 0.85 (the last round at least 85 % full), else the best s.  MEASURED
        (2g, T=512): qkv 384 CTAs on 188 slots = 2.04 waves -> 3 rounds -> 68 %; o_proj 1.36 -> 2 -> 68 %."""
        if nm in self.split_override:
            return self.split_override[nm]
        if nm == "down_proj" and self.down_splits:
            return self.down_splits
        if not int(os.environ.get("P4_AUTOSPLIT", 0)):
            return 1
        ctas = (N // 128) * (max(T, BM) // BM)
        best, best_eff = 1, 0.0
        for s_ in (1, 2, 3, 4, 6, 8):
            if K % (s_ * 128):
                continue
            n = ctas * s_
            rounds = -(-n // self.slots)
            eff = n / (rounds * self.slots)
            if eff >= 0.85:
                return s_
            if eff > best_eff + 0.05:
                best, best_eff = s_, eff
        return best

    # ------------------------------------------------------------------ forward
    def _attention(self, T, li, pos0, qkv):
        q = qkv[:T, : self.nq * self.D].view(T, self.nq, self.D).transpose(0, 1).unsqueeze(0)
        k = self.kcache[li, :, pos0: pos0 + T].unsqueeze(0)
        v = self.vcache[li, :, pos0: pos0 + T].unsqueeze(0)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale, enable_gqa=True)

    def _offset_mask(self, Mt, S):
        """(fallback backends only) additive bf16 mask [1, 1, Mt, S] from the DEVICE {pos0, T}: query row i (absolute
        position pos0 + i) sees keys j <= min(pos0 + i, pos0 + T - 1); padded rows (i >= T) see only real keys."""
        p0 = self.posT[0:1].long(); T = self.posT[1:2].long()
        lim = torch.minimum(p0 + self.ar_q[:Mt].long(), p0 + T - 1)
        ok = self.ar_k[:S].long()[None, :] <= lim[:, None]
        return torch.where(ok, 0.0, float("-inf")).to(torch.bfloat16)[None, None]

    def _attention_offset(self, Mt, S, li, qkv, cache):
        """T queries (rows pos0..pos0+T-1) over keys 0..pos0+T-1 of the shared cache, T and pos0 on device.

        flash_varlen (default): FlashAttention-2 varlen forward with DEVICE cu_seqlens {0, T} / {0, pos0 + T}
        (max_seqlen_q = Mt, max_seqlen_k = S are only upper bounds) and FA2's bottom-right causal alignment, native GQA,
        reading the cache in place.  MEASURED (2g, random data, P = 1800..1843, T = 1..300): output rows are
        BIT-IDENTICAL to the same rows of the one-shot is_causal flash call (same kernel, same key-block order), so a
        split prefill reproduces the one-shot prefill exactly.  Fallbacks (only if the varlen op is unavailable):
        cuDNN SDPA with an explicit mask (numerically close, not bit-equal), then mem-efficient with the GQA group
        folded into the query length."""
        q3 = qkv[:, : self.nq * self.D].view(Mt, self.nq, self.D)
        if self._attn_impl is None:
            self._attn_impl = "flash_varlen"
            try:
                self._attention_offset(Mt, S, li, qkv, cache)
                torch.cuda.current_stream().synchronize()
            except RuntimeError:
                self._attn_impl = None
                try:
                    self._attn_impl = "cudnn"
                    self._attention_offset(Mt, S, li, qkv, cache)
                    torch.cuda.current_stream().synchronize()
                except RuntimeError:
                    self._attn_impl = "fold"
            cache.clear()
        if self._attn_impl == "flash_varlen":
            k = self.kcache[li].transpose(0, 1)          # [Tcap, nkv, D], row stride D, head stride Tcap * D
            v = self.vcache[li].transpose(0, 1)
            o = torch.ops.aten._flash_attention_forward(q3, k, v, self.posT[2:4], self.posT[4:6], Mt, S, 0.0, True, False,
                                                        scale=self.attn_scale)[0]
            # rows >= T are not written by the varlen kernel (uninitialised): zero them so the padded GEMM rows stay finite
            if "rowok" not in cache:
                cache["rowok"] = (self.ar_q[:Mt] < self.posT[1:2])[:, None, None]
            return torch.where(cache["rowok"], o, 0.0).view(Mt, self.nq * self.D)
        from torch.nn.attention import sdpa_kernel, SDPBackend
        if "mask" not in cache:
            cache["mask"] = self._offset_mask(Mt, S)
        mask = cache["mask"]
        q = q3.transpose(0, 1).unsqueeze(0)
        k = self.kcache[li, :, :S].unsqueeze(0)
        v = self.vcache[li, :, :S].unsqueeze(0)
        if self._attn_impl == "cudnn":
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.attn_scale, enable_gqa=True)
            return o.transpose(1, 2).reshape(Mt, self.nq * self.D)
        kg = self.nq // self.nkv
        qf = q.reshape(1, self.nkv, kg * Mt, self.D)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            o = F.scaled_dot_product_attention(qf, k, v, attn_mask=mask.expand(1, 1, kg, Mt, S).reshape(1, 1, kg * Mt, S),
                                               scale=self.attn_scale)
        return o.reshape(1, self.nq, Mt, self.D).transpose(1, 2).reshape(Mt, self.nq * self.D)

    def _forward(self, T, pos0=0, stamp=None, offset=None):
        """offset=None: whole prompt from position 0 (T static).  offset=(Mt, S): the position-independent offset
        path -- T and pos0 are read from self.posT on device; Mt rows, S keys."""
        ext, LL = self.ext, 1          # LL = llama norm convention for row_op / qk_rope
        S = (lambda name, fn: fn()) if stamp is None else stamp
        Mp = offset[0] if offset else (T + BM - 1) // BM * BM
        b = self._views(Mp)
        acache = {}                       # per-forward tensors shared by the 32 layers' offset attention
        cur = torch.cuda.current_stream()
        stream = self.ring is not None
        if stream:
            self.ev_use[0].record(cur); self.ev_use[1].record(cur)       # fork the side stream off the capture stream
            with torch.cuda.stream(self.side):
                self.side.wait_event(self.ev_use[0])
                self._expand_layer(0)
                self.ev_exp[0].record(self.side)
        L0 = self.layers[0]
        sq = self._pick_splits("qkv", L0["qkv"]["N"], L0["qkv"]["K"], Mp)
        so = self._pick_splits("o_proj", L0["o_proj"]["N"], L0["o_proj"]["K"], Mp)
        sd = self._pick_splits("down_proj", L0["down_proj"]["N"], L0["down_proj"]["K"], Mp)
        self.splits_used = (sq, so, sd)
        qkv_part = self.qkv_part[: sq * Mp].view(sq, Mp, -1) if sq > 1 else None
        ob_part = self.ob_part[: so * Mp].view(so, Mp, -1) if so > 1 else None
        part = self.part[: sd * Mp].view(sd, Mp, -1)
        S("embed+norm", lambda: (ext.embed(b["ids"], self.emb["data"], self.emb["scale"], self.emb["zero"], b["h"], 1.0),
                                 ext.row_op(b["h"], None, L0["in_ln"], b["h"], L0["qkv"]["cs"], b["A3"], b["As3"], self.eps, LL)))
        for li, Ld in enumerate(self.layers):
            if stream:
                cur.wait_event(self.ev_exp[li & 1])
                if li + 1 < self.L:
                    with torch.cuda.stream(self.side):
                        self.side.wait_event(self.ev_use[(li + 1) & 1])
                        self._expand_layer(li + 1)
                        self.ev_exp[(li + 1) & 1].record(self.side)
            qkv = Ld["qkv"]
            if sq == 1:
                S("qkv", lambda: G.run(ext, [b["A3"][0], b["A3"][1], b["A3"][2]], [b["As3"][0], b["As3"][1], b["As3"][2]],
                                       [self.nq * self.D, (self.nq + self.nkv) * self.D, qkv["N"]], self._w(li, "qkv"), self._sz(li, "qkv"),
                                       b["qkv"], G.MODE_BF16, 1, self.codebook, self.lut, prescale=self.prescale, raster=self.raster, zero=qkv["zero"]))
            else:
                S("qkv", lambda: (G.run(ext, [b["A3"][0], b["A3"][1], b["A3"][2]], [b["As3"][0], b["As3"][1], b["As3"][2]],
                                        [self.nq * self.D, (self.nq + self.nkv) * self.D, qkv["N"]], self._w(li, "qkv"), self._sz(li, "qkv"),
                                        qkv_part, G.MODE_PARTIAL, sq, self.codebook, self.lut, prescale=self.prescale, raster=self.raster, zero=qkv["zero"]),
                                  ext.sum_partials(qkv_part, b["qkv"])))
            if offset:
                S("rope+kv", lambda: ext.qk_rope(b["qkv"], None, None, self.inv_freq, self.kcache[li], self.vcache[li],
                                                 Mp, self.nq, self.nkv, self.D, self.eps, 0, LL, self.posT))
                box = {}
                S("attn", lambda: box.__setitem__("o", self._attention_offset(Mp, offset[1], li, b["qkv"], acache)))
                ao = box["o"]
            else:
                S("rope+kv", lambda: ext.qk_rope(b["qkv"], None, None, self.inv_freq, self.kcache[li], self.vcache[li],
                                                 T, self.nq, self.nkv, self.D, self.eps, pos0, LL))
                box = {}
                S("attn", lambda: box.__setitem__("o", self._attention(T, li, pos0, b["qkv"])))
                ao = box["o"].transpose(1, 2).reshape(T, self.nq * self.D)      # free view when flash returns [B,T,H,D]-contiguous
            o = Ld["o_proj"]
            S("o_scale", lambda: ext.row_op(ao, None, None, b["h"], o["cs"], b["Ao"], b["Aso"], self.eps, LL))
            o_out = b["ob"] if so == 1 else ob_part
            S("o_proj", lambda: G.run(ext, [b["Ao"][0]], [b["Aso"][0]], [o["N"]], self._w(li, "o_proj"), self._sz(li, "o_proj"), o_out,
                                      G.MODE_BF16 if so == 1 else G.MODE_PARTIAL, so, self.codebook, self.lut,
                                      prescale=self.prescale, raster=self.raster, zero=o["zero"]))
            gu = Ld["gateup"]
            # h = bf16(h + ob); A2 = cs_gate/up * rmsnorm(h, pre_ff_ln)   (w_post is only the "add" flag in llama mode;
            # the row kernel sums fp32 split-K partials itself)
            S("resid+norm", lambda: ext.row_op(o_out, Ld["pre_ff_ln"], Ld["pre_ff_ln"], b["h"], gu["cs"], b["A2"], b["As2"],
                                               self.eps, LL))
            S("gateup", lambda: G.run(ext, [b["A2"][0], b["A2"][1]], [b["As2"][0], b["As2"][1]], [gu["N"]], self._w(li, "gateup"),
                                      self._sz(li, "gateup"), b["act"], G.MODE_SWIGLU, 1, self.codebook, self.lut, Ld["down_cs0"],
                                      prescale=self.prescale_gateup, raster=self.raster, zero=gu["zero"]))
            if not self.prescale:
                S("asum_down", lambda: ext.asum_of(b["act"], b["Asd"]))
            dn = Ld["down_proj"]
            S("down", lambda: G.run(ext, [b["act"]], [b["Asd"]], [dn["N"]], self._w(li, "down_proj"), self._sz(li, "down_proj"), part,
                                    G.MODE_PARTIAL, sd, self.codebook, self.lut, prescale=self.prescale, raster=self.raster, zero=dn["zero"]))
            if li + 1 < self.L:
                Ln = self.layers[li + 1]
                S("resid+next_norm", lambda: ext.row_op(part, Ln["in_ln"], Ln["in_ln"], b["h"], Ln["qkv"]["cs"],
                                                        b["A3"], b["As3"], self.eps, LL))
            else:
                S("resid+next_norm", lambda: ext.row_op(part, self.final_norm, self.final_norm, b["h"], self.ones_cs,
                                                        b["hn"], b["hn_as"], self.eps, LL))
            if stream:
                self.ev_use[li & 1].record(cur)
        if offset:
            last = b["hn"][0].index_select(0, (self.posT[1:2] - 1).long())[0]
        else:
            last = b["hn"][0, T - 1]
        S("lm_head", lambda: ext.lm_head(last, self.head["data"], self.head["scale"], self.head["zero"], self.logits))

    @torch.no_grad()
    def prefill(self, ids, pos0=0, graph=None):
        """Prefill T = len(ids) tokens at absolute positions pos0..pos0+T-1 (pos0 > 0: append after pos0 cached
        positions of the shared KV cache).  Returns the fp32 logits [vocab] of the last position (a device buffer
        overwritten by the next call)."""
        T = len(ids)
        pos0 = int(pos0)
        assert 0 < T <= self.max_tokens and pos0 >= 0 and pos0 + T <= self.Tcap, (T, pos0, self.max_tokens, self.Tcap)
        assert pos0 + T <= self.window, \
            f"positions up to {pos0 + T} > sliding window {self.window}: the causal mask would be wrong (no SWA masking)"
        Mt = (T + BM - 1) // BM * BM
        # rows >= T of the Mt-row views are padding (ids 0); GEMM rows are independent, attention / RoPE+KV / lm_head
        # only ever read or write the T real rows (the offset path checks T on device)
        self.ids[:Mt].zero_()
        self.ids[:T].copy_(torch.as_tensor(ids, dtype=torch.int32))
        if pos0 == 0:
            key, offset = ("c", T), None
        else:
            S = min(self.Tcap, (pos0 + T + 255) // 256 * 256)
            key, offset = ("o", Mt, S), (Mt, S)
            self.posT.copy_(torch.tensor([pos0, T, 0, T, 0, pos0 + T], dtype=torch.int32))   # pageable (staged): host-safe
        use_graph = self.use_graph if graph is None else graph
        if not use_graph:
            self._forward(T, pos0, offset=offset)
            return self.logits
        g = self.graphs.get(key)
        if g is None:
            while len(self.graphs) >= self.graph_cache:
                self.graphs.popitem(last=False)
            s = self.main or torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._forward(T, pos0, offset=offset)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=self.main):
                self._forward(T, pos0, offset=offset)
            self.graphs[key] = g
        else:
            self.graphs.move_to_end(key)
        self.graph, self.graph_key = g, key
        g.replay()
        return self.logits

    def phase_times(self, T, reps=5):
        """Per-phase CUDA-event timing of a non-graph run (sum over layers), median of reps.  With weights='stream' the
        side-stream expansion is NOT stamped (it overlaps the GEMMs); a 'expand (serial)' line prices it separately."""
        res = {}
        for _ in range(reps):
            acc = {}

            def stamp(name, fn):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); fn(); e1.record(); e1.synchronize()
                acc[name] = acc.get(name, 0.0) + e0.elapsed_time(e1)

            self._forward(T, 0, stamp)
            if self.ring is not None:
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for li in range(self.L):
                    self._expand_layer(li)
                e1.record(); e1.synchronize()
                acc["expand (serial, overlapped in the real run)"] = e0.elapsed_time(e1)
            for k, v in acc.items():
                res.setdefault(k, []).append(v)
        return {n: sorted(v)[len(v) // 2] for n, v in res.items()}
