"""Stage 3 -- serving.  One prefill (a CUDA-graph replay or one cooperative launch), one launch per decode step.

    from prod import CobaltModel
    m = CobaltModel.load_pretrained("artifacts/biomistral-7b-blk1632_b4")
    print(m.generate_text("A 54-year-old presents with", max_new_tokens=64))

The recipe (the layout the kernel decodes) comes from the artifact's `manifest.json`; the
model target (the per-model kernel tuning and the reference numbers) comes from the
`config.json` beside the weights -- or from `config_dir` when the artifact has none.

Shape of the runtime
--------------------
`prefill()` runs the whole prompt in ONE `cudaLaunchCooperativeKernel`; `step()` runs one
decode token in one more.  There is no per-layer kernel dispatch, no cuBLAS call and no
host round-trip inside a step -- token ids travel in the kernel parameter block.  The KV
cache is shared between the two kernels, so a prefill hands off to decode with no copy.

Llama family (BioMistral-7B): the prompt goes through the tensor-core prefill4b stack ("fast",
one CUDA-graph replay) and generate() caches it -- the next prompt that shares a token-id prefix
prefills only the rest (llama.cpp `cache_prompt`).  See prefix_cache.py and `warmup()`.  Gemma3
keeps the cooperative prefill megakernel and runs uncached.

Batching: the decode kernel is instantiated for M in {1, 2, 4, 8}.  `batch` picks the
instantiation; it is a compile-time template parameter, so changing it rebuilds.
"""
from __future__ import annotations

import json
import os

from . import _bridge, recipes as _recipes

# packed manifest `layout` + o_proj layout -> recipe name
_BY_LAYOUT = {
    ("DENSE4", "DENSE4"): "dense4",
    ("BLK1632_4", "BLK1632_4"): "blk1632_b4",
    ("BLK1632_4", "DENSE4"): "blk1632_b4_oproj",
    ("BLK1632_6", "DENSE4"): "blk1632_b6_oproj4",
}


def recipe_for_artifact(artifact_dir: str):
    """Infer which recipe an already-packed artifact was built with.

    The manifest records the uniform layout and every matrix's own layout id, which is
    exactly what distinguishes the four arms -- so a partner cannot pair an artifact
    with the wrong kernel configuration by mistake.
    """
    man = json.load(open(os.path.join(artifact_dir, "manifest.json")))
    uniform = man["layout"]
    oproj = man["layers"][0]["matrices"]["o_proj"]["layout_name"]
    key = (uniform, oproj)
    if key not in _BY_LAYOUT:
        raise ValueError(
            f"artifact layout {key} matches no shipped recipe ({sorted(_BY_LAYOUT)}). "
            "Pass recipe= explicitly if this is a custom build.")
    return _recipes.get(_BY_LAYOUT[key])



def _model_cfg(d: str | None) -> dict | None:
    """The HF config.json (text_config unwrapped) next to `d`, for recipes.target_for()."""
    import json as _json
    if not d:
        return None
    p = os.path.join(d, "config.json")
    if not os.path.exists(p):
        return None
    c = _json.load(open(p))
    return c.get("text_config", c)

class CobaltModel:
    """A packed CoBALT artifact bound to the megakernel, in one shipped configuration."""

    def __init__(self, runner, recipe, artifact_dir, tokenizer=None):
        self._mcfg = None          # HF config dict -> recipes.target_for (set by load())
        self._r = runner
        self._cache = None         # PrefixCache (llama fast prefill), built on first use
        self.snapshot_budget_bytes = 1 << 30     # device memory for warmup() snapshots
        self.last_request: dict = {}
        self.recipe = recipe
        self.artifact_dir = artifact_dir
        self.tokenizer = tokenizer

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, artifact_dir: str, config_dir: str | None = None, recipe=None,
             batch: int = 1, max_ctx: int = 1024, tokenizer=None, verbose: bool = False):
        """Build the kernel for `artifact_dir` and load its weights.

        artifact_dir : a CBK1 packed directory (stage 2 output)
        config_dir   : HF snapshot holding config.json, if the artifact has none
        recipe       : name or Recipe; inferred from the manifest when omitted
        batch        : in-kernel batch M, one of {1, 2, 4, 8} (compile-time)
        max_ctx      : KV cache capacity in tokens
        tokenizer    : optional HF tokenizer for the text-level helpers
        """
        from . import env as _env
        _env.configure()
        r = (_recipes.get(recipe) if isinstance(recipe, str)
             else recipe or recipe_for_artifact(artifact_dir))
        mcfg = _model_cfg(config_dir or artifact_dir)

        with _recipes.activate(r, mcfg):
            _bridge.install()
            # The recipe's knobs are COMPILE-TIME macros and, for the attention split, a
            # class attribute bound when runner.py is first imported -- so the import has
            # to happen inside activate(), and the split is re-applied explicitly in case
            # the module was already imported by something else in this process.
            from cobaltkernel.runner import KernelRunner
            KernelRunner.KEYS_PER_BLOCK = int(os.environ.get("COBALT_KPB", 128))
            runner = KernelRunner(artifact_dir, M=batch, max_ctx=max_ctx,
                                  config_dir=config_dir, verbose=verbose)
        obj = cls(runner, r, artifact_dir, tokenizer)
        obj._mcfg = mcfg
        return obj

    @classmethod
    def load_pretrained(cls, artifact_dir: str, config_dir: str | None = None, **kw):
        """`load()` plus the HF tokenizer from `config_dir` (or the artifact dir)."""
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(config_dir or artifact_dir)
        return cls.load(artifact_dir, config_dir=config_dir, tokenizer=tok, **kw)

    # --------------------------------------------------------------- generate
    # Prefill paths:
    #   "fast"       tensor-core prefill4b stack (llama family; the default cold path there) -- also the
    #                only path that supports prompt caching (offset prefill at pos0 > 0)
    #   "megakernel" the cooperative prefill megakernel (one launch; the default for gemma3)
    #   "decode"     the prompt fed token by token through the decode megakernel
    PREFILL_PATHS = ("fast", "megakernel", "decode")

    @property
    def fast_prefill_available(self) -> bool:
        r = self._r
        return r.family == "llama" and r.quantized and r.M == 1

    @property
    def cache_capacity(self) -> int:
        """Longest prompt the fast prefill (and therefore the prompt cache) serves: min(max_ctx, SWA window)."""
        w = self._r.cfg.get("sliding_window") or (1 << 30)
        return min(self._r.max_ctx, int(w))

    def _fast_cache(self):
        """The prefix cache over this runner's KV cache, with the fast stack built once at full capacity
        (a stack sized per prompt would be rebuilt -- and its CUDA graphs lost -- on every longer prompt)."""
        if self._cache is None:
            from .prefix_cache import PrefixCache
            with _recipes.activate(self.recipe, self._mcfg):
                pf = self._r.prefill_fast_runner(self.cache_capacity)
            # the warm request shape needs 1-2 offset keys + the cold key; 8 slots keep an occasional
            # cold prompt of a new length from evicting them (each new key costs a ~150 ms capture)
            pf.graph_cache = max(pf.graph_cache, 8)
            self._cache = PrefixCache(self._r, self.cache_capacity,
                                      budget_bytes=self.snapshot_budget_bytes)
        return self._cache

    def reset(self):
        """Clear the KV cache (and forget any cached prompt). Call between unrelated prompts."""
        self._r.reset()
        if self._cache is not None:
            self._cache.invalidate()
        return self

    def _resolve(self, prefill, use_prefill_kernel, cache_prompt):
        if prefill is None:
            if not use_prefill_kernel:
                prefill = "decode"
            else:
                prefill = "fast" if self.fast_prefill_available else "megakernel"
        if prefill not in self.PREFILL_PATHS:
            raise ValueError(f"prefill={prefill!r}: one of {self.PREFILL_PATHS}")
        if prefill == "fast" and not self.fast_prefill_available:
            raise ValueError(f"the fast (prefill4b) prefill path serves the llama family at M=1 only "
                             f"(this model: family={self._r.family}, M={self._r.M})")
        if cache_prompt is None:
            cache_prompt = prefill == "fast"
        if cache_prompt and prefill != "fast":
            raise ValueError(
                "prompt caching needs the llama-family fast prefill (offset prefill at pos0 > 0); "
                f"it is not available for family={self._r.family!r} / prefill={prefill!r}. "
                "Gemma3 models run uncached: pass cache_prompt=False (or leave it unset).")
        return prefill, bool(cache_prompt)

    def generate(self, prompt_ids, max_new_tokens: int, use_prefill_kernel: bool = True,
                 cache_prompt: bool | None = None, prefill: str | None = None, on_token=None,
                 suppress=()):
        """Greedy generation from token ids. Returns the generated ids (prompt excluded).

        on_token     : optional callback `on_token(i, token_id)`, called as each token is produced
                       (per token on the fast path; after the run on the other paths).  A truthy
                       return value stops generation after that token (e.g. at EOS).
        suppress     : token ids never emitted (fast path): when the greedy argmax is one of them,
                       the next-best token is taken -- llama-server's `ignore_eos` (EOS logit -inf).

        cache_prompt : reuse the KV of the longest token-id prefix shared with the previous prompt
                       (or with a snapshot from `warmup()`), prefilling only the rest.  Default: on
                       when the fast prefill serves this model (llama family), off otherwise.
        prefill      : "fast" | "megakernel" | "decode"; default "fast" for llama, "megakernel" else.
                       `use_prefill_kernel=False` is the old spelling of prefill="decode".
        `self.last_request` says what the prefill did (reused / prefilled tokens, path).
        """
        ids = [int(t) for t in prompt_ids]
        n_new = int(max_new_tokens)
        path, cached = self._resolve(prefill, use_prefill_kernel, cache_prompt)
        r = self._r
        if len(ids) + n_new > r.max_ctx:
            raise ValueError(f"prompt {len(ids)} + {n_new} new tokens > max_ctx {r.max_ctx}")
        if path == "fast" and len(ids) > self.cache_capacity:
            path, cached = "megakernel", False           # past the sliding window: no fast path, full prefill
        with _recipes.activate(self.recipe, self._mcfg):
            if path == "fast":
                c = self._fast_cache()
                lg = c.prefill(ids, reuse=cached)
                self.last_request = dict(c.last, cache_prompt=cached)
                ban = sorted({int(t) for t in suppress})

                def pick(row, amax):
                    if amax not in ban:
                        return amax
                    row = row.float().clone()
                    row[ban] = float("-inf")
                    return int(row.argmax())

                cur = pick(lg[0], int(lg[0].argmax()))
                out = [cur]
                if on_token is not None and on_token(0, cur):
                    return out
                for i in range(n_new - 1):
                    lgs, nxt = r.step([cur], [len(ids) + i])
                    cur = pick(lgs[0], int(nxt[0]))
                    out.append(cur)
                    if on_token is not None and on_token(i + 1, cur):
                        break
                # decode wrote K/V past the prompt; PrefixCache only ever reuses the prompt positions
                return out[:n_new]
            self.reset()
            self.last_request = dict(reused=0, prefilled=len(ids), path=path, cache_prompt=False)
            out = r.generate(ids, n_new, use_prefill_kernel=(path == "megakernel"))
            if on_token is not None:
                for i, t in enumerate(out):
                    if on_token(i, int(t)):
                        return list(out[:i + 1])
            return out

    def warmup(self, prefix, suffix_lens=(32, 48, 64), name: str | None = "system") -> dict:
        """Cache a fixed prefix (e.g. the system prompt) and pre-capture the CUDA graphs its requests need.

        prefix      : token ids, or text (tokenized with BOS, like `encode(system=...)`)
        suffix_lens : expected user-suffix lengths; one offset graph is captured per distinct
                      (ceil64(T), ceil256(P + T)) key -- the first request of a new key otherwise pays
                      a ~150 ms capture.  The "whole prompt resident" back-off key is captured too.
        name        : also keep the prefix's K/V as a named snapshot (None: do not), so another
                      prompt can evict it from the live cache and it is restored by a device copy.
        Returns timings.  Nothing here runs implicitly: call it once per system prompt at start-up.
        """
        import time as _t
        import torch
        ids = self._ids(prefix, bos=True) if isinstance(prefix, str) else [int(t) for t in prefix]
        P = len(ids)
        c = self._fast_cache()
        pf = self._r._pf4
        t0 = _t.perf_counter()
        with _recipes.activate(self.recipe, self._mcfg):
            c.invalidate()
            c.prefill(ids)
            torch.cuda.synchronize()
            t1 = _t.perf_counter()
            keys = []
            for T in sorted({max(1, int(t)) for t in suffix_lens} | {1}):
                pos0 = P - 1 if T == 1 else P             # T=1 at P-1: the whole-prompt-resident back-off
                if pos0 + T > self.cache_capacity:
                    continue
                key = ("o", (T + 63) // 64 * 64, min(pf.Tcap, (pos0 + T + 255) // 256 * 256))
                if key in keys:
                    continue
                keys.append(key)
                # dummy suffix = prefix ids; writes K/V at positions >= pos0 only.  pos0 = P - 1
                # rewrites the last prefix position with the SAME token -> the identical K/V.
                self._r.prefill_fast(ids[P - T:] if T == 1 else (ids * (T // P + 1))[:T], pos0=pos0)
            self._r.step([ids[-1]], [P])                  # decode kernel warm (writes position P only)
            torch.cuda.synchronize()
            t2 = _t.perf_counter()
            c.resident = ids                              # positions 0..P-1 untouched by the warm-up
            if name is not None:
                c.snapshot(name)
        return dict(prefix_tokens=P, prefill_ms=(t1 - t0) * 1e3, capture_ms=(t2 - t1) * 1e3,
                    graph_keys=[list(k) for k in keys], snapshot=name,
                    snapshot_mib=c.snapshot_bytes / 2**20)

    def warm_runtime(self, long_T: int = 2048) -> dict:
        """One-time start-up initialisation (what llama-server's start-up warm-up run does): build the
        fast prefill stack, run one long eager prefill of filler ids and one decode step, then forget
        them.  Nothing is cached afterwards -- the first real request is still a full (cold) prefill,
        but it no longer pays stack construction and first-use kernel costs.  Explicit only."""
        import time as _t
        import torch
        t0 = _t.perf_counter()
        if not self.fast_prefill_available:
            return dict(ms=0.0, skipped="no fast prefill for this model")
        c = self._fast_cache()
        T = max(1, min(int(long_T), self.cache_capacity - 1))
        ids = [(i * 7 + 3) % 1000 + 5 for i in range(T)]
        with _recipes.activate(self.recipe, self._mcfg):
            c.prefill(ids, reuse=False)
            self._r.step([ids[-1]], [T])
            torch.cuda.synchronize()
        self.reset()
        return dict(ms=(_t.perf_counter() - t0) * 1e3, filler_tokens=T)

    # ------------------------------------------------------------------ text
    def _ids(self, text: str, bos: bool):
        if self.tokenizer is None:
            raise RuntimeError("no tokenizer; use CobaltModel.load_pretrained(...) "
                               "or pass tokenizer=")
        return self.tokenizer(text, add_special_tokens=bos)["input_ids"]

    def encode(self, prompt: str, system: str | None = None):
        """Token ids of [system +] prompt.  With a system prompt the two are tokenized SEPARATELY
        (system with BOS, prompt without) and concatenated, so a byte-identical system prompt always
        yields the identical id prefix whatever follows it -- the condition prompt caching needs."""
        if system is None:
            return self._ids(prompt, bos=True)
        return self._ids(system, bos=True) + self._ids(prompt, bos=False)

    def generate_text(self, prompt: str, max_new_tokens: int = 64, system: str | None = None,
                      **kw) -> str:
        out = self.generate(self.encode(prompt, system), max_new_tokens, **kw)
        return self.tokenizer.decode(out, skip_special_tokens=True)

    def prefill(self, prompt_ids):
        """Fill the KV cache for `prompt_ids` in one launch; returns logits [1, vocab]."""
        if self._cache is not None:
            self._cache.invalidate()
        with _recipes.activate(self.recipe, self._mcfg):
            return self._r.prefill_kernel(list(prompt_ids))

    def step(self, tokens, positions):
        """One decode launch. Returns (logits, argmax_ids)."""
        if self._cache is not None:
            self._cache.invalidate()
        with _recipes.activate(self.recipe, self._mcfg):
            return self._r.step(list(tokens), list(positions))

    # ------------------------------------------------------------------ info
    @property
    def target(self):
        """The shipped model target this artifact matched, or None."""
        return _recipes.target_for(self._mcfg)

    @property
    def stats(self) -> dict:
        r = self._r
        t = self.target
        return {"recipe": self.recipe.name, "layout": self.recipe.layout,
                "bpw": self.recipe.bpw, "artifact": self.artifact_dir,
                "target": t.name if t else None,
                "model_type": (self._mcfg or {}).get("model_type"),
                "weight_bytes_per_token": r.weight_bytes(),
                "batch_M": r.M, "max_ctx": r.max_ctx, "grid_blocks": r.blocks,
                "layers": r.n_layers, "hidden": r.hidden, "vocab": r.vocab}

    def phase_times_ms(self) -> dict:
        """Per-phase device time of the LAST step run with timings enabled."""
        return {k: v / 1e3 for k, v in self._r.phase_times_us().items()}

    def __repr__(self):
        return (f"<CobaltModel {self.recipe.name} ({self.recipe.bpw:.4f} bpw) "
                f"M={self._r.M} ctx={self._r.max_ctx}>")
