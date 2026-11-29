"""Prompt (prefix) caching for the llama-family fast prefill -- llama.cpp `cache_prompt` semantics.

The decode runner owns ONE KV cache.  `PrefixCache` remembers which token ids that cache currently
holds valid K/V for (`resident`, positions 0..len-1) and, on a new request, prefills only the part of
the prompt after the longest common token-id prefix L:

    L = lcp(resident, ids)            # back off to len(ids) - 1 when the whole prompt is resident,
    prefill_fast(ids[L:], pos0=L)     # so the request still gets a fresh last-position logit

Named snapshots keep more than one prefix (e.g. several system prompts): a device-to-device copy of
the prefix's K/V, LRU-evicted under a byte budget.  A snapshot is restored (copied back into the
runner's cache, its cost is part of the request's latency) when it matches more of the prompt than
the resident ids do.

Correctness rules
-----------------
* `resident` is only ever the PROMPT of the last prefill.  Decode writes K/V for the generated tokens
  at positions len(prompt).. ; those positions are treated as garbage (never reused), so the K/V a
  request reads is always exactly what a full prefill of the same ids would have produced (the
  offset prefill is bit-identical to a one-shot prefill, prefix and suffix K/V alike).  Positions
  past `resident` are never read before being rewritten: prefill and decode attention are causal.
* Anything else that touches the KV cache (reset, the cooperative prefill megakernel, a raw `step`)
  must call `invalidate()`; `CobaltModel` does.
* A request that cannot take the offset path (prompt longer than the fast stack / sliding window,
  or less than `min_reuse` tokens shared) gets a full prefill from position 0 -- never a partial one.
"""
from __future__ import annotations

import time
from collections import OrderedDict


def lcp(a, b) -> int:
    """Length of the longest common prefix of two id sequences."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class _Snapshot:
    __slots__ = ("ids", "k", "v")

    def __init__(self, ids, k, v):
        self.ids, self.k, self.v = tuple(ids), k, v

    @property
    def nbytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


class PrefixCache:
    """Longest-common-prefix reuse of one KV cache, plus LRU named snapshots.

    runner     : cobaltkernel.runner.KernelRunner (llama family, M=1) -- its KV cache is shared
    capacity   : longest prompt the fast stack serves (min(max_ctx, sliding window))
    budget_bytes : device memory the snapshots may hold (0 disables snapshots)
    min_reuse  : a shared prefix shorter than this is not worth an offset launch -> full prefill
    """

    def __init__(self, runner, capacity: int, budget_bytes: int = 1 << 30, min_reuse: int = 16):
        self.r = runner
        self.capacity = int(capacity)
        self.budget = int(budget_bytes)
        self.min_reuse = int(min_reuse)
        self.resident: list[int] = []
        self.snaps: OrderedDict[str, _Snapshot] = OrderedDict()
        self.last: dict = {}

    # ------------------------------------------------------------ bookkeeping
    def invalidate(self):
        """The runner's KV cache was written by something else: nothing is resident any more."""
        self.resident = []

    @property
    def snapshot_bytes(self) -> int:
        return sum(s.nbytes for s in self.snaps.values())

    def snapshot(self, name: str, n: int | None = None):
        """Copy the K/V of the first n resident positions (default: all) into a named snapshot."""
        n = len(self.resident) if n is None else int(n)
        assert 0 < n <= len(self.resident), "snapshot of positions that are not resident"
        kc, vc = self.r.kcache, self.r.vcache            # [L, M=1, n_kv, max_ctx, D]
        need = 2 * kc[:, 0, :, :n].numel() * kc.element_size()
        if need > self.budget:
            return None
        self.snaps.pop(name, None)
        while self.snaps and self.snapshot_bytes + need > self.budget:
            self.snaps.popitem(last=False)
        s = _Snapshot(self.resident[:n], kc[:, 0, :, :n].clone(), vc[:, 0, :, :n].clone())
        self.snaps[name] = s
        return s

    def drop(self, name: str | None = None):
        if name is None:
            self.snaps.clear()
        else:
            self.snaps.pop(name, None)

    def _restore(self, name: str):
        s = self.snaps[name]
        n = len(s.ids)
        self.r.kcache[:, 0, :, :n].copy_(s.k)
        self.r.vcache[:, 0, :, :n].copy_(s.v)
        self.snaps.move_to_end(name)
        self.resident = list(s.ids)

    # ---------------------------------------------------------------- prefill
    EAGER_MIN_T = 512

    def _run(self, ids, pos0):
        """One fast prefill.  A LONG prompt whose CUDA-graph key is not captured yet runs eagerly:
        MEASURED (2g, T~1900) eager 198 ms vs graph replay 196 ms, bit-identical logits, but a
        first-time capture costs ~600 ms -- so a cache miss of a new length must not capture.
        Short prompts (the warm suffix) are launch-bound and are captured (warmup() pre-captures)."""
        pf = getattr(self.r, "_pf4", None)
        T = len(ids)
        if pf is None or not hasattr(pf, "graphs") or T < self.EAGER_MIN_T:
            return self.r.prefill_fast(ids, pos0=pos0)
        key = ("c", T) if pos0 == 0 else \
            ("o", (T + 63) // 64 * 64, min(pf.Tcap, (pos0 + T + 255) // 256 * 256))
        if key in pf.graphs:
            return self.r.prefill_fast(ids, pos0=pos0)
        assert pf.max_tokens >= T
        return pf.prefill(list(ids), pos0=pos0, graph=False).view(1, -1)

    def prefill(self, ids, reuse: bool = True):
        """Make the KV cache hold `ids` and return the fp32 logits [1, vocab] at the last position.
        reuse=False: full prefill from position 0 (neither the live cache nor a snapshot is used).

        `self.last` records what happened: reused (L), prefilled (T), path, snapshot restored."""
        ids = [int(t) for t in ids]
        n = len(ids)
        assert 0 < n <= self.capacity, f"prompt of {n} tokens > fast-prefill capacity {self.capacity}"
        L = lcp(self.resident, ids) if reuse else 0
        best, bestL = None, L
        for name, s in (self.snaps.items() if reuse else ()):
            Ls = lcp(s.ids, ids)
            if Ls > bestL:
                best, bestL = name, Ls
        t_restore, restored = 0.0, None
        if best is not None and bestL >= self.min_reuse:
            t0 = time.perf_counter()
            self._restore(best)
            t_restore = (time.perf_counter() - t0) * 1e3     # host time to enqueue; the copy is on-stream
            L, restored = bestL, best
        L = min(L, n - 1)                                    # always recompute >= 1 position (fresh logits)
        if L < self.min_reuse:
            L = 0
        # the resident list is cleared FIRST, so an exception inside the prefill cannot leave stale state
        self.resident = []
        lg = self._run(ids[L:], L)
        self.resident = ids
        self.last = dict(reused=L, prefilled=n - L, path="offset" if L else "full",
                         snapshot=restored,
                         restore_enqueue_ms=t_restore)
        return lg
