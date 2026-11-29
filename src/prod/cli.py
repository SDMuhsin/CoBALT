"""Command line for the CoBALT deployment package.

    python -m prod doctor                       # is this machine ready?
    python -m prod recipes [name]               # what can I build?
    python -m prod targets                      # which models ship, and what did each score?
    python -m prod quantize  -r blk1632_b4 --model <hf> --out <raw>
    python -m prod pack      -r blk1632_b4 --raw <raw> --out <packed> --model <hf>
    python -m prod verify    <packed> [--config <hf>] [--kernel]
    python -m prod bench     <packed> [--config <hf>] [--prompt 512 --gen 128]
    python -m prod generate  <packed> [--config <hf>] --prompt "text" [-n 64]
    python -m prod generate  <packed> --system-file sys.txt --prompt "q1" --prompt "q2"   # prompt-cached
    python -m prod serve     <packed> [--port 8080] [--system-file sys.txt]   # llama-server-style /completion
    python -m prod selftest  [--artifact <packed> [--kernel]]
    python -m prod.bench_http [--server-cmd "..."]  # cached-latency client (prod serve or llama-server)

`--config` is only needed when the artifact directory has no config.json beside the
weights (the shipped overlays put it there).  Quantizing a 27B model takes hours; run it
detached.
"""
from __future__ import annotations

import argparse
import json
import sys


def _p_common(p):
    p.add_argument("-r", "--recipe", default="blk1632_b4",
                   help="shipped arm (see `python -m prod recipes`)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="prod", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check toolchain and device prerequisites")

    p = sub.add_parser("recipes", help="list the shipped recipes (arms)")
    p.add_argument("name", nargs="?")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("targets", help="list the shipped models and their reference numbers")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("quantize", help="stage 1: HF checkpoint -> raw artifact")
    _p_common(p)
    p.add_argument("--model", required=True, help="HF snapshot dir")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true", help="print the command, run nothing")

    p = sub.add_parser("pack", help="stage 2: raw artifact -> CBK1 packed artifact")
    _p_common(p)
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=None,
                   help="HF snapshot (supplies the tied embedding and the norms)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("verify", help="stage 3: check a packed artifact")
    p.add_argument("artifact")
    p.add_argument("--config", default=None)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--kernel", action="store_true",
                   help="also run the megakernel against the torch reference (slow)")
    # 1152 is the length the 98.5% argmax bar was established at. Shorter runs are
    # noisy -- at 128 positions a single disagreement moves the figure by 0.8 pt.
    p.add_argument("--prompt-len", type=int, default=1152)
    p.add_argument("--steps", type=int, default=32)

    p = sub.add_parser("bench", help="stage 5: measure decode throughput")
    p.add_argument("artifact")
    p.add_argument("--config", default=None)
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--gen", type=int, default=128)
    p.add_argument("--batch-M", type=int, nargs="*", default=[])
    p.add_argument("--out", default=None, help="write the result JSON here")

    p = sub.add_parser("generate", help="greedy generation from a packed artifact")
    p.add_argument("artifact")
    p.add_argument("--config", default=None)
    p.add_argument("--prompt", required=True, action="append",
                   help="user prompt; repeat for several requests in one process (they share the cache)")
    p.add_argument("--system-file", default=None,
                   help="system prompt text, placed FIRST and cached (llama family): every --prompt "
                        "reuses its KV and prefills only its own tokens")
    p.add_argument("--no-cache", action="store_true", help="full prefill for every request")
    p.add_argument("--warmup-lens", type=int, nargs="*", default=[32, 48, 64],
                   help="user-prompt lengths (tokens) whose CUDA graphs are captured at start-up")
    p.add_argument("-n", "--max-new-tokens", type=int, default=64)
    p.add_argument("--max-ctx", type=int, default=None,
                   help="KV capacity (default: 4096 for llama/mistral, 1024 otherwise)")

    p = sub.add_parser("serve", help="HTTP server: llama-server-compatible POST /completion (greedy, batch 1)")
    p.add_argument("artifact", help="packed artifact directory, e.g. artifacts/biomistral-7b-blk1632_b4")
    p.add_argument("--config", default=None,
                   help="model config directory; only needed if the artifact has no config.json")
    p.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 accepts remote clients)")
    p.add_argument("--port", type=int, default=8080, help="TCP port (default 8080)")
    p.add_argument("-c", "--ctx-size", type=int, default=4096,
                   help="KV capacity in tokens = longest prompt + n_predict (4096 = the BioMistral window)")
    p.add_argument("--system-file", default=None,
                   help="optional: cache this system prompt and capture its CUDA graphs at start-up "
                        "(the first request then already hits the cache)")
    p.add_argument("--warmup-lens", type=int, nargs="*", default=[32, 48, 64],
                   help="user-input lengths (tokens) whose graphs --system-file pre-captures")
    p.add_argument("-v", "--verbose", action="store_true", help="log every HTTP request")

    p = sub.add_parser("selftest", help="fast end-to-end check of the package itself")
    p.add_argument("--artifact", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--kernel", action="store_true")

    a = ap.parse_args(argv)

    if a.cmd == "doctor":
        from . import env
        rep = env.preflight(strict=False)
        print(json.dumps(rep, indent=2))
        return 1 if rep["blockers"] else 0

    if a.cmd == "recipes":
        from . import recipes
        if a.json:
            import dataclasses
            rs = ([recipes.get(a.name)] if a.name else list(recipes.RECIPES.values()))
            print(json.dumps([dataclasses.asdict(r) for r in rs], indent=2))
        else:
            print(recipes.describe(a.name))
            print("`python -m prod targets` lists the models and the measurement protocol.")
        return 0

    if a.cmd == "targets":
        from . import recipes
        if a.json:
            import dataclasses
            print(json.dumps([dataclasses.asdict(t) for t in recipes.TARGETS.values()],
                             indent=2))
        else:
            print(recipes.describe_targets())
        return 0

    if a.cmd == "quantize":
        from . import quantize, recipes
        r = recipes.get(a.recipe)
        if a.dry_run:
            print("quantize_cobalt.py " + " ".join(
                str(x) for x in quantize.build_argv(r, a.model, a.out, a.device)))
            return 0
        quantize.run(r, a.model, a.out, a.device)
        print(f"raw artifact -> {a.out}")
        return 0

    if a.cmd == "pack":
        from . import pack, recipes
        r = recipes.get(a.recipe)
        if a.dry_run:
            print("pack_cobalt.py " + " ".join(
                str(x) for x in pack.build_argv(r, a.raw, a.out, a.model, a.device)))
            return 0
        bpw = pack.run(r, a.raw, a.out, a.model, a.device)
        print(f"packed artifact -> {a.out}\n{json.dumps(bpw, indent=2)}")
        return 0

    if a.cmd == "verify":
        from . import verify
        rep = verify.check_artifact(a.artifact, layers=a.layers, strict=False)
        print(json.dumps(rep, indent=2))
        if not rep["ok"]:
            return 1
        if a.kernel:
            import os
            if not a.config and not os.path.exists(os.path.join(a.artifact, "config.json")):
                ap.error("--kernel needs --config <hf snapshot> when the artifact has no "
                         "config.json beside the weights")
            verify.check_kernel(a.artifact, a.config, a.prompt_len, a.steps)
        return 0

    if a.cmd == "bench":
        from . import bench
        res = bench.decode(a.artifact, config_dir=a.config, prompt=a.prompt, gen=a.gen,
                           batch_M=tuple(a.batch_M))
        print(json.dumps(res, indent=2))
        print()
        print(bench.compare_to_reference(res))
        if a.out:
            json.dump(res, open(a.out, "w"), indent=2)
        return 0

    if a.cmd == "generate":
        import time
        from . import CobaltModel, model as _model
        mt = (_model._model_cfg(a.config or a.artifact) or {}).get("model_type")
        llama = mt in ("llama", "mistral")
        max_ctx = a.max_ctx or (4096 if llama else 1024)
        m = CobaltModel.load_pretrained(a.artifact, config_dir=a.config, max_ctx=max_ctx)
        system = open(a.system_file).read() if a.system_file else None
        cache = (not a.no_cache) and m.fast_prefill_available
        if not m.fast_prefill_available and not a.no_cache:
            print(f"[prod] prompt caching is llama-family only; {mt} runs uncached "
                  "(full prefill per request)", file=sys.stderr)
        if cache and system is not None:
            w = m.warmup(system, suffix_lens=a.warmup_lens)
            print(f"[prod] system prompt cached: {w['prefix_tokens']} tokens, prefill "
                  f"{w['prefill_ms']:.0f} ms, graph warm-up {w['capture_ms']:.0f} ms", file=sys.stderr)
        for q in a.prompt:
            t0 = time.perf_counter()
            text = m.generate_text(q, a.max_new_tokens, system=system, cache_prompt=cache)
            dt = (time.perf_counter() - t0) * 1e3
            lr = m.last_request
            print(f"[prod] {lr['reused']} cached + {lr['prefilled']} prefilled tokens "
                  f"({lr['path']}), {a.max_new_tokens} generated, {dt:.0f} ms", file=sys.stderr)
            print(text)
        return 0

    if a.cmd == "serve":
        from . import server
        return server.serve(a.artifact, a.config, host=a.host, port=a.port, n_ctx=a.ctx_size,
                            system_file=a.system_file, warmup_lens=a.warmup_lens,
                            verbose=a.verbose)

    if a.cmd == "selftest":
        from . import selftest
        argv = (["--artifact", a.artifact] if a.artifact else []) + \
               (["--config", a.config] if a.config else []) + (["--kernel"] if a.kernel else [])
        return selftest.main(argv)

    return 2


if __name__ == "__main__":
    sys.exit(main())
