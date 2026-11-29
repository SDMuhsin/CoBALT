"""Cached-latency client for a llama-server-compatible `/completion` endpoint (standard library only).

The same client drives `python -m prod serve` and llama.cpp `llama-server`, so both are measured the
same way: from outside the server, over HTTP, with streaming.

Protocol (fixed):
    request    {"prompt": system + user_input, "n_predict": 40, "cache_prompt": true,
                "ignore_eos": true, "stream": true, "temperature": 0, "top_k": 1}
               one text string, system prompt first.  `temperature: 0` makes llama-server greedy;
               `prod serve` is greedy only and lists the field as ignored.
    session    a fresh server, then in order:
                 1 cold request   (the first request the server sees: a full prefill)
                 3 warm-ups       (untimed in the summary)
                 N warm requests  (each with a different user input, never seen before)
    e2e_ms     wall clock from just before the request is sent (new TCP connection included)
               to the arrival of the chunk that carries the 40th token
    ttft_ms    to the first chunk that carries a token
    decode     first token -> 40th token; tok/s = 39 / that time

Usage, one server:

    python -m prod.bench_http --url http://127.0.0.1:18080 --out result.json

With --server-cmd the client starts the server itself, once per session, and stops it afterwards,
so every session has a true cold request.  The command must listen on the port in --url:

    python -m prod.bench_http --url http://127.0.0.1:18080 --sessions 5 \\
        --server-cmd "python -m prod serve artifacts/biomistral-7b-blk1632_b4 --port 18080" \\
        --out cobalt.json

Defaults: the system prompt and the 28 user inputs shipped in prod/examples/ (1,950-token system
prompt; each user input makes the server prefill 31-50 new tokens).  Use --system-file and
--user-file for your own.  --user-file is a JSON list of strings, or a text file with one input
per line.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shlex
import signal
import statistics
import subprocess
import sys
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "examples")
N_PREDICT = 40
N_WARMUP = 3
MIN_WARM = 20


def _conn(url: str):
    u = urllib.parse.urlparse(url)
    return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)


def health(url: str) -> bool:
    try:
        c = _conn(url)
        c.request("GET", "/health")
        r = c.getresponse()
        r.read()
        c.close()
        return r.status == 200
    except OSError:
        return False


def wait_healthy(url: str, timeout_s: float = 600, proc=None) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode} before becoming healthy")
        if health(url):
            return time.perf_counter() - t0
        time.sleep(0.25)
    raise TimeoutError(f"{url} not healthy after {timeout_s} s")


def complete(url: str, prompt, n_predict: int = N_PREDICT, cache_prompt: bool = True,
             ignore_eos: bool = True, extra: dict | None = None) -> dict:
    """One streamed request.  Returns client timings, the server's final chunk and the output."""
    body = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": cache_prompt,
            "ignore_eos": ignore_eos, "stream": True, "temperature": 0, "top_k": 1}
    body.update(extra or {})
    data = json.dumps(body).encode()
    c = _conn(url)
    load = os.getloadavg()[0]
    t_send = time.perf_counter()
    c.request("POST", "/completion", body=data,
              headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    r = c.getresponse()
    if r.status != 200:
        msg = r.read().decode(errors="replace")
        c.close()
        raise RuntimeError(f"HTTP {r.status}: {msg[:500]}")
    toks, text, t_tok, final = [], [], [], None
    t_n = None
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        ev = json.loads(payload)
        now = time.perf_counter()
        tk = ev.get("tokens") or []
        if tk:
            toks += tk
            t_tok += [now] * len(tk)
            if t_n is None and len(toks) >= n_predict:
                t_n = now
        text.append(ev.get("content", ""))
        if ev.get("stop"):
            final = ev
            break
    t_end = time.perf_counter()
    c.close()
    n = len(toks)
    first = t_tok[0] if t_tok else None
    last = t_n if t_n is not None else (t_tok[-1] if t_tok else None)
    return {
        "n_tokens": n,
        "ttft_ms": (first - t_send) * 1e3 if first else None,
        "e2e_ms": (last - t_send) * 1e3 if last else None,
        "decode_ms": (last - first) * 1e3 if first else None,
        "decode_tok_s": (n - 1) / (last - first) if first and n > 1 and last > first else None,
        "close_ms": (t_end - t_send) * 1e3,
        "load1": load,
        "tokens": toks,
        "text": "".join(text),
        "server_timings": (final or {}).get("timings"),
        "tokens_cached": (final or {}).get("tokens_cached"),
    }


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for key in ("e2e_ms", "ttft_ms", "decode_ms", "decode_tok_s"):
        v = [r[key] for r in rows if r.get(key) is not None]
        if v:
            out[key] = {"median": statistics.median(v), "p95": pct(v, 95), "min": min(v),
                        "max": max(v), "mean": statistics.fmean(v)}
    pn = [(r.get("server_timings") or {}).get("prompt_n") for r in rows]
    pn = [p for p in pn if p is not None]
    if pn:
        out["prompt_n"] = {"min": min(pn), "median": statistics.median(pn), "max": max(pn)}
    return out


def load_user_inputs(path: str) -> list[str]:
    raw = open(path, encoding="utf-8").read()
    if path.endswith(".json"):
        xs = json.loads(raw)
        if not (isinstance(xs, list) and all(isinstance(x, str) for x in xs)):
            raise ValueError(f"{path}: expected a JSON list of strings")
        return xs
    return [s for s in raw.splitlines() if s.strip()]


def _start(cmd: str, log: str):
    print(f"[client] starting server: {cmd}", flush=True)
    return subprocess.Popen(shlex.split(cmd), stdout=open(log, "w"), stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)


def _stop(p) -> None:
    if p.poll() is not None:
        return
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def _line(r: dict) -> str:
    st = r.get("server_timings") or {}
    return (f"[{r['phase']:6s} s{r['session']}] e2e {r['e2e_ms']:7.1f} ms  ttft {r['ttft_ms']:6.1f} ms  "
            f"decode {r['decode_tok_s'] or 0:6.1f} tok/s  tokens {r['n_tokens']}  "
            f"prefilled {st.get('prompt_n')}  reused {st.get('cache_n')}")


def _fmt(s: dict, key: str, unit: str = "ms") -> str:
    v = s.get(key)
    return f"{v['median']:7.1f} {unit} median, {v['p95']:7.1f} {unit} P95" if v else "n/a"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m prod.bench_http", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080",
                    help="server base URL; with --server-cmd, use the port that command listens on")
    ap.add_argument("--system-file", default=os.path.join(EXAMPLES, "system_prompt.txt"),
                    help="system prompt text file (default: the shipped example)")
    ap.add_argument("--user-file", default=os.path.join(EXAMPLES, "user_inputs.json"),
                    help="JSON list of strings, or one input per line; all distinct; "
                         f"at least {1 + N_WARMUP + MIN_WARM}")
    ap.add_argument("--server-cmd", default=None,
                    help="start this server command fresh for every session and stop it after")
    ap.add_argument("--sessions", type=int, default=1,
                    help="sessions to run (more than 1 needs --server-cmd)")
    ap.add_argument("--health-timeout", type=float, default=1800,
                    help="seconds to wait for GET /health (the first start may compile kernels)")
    ap.add_argument("--out", default="bench_http.json", help="per-request results (JSON)")
    a = ap.parse_args(argv)

    system = open(a.system_file, encoding="utf-8").read()
    users = load_user_inputs(a.user_file)
    if len(set(users)) != len(users):
        ap.error(f"{a.user_file}: user inputs must be distinct (a repeated prompt is fully cached)")
    if len(users) < 1 + N_WARMUP + MIN_WARM:
        ap.error(f"{a.user_file}: need at least {1 + N_WARMUP + MIN_WARM} user inputs "
                 f"(1 cold + {N_WARMUP} warm-up + {MIN_WARM} warm), got {len(users)}")
    if a.sessions > 1 and not a.server_cmd:
        ap.error("--sessions > 1 needs --server-cmd (each session must start from a fresh server)")

    phases = ["cold"] + ["warmup"] * N_WARMUP + ["warm"] * (len(users) - 1 - N_WARMUP)
    log_stem = os.path.splitext(a.out)[0]
    rows = []
    for s in range(a.sessions):
        proc = None
        if a.server_cmd:
            proc = _start(a.server_cmd, f"{log_stem}_server{s}.log")
        try:
            dt = wait_healthy(a.url, a.health_timeout, proc)
            print(f"[client] session {s}: {a.url} healthy after {dt:.1f} s", flush=True)
            for phase, u in zip(phases, users):
                r = complete(a.url, system + u, N_PREDICT)
                r.update(session=s, phase=phase)
                rows.append(r)
                print(_line(r), flush=True)
        finally:
            if proc is not None:
                _stop(proc)
                time.sleep(2)

    cold = summarize([r for r in rows if r["phase"] == "cold"])
    warm = summarize([r for r in rows if r["phase"] == "warm"])
    short = [r for r in rows if r["n_tokens"] != N_PREDICT]
    pn = warm.get("prompt_n", {})
    res = {"url": a.url, "server_cmd": a.server_cmd, "sessions": a.sessions,
           "n_predict": N_PREDICT, "system_file": a.system_file, "user_file": a.user_file,
           "cold": cold, "warm": warm, "rows": rows}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)

    print()
    cold_note = "" if a.server_cmd else "  (cold only if the server was freshly started)"
    print(f"cold  e2e  n={cold['n']:3d}  {_fmt(cold, 'e2e_ms')}{cold_note}")
    print(f"warm  e2e  n={warm['n']:3d}  {_fmt(warm, 'e2e_ms')}")
    print(f"warm  TTFT        {_fmt(warm, 'ttft_ms')}")
    print(f"warm  decode      {_fmt(warm, 'decode_tok_s', 'tok/s')}")
    if pn:
        print(f"warm  prefilled tokens per request (server prompt_n): {pn['min']}-{pn['max']}")
    print(f"results -> {a.out}")
    warn = []
    if short:
        warn.append(f"{len(short)} request(s) returned fewer than {N_PREDICT} tokens")
    if pn and pn["max"] > 64:
        warn.append("warm requests prefilled more than 64 tokens: the prompt cache is not "
                    "being hit (is the system prompt identical and first? cache_prompt on?)")
    for w in warn:
        print(f"WARNING: {w}")
    return 1 if warn else 0


if __name__ == "__main__":
    raise SystemExit(main())
