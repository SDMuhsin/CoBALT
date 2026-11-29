"""`python -m prod serve` -- a minimal llama-server-compatible HTTP endpoint (standard library only).

It implements the subset of llama.cpp `llama-server` that a latency harness needs, with the same
request and response shapes, so one client drives both servers unchanged:

    POST /completion    (alias /completions)
        prompt        string (tokenized with BOS, like llama-server), a list of token ids, or a
                      list mixing strings and ids (strings tokenized without BOS, a BOS is
                      prepended when the first element is a string)
        n_predict     tokens to generate (default -1: until EOS or the context is full)
        cache_prompt  reuse the KV of the longest token-id prefix shared with the previous prompt
                      (default true, as in llama-server)
        ignore_eos    keep generating past EOS; the EOS token is never emitted (default false)
        stream        server-sent events: one `data: {...}` per token, then a final event with
                      "stop": true, "timings" and "tokens_cached"
    GET  /health        {"status": "ok"} once the model is loaded (503 before)
    POST /tokenize      {"content": str, "add_special": bool} -> {"tokens": [...]}
    POST /detokenize    {"tokens": [...]} -> {"content": str}

Greedy decoding only.  Sampling fields (temperature, top_k, top_p, seed, ...) are accepted and
IGNORED; every response lists them under "ignored_params" with a note, so a harness that sends
them sees that they had no effect.  Batch 1: requests are served one at a time in arrival order
(one KV cache, one prompt cache), exactly like `llama-server -np 1`.

Threading: HTTP handler threads only parse requests and wait; ONE worker (the main thread) owns
the GPU -- it tokenizes, generates and writes the response, so CUDA graphs are always replayed on
the thread that captured them and no two requests ever touch the KV cache at once.

The prompt cache is `CobaltModel`'s (prefix_cache.py); this file adds no caching logic.
"""
from __future__ import annotations

import json
import queue
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# llama-server sampling / output fields this server does not implement (greedy only)
_SAMPLING = ("temperature", "top_k", "top_p", "min_p", "typical_p", "seed", "repeat_penalty",
             "repeat_last_n", "presence_penalty", "frequency_penalty", "mirostat", "mirostat_tau",
             "mirostat_eta", "dynatemp_range", "dynatemp_exponent", "xtc_probability",
             "xtc_threshold", "dry_multiplier", "dry_base", "dry_allowed_length",
             "dry_penalty_last_n", "dry_sequence_breakers", "top_n_sigma", "samplers", "logit_bias",
             "n_probs", "min_keep", "grammar", "json_schema", "stop", "n_keep", "n_indent",
             "t_max_predict_ms", "id_slot", "post_sampling_probs", "return_tokens",
             "timings_per_token", "return_progress", "lora", "response_fields", "n_cmpl",
             "add_special", "speculative.n_max", "speculative.n_min", "speculative.p_min")
_KNOWN = ("prompt", "n_predict", "max_tokens", "cache_prompt", "ignore_eos", "stream")
_GREEDY_NOTE = ("greedy decoding only: sampling and output-shaping parameters are ignored "
                "(the argmax token is always taken)")


class _HTTPServer(ThreadingHTTPServer):
    """A client that hangs up early (e.g. `curl -f` on a 503 during start-up) is not a server error."""

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class BadRequest(Exception):
    pass


def _err(code: int, msg: str, typ: str = "invalid_request_error") -> dict:
    return {"error": {"code": code, "message": msg, "type": typ}}


class _Job:
    __slots__ = ("req", "handler", "done", "t_recv")

    def __init__(self, req, handler):
        self.req, self.handler, self.done = req, handler, threading.Event()
        self.t_recv = time.perf_counter()


class _Detok:
    """Incremental detokenizer: the text each new token adds (SentencePiece leading spaces kept by
    decoding after an anchor token; an incomplete UTF-8 sequence is held back until complete)."""

    def __init__(self, tok, anchor: int):
        self.tok, self.ids = tok, [int(anchor)]
        self.sent = len(self._dec())

    def _dec(self):
        return self.tok.decode(self.ids, skip_special_tokens=True,
                               clean_up_tokenization_spaces=False)

    def push(self, t: int) -> str:
        self.ids.append(int(t))
        s = self._dec()
        if s.endswith("�"):
            return ""
        d, self.sent = s[self.sent:], len(s)
        return d

    def flush(self) -> str:
        s = self._dec()
        d, self.sent = s[self.sent:], len(s)
        return d


class CompletionServer:
    def __init__(self, n_ctx: int, model_name: str = "cobalt"):
        self.m = self.tok = self.eos = None
        self.n_ctx = int(n_ctx)
        self.name = model_name
        self.jobs: queue.Queue[_Job] = queue.Queue()
        self.ready = False
        self.n_served = 0

    def attach(self, model):
        self.m, self.tok = model, model.tokenizer
        self.eos = self.tok.eos_token_id

    # ----------------------------------------------------------------- parsing
    def _tokens(self, prompt) -> list[int]:
        if isinstance(prompt, str):
            return self.tok(prompt, add_special_tokens=True)["input_ids"]
        if isinstance(prompt, list) and prompt and all(isinstance(x, (int, str)) for x in prompt):
            ids = []
            if isinstance(prompt[0], str) and self.tok.bos_token_id is not None:
                ids.append(self.tok.bos_token_id)
            for x in prompt:
                ids += [int(x)] if isinstance(x, int) else \
                    self.tok(x, add_special_tokens=False)["input_ids"]
            return ids
        raise BadRequest("\"prompt\" must be a string, a list of token ids, or a list mixing "
                         "strings and token ids (one prompt per request: batch 1)")

    # -------------------------------------------------------------- generation
    def _write_event(self, h, obj):
        data = b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"
        h.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")      # one HTTP/1.1 chunk per event

    def _serve(self, job: _Job):
        req, h = job.req, job.handler
        stream = bool(req.get("stream", False))
        try:
            ids = self._tokens(req.get("prompt", ""))
            if not ids:
                raise BadRequest("empty prompt")
            n_predict = int(req.get("n_predict", req.get("max_tokens", -1)))
            room = self.n_ctx - len(ids)
            if room < 1:
                raise BadRequest(f"prompt of {len(ids)} tokens does not fit the context "
                                 f"({self.n_ctx}); this server does not truncate or shift context")
            if n_predict < 0:
                n_predict = room
            if n_predict > room:
                raise BadRequest(f"prompt ({len(ids)}) + n_predict ({n_predict}) > context "
                                 f"({self.n_ctx})")
            cache_prompt = bool(req.get("cache_prompt", True))
            ignore_eos = bool(req.get("ignore_eos", False))
        except (BadRequest, ValueError, TypeError) as e:
            h.send_json(400, _err(400, str(e)))
            return
        ignored = sorted(k for k in req if k not in _KNOWN)
        if not self.m.fast_prefill_available:
            cache_prompt = False                       # gemma: uncached (CobaltModel would raise)

        if stream:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Transfer-Encoding", "chunked")
            h.end_headers()

        det = _Detok(self.tok, ids[-1])
        t = {"first": None, "last": None}
        state = {"stop_type": "limit", "text": []}
        t0 = time.perf_counter()

        def on_token(i, tid):
            now = time.perf_counter()
            if t["first"] is None:
                t["first"] = now
            t["last"] = now
            eos = (tid == self.eos) and not ignore_eos
            piece = "" if eos else det.push(tid)
            if i + 1 == n_predict and not eos:
                piece += det.flush()
            state["text"].append(piece)
            if stream:
                self._write_event(h, {"index": 0, "content": piece, "tokens": [tid], "stop": False,
                                      "id_slot": 0, "tokens_predicted": i + 1,
                                      "tokens_evaluated": len(ids)})
            if eos:
                state["stop_type"] = "eos"
            return eos

        n_gen = max(n_predict, 1)                       # n_predict 0: prompt processing only
        out = self.m.generate(ids, n_gen, cache_prompt=cache_prompt,
                              on_token=on_token if n_predict > 0 else None,
                              suppress=(self.eos,) if ignore_eos else ())
        if n_predict == 0:
            out = []
            t["first"] = t["last"] = time.perf_counter()
        lr = self.m.last_request
        reused = int(lr.get("reused", 0))
        prompt_ms = (t["first"] - t0) * 1e3
        pred_ms = (t["last"] - t["first"]) * 1e3
        n = len(out)
        timings = {
            "cache_n": reused,
            "prompt_n": len(ids) - reused,
            "prompt_ms": prompt_ms,
            "prompt_per_token_ms": prompt_ms / max(1, len(ids) - reused),
            "prompt_per_second": 1e3 * (len(ids) - reused) / prompt_ms if prompt_ms else 0.0,
            "predicted_n": n,
            "predicted_ms": pred_ms,
            "predicted_per_token_ms": pred_ms / max(1, n - 1),
            "predicted_per_second": 1e3 * (n - 1) / pred_ms if pred_ms and n > 1 else 0.0,
            "queue_ms": (t0 - job.t_recv) * 1e3,
        }
        final = {
            "index": 0, "content": "" if stream else "".join(state["text"]),
            "tokens": [] if stream else out, "id_slot": 0, "stop": True, "model": self.name,
            "tokens_predicted": n, "tokens_evaluated": len(ids),
            "generation_settings": {"n_predict": n_predict, "cache_prompt": cache_prompt,
                                    "ignore_eos": ignore_eos, "sampler": "greedy",
                                    "n_ctx": self.n_ctx, "prefill_path": lr.get("path")},
            "stop_type": state["stop_type"], "truncated": False,
            # prompt tokens whose KV the NEXT request can reuse (generated tokens are not reused;
            # llama-server also counts those)
            "tokens_cached": len(ids),
            "timings": timings,
        }
        if ignored:
            final["ignored_params"] = ignored
            final["note"] = _GREEDY_NOTE
        if stream:
            self._write_event(h, final)
            h.wfile.write(b"0\r\n\r\n")
        else:
            h.send_json(200, final)
        self.n_served += 1

    def worker(self):
        """Run on the thread that owns the GPU (the main thread)."""
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                self._serve(job)
            except (BrokenPipeError, ConnectionResetError):
                pass                                   # client went away mid-stream
            except Exception as e:                     # noqa: BLE001 -- report, keep serving
                print(f"[prod serve] request failed: {e!r}", file=sys.stderr)
                try:
                    job.handler.send_json(500, _err(500, repr(e), "server_error"))
                except Exception:                      # noqa: BLE001 -- headers may be out already
                    job.handler.close_connection = True
            finally:
                job.done.set()

    # --------------------------------------------------------------------- http
    def handler_class(self):
        srv = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "cobalt-prod-serve"

            def setup(self):
                super().setup()
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            def log_message(self, fmt, *args):         # quiet: one line per request to stderr
                if srv.verbose:
                    super().log_message(fmt, *args)

            def send_json(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    return json.loads(self.rfile.read(n) or b"{}")
                except json.JSONDecodeError as e:
                    raise BadRequest(f"invalid JSON: {e}") from e

            def do_GET(self):
                if self.path.split("?")[0] == "/health":
                    if srv.ready:
                        return self.send_json(200, {"status": "ok"})
                    return self.send_json(503, _err(503, "Loading model", "unavailable_error"))
                if self.path.split("?")[0] == "/props":
                    return self.send_json(200, {"model": srv.name, "n_ctx": srv.n_ctx,
                                                "total_slots": 1, "sampler": "greedy",
                                                "requests_served": srv.n_served})
                self.send_json(404, _err(404, "File Not Found", "not_found_error"))

            def do_POST(self):
                path = self.path.split("?")[0]
                try:
                    req = self._body()
                except BadRequest as e:
                    return self.send_json(400, _err(400, str(e)))
                if not isinstance(req, dict):
                    return self.send_json(400, _err(400, "request body must be a JSON object"))
                if path in ("/completion", "/completions"):
                    if not srv.ready:
                        return self.send_json(503, _err(503, "Loading model", "unavailable_error"))
                    job = _Job(req, self)
                    srv.jobs.put(job)
                    job.done.wait()
                    return
                if not srv.ready:
                    return self.send_json(503, _err(503, "Loading model", "unavailable_error"))
                if path == "/tokenize":
                    ids = srv.tok(str(req.get("content", "")),
                                  add_special_tokens=bool(req.get("add_special", False)))["input_ids"]
                    return self.send_json(200, {"tokens": ids})
                if path == "/detokenize":
                    return self.send_json(200, {"content": srv.tok.decode(
                        [int(t) for t in req.get("tokens", [])], skip_special_tokens=False)})
                self.send_json(404, _err(404, "File Not Found", "not_found_error"))

        return H

    verbose = False


def serve(artifact: str, config: str | None = None, host: str = "127.0.0.1", port: int = 8080,
          n_ctx: int = 4096, system_file: str | None = None, warmup_lens=(32, 48, 64),
          verbose: bool = False) -> int:
    from . import CobaltModel
    t0 = time.perf_counter()
    srv = CompletionServer(n_ctx)
    srv.verbose = verbose
    try:
        httpd = _HTTPServer((host, port), srv.handler_class())
    except OSError as e:
        print(f"[prod serve] cannot listen on {host}:{port}: {e.strerror}. "
              "Pick a free port with --port.", file=sys.stderr)
        return 1
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[prod serve] listening on http://{host}:{port} (GET /health is 503 until ready)",
          file=sys.stderr, flush=True)
    m = CobaltModel.load_pretrained(artifact, config_dir=config, max_ctx=n_ctx)
    srv.attach(m)
    print(f"[prod serve] {m!r} loaded in {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    w = m.warm_runtime()
    print(f"[prod serve] runtime warm-up {w['ms']:.0f} ms (nothing cached)", file=sys.stderr)
    if not m.fast_prefill_available:
        print("[prod serve] this model family runs uncached (prompt caching is llama-family only)",
              file=sys.stderr)
    elif system_file:
        w = m.warmup(open(system_file).read(), suffix_lens=warmup_lens)
        print(f"[prod serve] system prompt cached: {w['prefix_tokens']} tokens, prefill "
              f"{w['prefill_ms']:.0f} ms, graph warm-up {w['capture_ms']:.0f} ms", file=sys.stderr)
    srv.ready = True
    print("[prod serve] ready", file=sys.stderr, flush=True)
    try:
        srv.worker()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
    return 0
