# Prompt caching and HTTP serving (BioMistral-7B)

This is the reference for `python -m prod serve`. For step-by-step commands, see
[REPRODUCTION.md §11](REPRODUCTION.md#11-biomistral-7b-served-over-http-with-prompt-caching).

## Overview

In most requests, a long fixed system prompt comes first and a short user input comes last.
The server keeps the KV cache (attention keys and values) of the previous prompt on the GPU.
For a new request, it finds the longest token-id prefix that the new prompt shares with the
cached prompt. It prefills only the tokens after that prefix. llama.cpp `llama-server` does the
same with `cache_prompt`.

Example: with a 1,950-token system prompt and a user input of 31–50 new tokens, prefill takes
about 30 ms instead of about 200 ms. The 40 decode steps (about 265 ms) are then most of the
request time.

Terms:

| term | meaning |
|---|---|
| warm request | a request whose system prompt is already in the cache; only the user input is prefilled |
| cold request | the first request to a newly started server; the whole prompt is prefilled |
| end-to-end (e2e) latency | client wall clock from sending the request to receiving the 40th token |
| TTFT | time to first token, measured by the client |
| P95 | 95th percentile |

Scope: BioMistral-7B (`blk1632_b4`, Llama family), batch 1, greedy decoding. MedGemma-27B
(Gemma3) has no prompt caching.

---

## 1. The server

```bash
export PYTHONPATH=$PWD/src
python -m prod serve artifacts/biomistral-7b-blk1632_b4 --port 18080 \
    --system-file src/prod/examples/system_prompt.txt
```

Any free port works. These documents use 18080 for `prod serve` and 18081 for `llama-server`.

| option | default | meaning |
|---|---|---|
| `--port` | 8080 | TCP port |
| `--host` | 127.0.0.1 | bind address; use `0.0.0.0` to accept clients from other machines |
| `-c`, `--ctx-size` | 4096 | KV cache capacity in tokens; prompt + `n_predict` must fit |
| `--system-file` | none | cache and pin this system prompt at start-up (§3, rule 4) |
| `--warmup-lens` | 32 48 64 | user-input lengths (tokens) for which `--system-file` captures CUDA graphs at start-up |
| `--config` | none | model config directory; only needed if the artifact has no `config.json` |
| `-v` | off | log every HTTP request |

The server opens the port immediately. `GET /health` returns `503` while the model loads, and
`200 {"status": "ok"}` when it is ready. Start-up takes about 7 s after the kernels are compiled.

On a new machine, run `python -m prod verify <artifact> --kernel` first. It compiles the decode
kernel (10–20 minutes). The first `serve` then compiles the prefill kernel (about 40 s).

The server needs only the Python standard library in addition to the model code.

### Endpoints

| endpoint | behaviour |
|---|---|
| `POST /completion` (also `/completions`) | generate; fields below |
| `GET /health` | `{"status": "ok"}`, or `503` while loading |
| `GET /props` | context size, slot count (1), sampler (greedy) |
| `POST /tokenize` | `{"content": str, "add_special": bool}` → `{"tokens": [...]}` |
| `POST /detokenize` | `{"tokens": [...]}` → `{"content": str}` |

`POST /completion` request fields. Names and meanings are the same as in `llama-server`.

| field | default | meaning |
|---|---|---|
| `prompt` | required | a string (tokenized with BOS), a list of token ids, or a list of strings and ids |
| `n_predict` | `-1` | tokens to generate; `-1` means until EOS or until the context is full |
| `cache_prompt` | `true` | reuse the KV cache of the shared prefix; `false` forces a full prefill |
| `ignore_eos` | `false` | continue generating after EOS; EOS is never returned |
| `stream` | `false` | server-sent events: one `data: {...}` chunk per token, then a final chunk |

The final response, or the final stream chunk (`"stop": true`), contains:

| key | meaning |
|---|---|
| `timings.prompt_n` | prompt tokens prefilled by this request |
| `timings.cache_n` | prompt tokens reused from the cache |
| `timings.prompt_ms` | prefill time |
| `timings.predicted_n`, `timings.predicted_ms` | generated tokens, decode time |
| `timings.queue_ms` | time spent waiting for earlier requests (not included in `prompt_ms`) |
| `tokens_cached` | prompt tokens that the next request can reuse |
| `stop_type` | `limit` or `eos` |

Each streamed token chunk has `content` (the text) and `tokens` (the token id).

Sampling fields (`temperature`, `top_k`, `top_p`, `seed`, `stop`, ...) are accepted and
ignored. If a request contains one, the response lists it under `ignored_params`.
`llama-server` with `temperature: 0` is also greedy, so the two servers can be compared.

### Example

```bash
curl -sN http://127.0.0.1:18080/completion --data-binary @src/prod/examples/request_2.json
```

```
data: {"index":0,"content":" Africas","tokens":[4700],"stop":false,...}
...
data: {"index":0,"content":"","stop":true,...,"tokens_cached":1996,
       "timings":{"cache_n":1953,"prompt_n":43,"prompt_ms":29.2,"predicted_n":40,"predicted_ms":264.9,...}}
```

Files in `src/prod/examples/`:

| file | content |
|---|---|
| `system_prompt.txt` | the 1,950-token system prompt: an instruction followed by PubMedQA abstracts (MIT licence), cut at 1,950 tokens |
| `user_inputs.json` | 28 different MedMCQA questions (Apache-2.0) with options and `Answer:`, in the order the client sends them |
| `request_1.json`, `request_2.json` | complete `/completion` request bodies: system prompt + user input 1 or 2, 40 tokens, streaming |

---

## 2. Python API

```python
import sys; sys.path.insert(0, "src")
from prod import CobaltModel

m = CobaltModel.load_pretrained("artifacts/biomistral-7b-blk1632_b4", max_ctx=4096)
m.warmup(system_text, suffix_lens=(32, 48, 64))   # cache and pin the system prompt, capture graphs
for q in questions:
    print(m.generate_text(q, 40, system=system_text))
print(m.last_request)       # {'reused': 1950, 'prefilled': 41, 'path': 'offset', ...}

out = m.generate(ids, 40, cache_prompt=True, on_token=lambda i, t: print(i, t))
```

`generate_text(q, system=...)` tokenizes the system prompt and the user input separately and
joins the token ids. The system-prompt tokens are therefore always the same.
`cache_prompt=False` forces a full prefill.

---

## 3. Rules for cached latency

1. **Put the system prompt first, and keep it byte-identical.** Reuse is by token id, starting
   at the first token. If one character changes (a timestamp, a patient id, a space), every
   token after it is computed again.
2. **Put the variable part last.** Only the tokens after the first difference are prefilled.
3. **Text prompts work.** When the server tokenizes `system + user` as one string, the last one
   or two tokens of the system prompt can merge with the start of the user text. Everything
   before that point is still reused. With the example files, every warm request reused 1,953
   tokens on both servers: the system prompt minus one merged token, plus the `\nQuestion:`
   header that all user inputs share.
4. **Pin the system prompt with `--system-file`.** Without it:
   * the first request after start-up is a full prefill (the cold request in §5);
   * the first warm request of each new length group captures a CUDA graph. This adds about
     120 ms, once per group.

   With `--system-file`, the server prefills the system prompt, captures the graphs and pins
   the prompt before `/health` returns ok. The first request is then already warm. Graphs are
   grouped by user-input length (rounded up to 64 tokens) and total length (rounded up to 256
   tokens). The defaults cover every 31–50-token input after a system prompt of about 2,000
   tokens. In Python, call `m.warmup(system_text)`.
5. **Run one server per distinct system prompt.** The GPU keeps only the last prompt and the
   pinned prompt. A request with a different system prompt is a full prefill (about 460 ms
   here). The next request with the original prompt is also a full prefill, unless that prompt
   is pinned. Restoring a pinned prompt takes about 1 ms. Each server holds its own copy of the
   weights (2.92 GB) and its own KV cache (0.125 MiB per token, 512 MiB at 4,096 tokens).
6. **The context is 4,096 tokens.** Prompt + `n_predict` must fit in `-c` (default 4096, the
   model's sliding window). Longer requests get HTTP 400. The server never truncates or shifts
   the context.
7. **Batch 1, one request at a time.** There is one model, one KV cache and one stream, like
   `llama-server -np 1`. Concurrent requests wait in arrival order. `timings.queue_ms` reports
   the wait.
8. **Greedy decoding only.** The highest-probability token is always taken.
9. **A cache miss always gives a correct result.** If a prompt shares fewer than 16 tokens with
   the cached prompt, it gets a full prefill. Old KV entries are never reused. Generated tokens
   are never reused; only prompt positions are.

   A cached prefill gives bit-identical K/V and first-token logits to an uncached prefill.
   Later tokens can still differ when the two highest logits are close, because the decode
   kernel is not deterministic from run to run. We measured up to 0.64 logit difference between
   two uncached runs on identical K/V. This happens with or without the cache. Through the
   server, a cached request matched an uncached request on the first token in 12 of 12 tests,
   and on all 40 tokens in 11 of 12 tests (one difference, at token 21).

---

## 4. Measurement protocol

The client is `python -m prod.bench_http` (standard library only). It sends the same requests to
`prod serve` and to `llama-server`:

| item | value |
|---|---|
| request | `system + user` as one text string, `n_predict` 40, `ignore_eos`, `stream`, `cache_prompt`, `temperature: 0`, `top_k: 1` |
| inputs | `src/prod/examples/`: the 1,950-token system prompt and 28 different user inputs; each user input makes the server prefill 31–50 new tokens |
| session | a newly started server; 1 cold request, 3 warm-up requests (not counted), 24 warm requests |
| e2e latency | client wall clock from just before sending (new TCP connection included) to the chunk with the 40th token |
| TTFT | to the first chunk with a token |
| decode | from the 1st to the 40th token |
| summary | cold: median and P95 over sessions; warm: median and P95 over all warm requests |

With `--server-cmd "<command>"`, the client starts a new server for each session and stops it
afterwards. Each session then has a real cold request. `--sessions 5` gives 5 cold and 120 warm
requests. The client prints a warning and exits with a non-zero code if a request returns fewer
than 40 tokens, or if a warm request prefills more than 64 tokens (the cache was not used).

llama.cpp settings we used (Q4_K_M, imatrix):

```bash
llama-server -m biomistral-7b-Q4_K_M.gguf -ngl 99 -fa on -c 4096 -np 1 --cache-prompt -b 512 -ub 512
```

We chose `-b 512 -ub 512` because it was the fastest setting in a sweep over
`-ub` ∈ {256, 512, 1024, 2048, 4096}, with `-b` = 2048 or `-b` = `-ub`. Cold: 563.9 ms; the
default `-b 2048 -ub 512` gave 564.4 ms. Warm requests took 298.8–300.2 ms with every setting.

---

## 5. Measured numbers

The client's own results (text prompts, the commands in REPRODUCTION.md §11, one server at a
time) are in [REPRODUCTION.md §11.4](REPRODUCTION.md#114-our-numbers): warm 296.2 ms
(CoBALT) against 300.1 ms (llama.cpp), cold 489.6 ms against 561.8 ms.

The table below is a separate, more detailed measurement. It was taken with a different driver
script that is not part of the package.

* Hardware: one MIG 2g.48gb slice of an RTX PRO 6000 Blackwell (94 SMs, 770.8 GB/s measured
  read bandwidth).
* Both servers ran at the same time on the same slice, pinned to the same 8 CPU cores. The
  driver sent requests to the two servers in turn.
* Prompts were sent as token ids, so both servers received identical inputs.
* Each request: the same 1,950-token system prompt, plus one of 192 different MedMCQA
  questions (31–50 new tokens), 40 generated tokens.
* 5 sessions per server.

| | llama.cpp Q4_K_M (`llama-server`) | CoBALT `blk1632_b4` (`prod serve`) |
|---|---|---|
| warm e2e, median (120 requests) | 297.7 ms | 294.4 ms |
| warm e2e, P95 | 300.7 ms | 295.2 ms |
| warm TTFT, median | 15.7 ms | 30.2 ms |
| user-input prefill, server `prompt_ms`, median | 14.9 ms | 28.9 ms |
| decode at about 2,000 tokens of context | 138.3 tok/s | 147.6 tok/s |
| cold e2e, median (5 requests) | 562.8 ms | 485.7 ms |
| cold TTFT (whole 2,000-token prompt) | 277.9 ms | 206.0 ms |
| new system prompt (cache miss) | 588–596 ms the first time, 374–381 ms after that | 458–470 ms |
| back to the first system prompt | 377.0 ms (`llama-server` keeps it in host RAM) | 459.1 ms; about 292 ms if pinned with `--system-file` |
| text prompts, warm e2e median (24 requests) | 301.3 ms | 294.9 ms |

* Warm requests: about equal (CoBALT 1.1% faster). llama.cpp prefills the user input twice as
  fast. CoBALT decodes 7% faster. The 40 decode steps are most of the time for both.
  CoBALT's P95 is within 1 ms of its median.
* Cold requests: CoBALT is 14% faster, because it prefills the 2,000-token prompt in about
  200 ms.
* Changing system prompts: `llama-server` is faster, unless you pin the prompt or run one
  server per prompt (§3, rule 5).

### Other GPUs

We have not measured an RTX 4090. Results on other GPUs differ, and the ratio between the two
servers can change. To compare them on your card, run the client (§4) with both servers on the
same card and the same inputs.
