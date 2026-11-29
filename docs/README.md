# CoBALT kernels: partner documentation

This repository contains custom CUDA inference kernels for two CoBALT-compressed models:
MedGemma-27B (Gemma3 family) and BioMistral-7B (Llama/Mistral family). It also contains the
quantization pipeline that produces the weights.

## Quick start: run the cached HTTP server and measure it

To serve BioMistral-7B over HTTP with prompt caching and measure its latency against
llama.cpp, follow
[REPRODUCTION.md §11](REPRODUCTION.md#11-biomistral-7b-served-over-http-with-prompt-caching).
On a new machine, `verify --kernel` builds the kernels once (10–20 minutes).

```bash
tar -xf cobalt-biomistral-bigfiles.tar      # at the root of your clone (see below)
export PYTHONPATH=$PWD/src
python -m prod verify artifacts/biomistral-7b-blk1632_b4 --kernel     # builds the kernels once
python -m prod.bench_http --url http://127.0.0.1:18080 --sessions 5 \
    --server-cmd "python -m prod serve artifacts/biomistral-7b-blk1632_b4 --port 18080" \
    --out cobalt.json
```

## Documents

| document | read it for |
|---|---|
| [REPRODUCTION.md](REPRODUCTION.md) | start here: set up, verify, benchmark and serve on your own GPU |
| [PROMPT_CACHING.md](PROMPT_CACHING.md) | reference for `python -m prod serve`: HTTP API, caching rules, measurement protocol, full numbers |
| [FORMAT.md](FORMAT.md) | the CBK1 weight format: bit layout, bits-per-weight accounting, how to write your own reader |
| [KERNELS.md](KERNELS.md) | how the kernel is built, which source file does what, what to tune when porting |

## You also need the big-files archive

The git repository has all of the code and documentation, but no weights. `.gitignore`
excludes `results/`, and the compressed weights were never in git. We send the data as a
separate archive per model:

| model | archive |
|---|---|
| BioMistral-7B | `cobalt-biomistral-bigfiles.tar` |
| MedGemma-27B | `cobalt-bigfiles.tar` |

Unpack the archive at the root of your clone. Every path the code uses then exists. Both
archives can be unpacked into the same clone.

```bash
git clone <repo> && cd <repo>
tar -xf cobalt-biomistral-bigfiles.tar   # adds results/ and artifacts/, overwrites nothing
sha256sum -c SHA256SUMS
```

The archive contains the packed weights (with `config.json` and the tokenizer beside them)
and the calibration set. It contains no code and no documentation.

With the archive in place, stages 1 and 2 of [REPRODUCTION.md](REPRODUCTION.md) (quantize
and pack) are already done. You do not need a Hugging Face download or a quantization run.
Read REPRODUCTION.md §0, then §5–§8. For HTTP serving with prompt caching, read §11.

Without the archive, `python -m prod quantize` fails at once because the calibration file is
missing. [REPRODUCTION.md](REPRODUCTION.md) §3 explains how to use your own.

## What this is

Each weight matrix is pruned to 50% sparsity, and the remaining weights are quantized to 4 or
6 bits. A single persistent CUDA kernel then runs a whole transformer forward step in one
cooperative launch. There is no per-layer kernel launch, no cuBLAS call and no host round
trip inside a decode step.

Terms used in these documents:

| term | meaning |
|---|---|
| recipe (also "arm") | one shipped compression configuration, for example `blk1632_b4` |
| bpw | bits per weight of the compressed matrices ([FORMAT.md](FORMAT.md) §7) |
| MIG 2g.48gb slice | a Multi-Instance GPU partition of an RTX PRO 6000 Blackwell: 94 SMs, 48 GB, 770.8 GB/s measured read bandwidth. All our numbers were measured on one such slice |
| TTFT | time to first token |
| decode | generating tokens after the first one |
| prefill | processing the prompt before the first generated token |
| medical avg | mean accuracy on MedQA, PubMedQA and MedMCQA |

## Shipped models and measured numbers

All numbers below were measured on one MIG 2g.48gb slice of an RTX PRO 6000 Blackwell. We have
not measured an RTX 4090.

### BioMistral-7B, one recipe: `blk1632_b4`

512-token prompt, 128 generated tokens, batch 1. llama.cpp ran in the same time window,
interleaved with our runs and pinned to the same CPU cores. Mean of two passes.

| | llama.cpp Q4_K_M (imatrix) | CoBALT `blk1632_b4` |
|---|---|---|
| bpw / artifact size | 4.8 / 4.37 GB | 3.19 / 2.92 GB |
| decode | 143.8 tok/s | 164.3 tok/s (1.14×) |
| TTFT, 512-token prompt | 77 ms | 112 ms |
| medical avg | 53.23 | 49.72 |
| wikitext perplexity | 13.57 | 15.47 |

The bf16 model scores 53.47 on the medical average. On this 7B model the speed and size
advantages hold, but quality does not: `blk1632_b4` is 3.5 points below Q4_K_M on the medical
average. We ship the artifact as measured. See [REPRODUCTION.md](REPRODUCTION.md) §8.

### BioMistral-7B over HTTP with prompt caching

The same artifact, served by `python -m prod serve`. Each request is a 1,950-token system
prompt plus a new user input (31–50 new tokens to prefill), and generates 40 tokens. Latency is
measured by the client `python -m prod.bench_http`, from sending the request to receiving the
40th token, with the commands in REPRODUCTION.md §11. 5 sessions per server. A warm request
reuses the cached system prompt. A cold request is the first request to a newly started server.

| | llama.cpp Q4_K_M (`llama-server`) | CoBALT `blk1632_b4` (`prod serve`) |
|---|---|---|
| warm request, median / P95 (120 requests) | 300.1 / 302.8 ms | 296.2 / 297.2 ms |
| cold request, median (5 requests) | 561.8 ms | 489.6 ms |

We have not measured an RTX 4090. To compare the two servers on your card, run the client
with both servers (REPRODUCTION.md §11.3).

### MedGemma-27B, four recipes

512-token prompt, 128 generated tokens, batch 1. llama.cpp Q4_K_M on the same slice decodes
at 40.1 tok/s from a 16.6 GB file. `blk1632_b4` decodes 1.17× faster from 0.66× the weight
bytes.

| recipe | bpw | artifact size | decode | medical avg | use it when |
|---|---|---|---|---|---|
| `dense4` | 4.1875 | 14.2 GB | 41.8 tok/s | 62.47 | you want the control, or the simplest format |
| `blk1632_b4` | 3.1875 | 11.0 GB | 46.9 tok/s | 62.25 | latency and memory matter most |
| `blk1632_b4_oproj` | 3.2408 | 11.1 GB | 46.7 tok/s | 63.59 | default: best quality per byte |
| `blk1632_b6_oproj4` | 4.1875 | 14.2 GB | 37.2 tok/s | 64.39 | best quality at the same size as `dense4` |

The bf16 model scores 61.65 on the medical average, from a 54 GB checkpoint.
`python -m prod recipes` prints the recipes, and `python -m prod targets` prints the models.
Both print the full measurement conditions.
