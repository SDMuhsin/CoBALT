# `prod`: the CoBALT deployment package

`prod` is the supported command-line and Python interface to the implementation in
`../cobaltkernel/`. Partner documentation is in [`../../docs/`](../../docs/README.md); start
with [`docs/REPRODUCTION.md`](../../docs/REPRODUCTION.md).

Two models ship: MedGemma-27B (four recipes) and BioMistral-7B (one recipe, `blk1632_b4`, on
the tensor-core decode build). The same commands work for both. The weight layout is read from
the artifact's `manifest.json`, and the model from the `config.json` beside the weights.

## The usual workflow

You normally skip stages 1 and 2 (quantize, pack). The git repository has no weights: they
and the calibration set are sent as a separate archive. Unpack it at the repository root;
the artifact is then ready to use.

```bash
git clone <repo> && cd <repo>
tar -xf cobalt-biomistral-bigfiles.tar        # at the repo root; adds results/ and artifacts/
sha256sum -c SHA256SUMS

export PYTHONPATH=$PWD/src
python -m prod doctor                                       # is this machine ready?
python -m prod verify   artifacts/biomistral-7b-blk1632_b4  # ~2 s, no GPU
python -m prod verify   artifacts/biomistral-7b-blk1632_b4 --kernel   # kernel vs torch reference
python -m prod generate artifacts/biomistral-7b-blk1632_b4 --prompt "..." -n 64
python -m prod serve    artifacts/biomistral-7b-blk1632_b4 --port 18080  # llama-server-style HTTP (see below)
python -m prod bench    artifacts/biomistral-7b-blk1632_b4 --prompt 512 --gen 128
```

### Serving BioMistral-7B over HTTP with prompt caching

`python -m prod serve` implements the `llama-server` `POST /completion` fields `prompt`,
`n_predict`, `cache_prompt`, `ignore_eos` and `stream` (greedy, batch 1), plus `GET /health`.
It reuses the KV cache of the longest shared token-id prefix. With a fixed system prompt, only
the user input is prefilled.

```bash
python -m prod serve artifacts/biomistral-7b-blk1632_b4 --port 18080 \
    --system-file src/prod/examples/system_prompt.txt
curl -sN http://127.0.0.1:18080/completion --data-binary @src/prod/examples/request_1.json

# cached-latency client: 5 fresh-server sessions, 1 cold + 3 warm-up + 24 warm requests each
python -m prod.bench_http --url http://127.0.0.1:18080 --sessions 5 \
    --server-cmd "python -m prod serve artifacts/biomistral-7b-blk1632_b4 --port 18080" --out cobalt.json
```

The same client works with `llama-server`. In Python:

```python
m = CobaltModel.load_pretrained("artifacts/biomistral-7b-blk1632_b4", max_ctx=4096)
m.warmup(system_text)                                   # cache + pin the system prompt
print(m.generate_text(question, 40, system=system_text))
print(m.last_request)                                   # {'reused': 1950, 'prefilled': 41, ...}
```

Keep the system prompt first and byte-identical, put the variable part last, run one server
per distinct system prompt, and stay within 4,096 tokens. Steps:
[`docs/REPRODUCTION.md`](../../docs/REPRODUCTION.md) §11. Rules, protocol and numbers:
[`docs/PROMPT_CACHING.md`](../../docs/PROMPT_CACHING.md).

The MedGemma-27B archive (`cobalt-bigfiles.tar`) unpacks the same way, to
`artifacts/medgemma-27b-<recipe>`. Neither model needs `--config`: `config.json` and the
tokenizer are beside the weights. `python -m prod recipes` lists the recipes, and
`python -m prod targets` lists the models and each recipe's results on them.

Two things that look like bugs but are not:

* The first `verify --kernel` or `generate` runs nvcc for 10–20 minutes and prints nothing.
  The build is cached afterwards.
* If a build is interrupted, torch leaves a zero-byte `lock` file, and the next run waits
  forever without using the GPU. Delete the lock under `TORCH_EXTENSIONS_DIR` and run again.

To build an artifact yourself (stages 1 and 2), you need a Hugging Face checkpoint and a
calibration file. It takes hours for a 27B model and about 6 minutes for BioMistral-7B. See
`docs/REPRODUCTION.md` §3–§4.

## Module map

| module | stage | what it is |
|---|---|---|
| `env.py` | — | toolchain and device configuration; `doctor` preflight |
| `recipes.py` | — | **the shipped arms (`RECIPES`) and models (`TARGETS`), pinned end to end** |
| `quantize.py` | 1 | HF checkpoint → raw CoBALT artifact |
| `pack.py` | 2 | raw artifact → CBK1 packed artifact (the VRAM image) |
| `verify.py` | 3 | structural and numerical checks, then kernel vs torch reference |
| `model.py` | 4 | `CobaltModel`: load, prefill, decode, generate, `warmup` |
| `prefix_cache.py` | 4 | prompt caching: longest-common-prefix KV reuse + snapshots |
| `bench.py` | 5 | decode throughput, phase breakdown, comparison to reference |
| `server.py` | 4 | `python -m prod serve`: llama-server-compatible `/completion` (stdlib HTTP) |
| `bench_http.py` | 5 | streaming HTTP latency client (drives `prod serve` and `llama-server` alike) |
| `examples/` | — | the system prompt, 28 user inputs and two `/completion` bodies the latency numbers were measured with |
| `cli.py` | — | `python -m prod <command>` |
| `selftest.py` | — | fast end-to-end check of the package itself |
| `_bridge.py` | — | import plumbing to `../cobaltkernel/` |

## Recipes and targets

A **recipe** (also called an arm) is one fixed configuration: quantizer flags, packer flags
and the kernel settings that belong to the weight layout. It does not depend on the model:
the same `blk1632_b4` recipe built the MedGemma-27B and the BioMistral-7B artifacts.

A **target** is a shipped model: the per-model kernel tuning added on top of the recipe (for
BioMistral-7B, see `docs/KERNELS.md` §6), and the numbers each recipe measured on that model.
`recipes.activate(recipe, model_cfg)` applies both. A model without a target runs the recipe
without per-model tuning, and `bench` prints its result without a ratio.

## What this package adds

It contains no copy of the quantizer, the packer, the CUDA kernels or the reference model. It
adds:

1. One supported command per stage.
2. A fixed configuration per shipped recipe and model. The kernel reads about 40 environment
   variables; eleven are diagnostics that intentionally compute a wrong result.
   `recipes.activate()` sets the recipe's values and unsets every diagnostic.
3. Automatic detection of the GPU architecture and SM count.
4. Checks to run before you use a build: `verify` finds packing errors, and `verify --kernel`
   compares the kernel with a torch reference built from the same packed bytes.
5. `bench` prints ratios against our numbers only for a model we measured.

## Adding a recipe or a model

A recipe: add a `Recipe` to `recipes.py` (quantizer flags, packer flags, kernel
environment), and register its layout signature in `model._BY_LAYOUT` so artifacts are
recognised. A model: add a `Target` keyed by the `model_type` and `hidden_size` in its
`config.json`, with its tuning and your measured numbers. `python -m prod.selftest` checks
that the tuning uses valid settings.
