# Reproduction guide

Everything needed to build a CoBALT artifact from a Hugging Face checkpoint, verify it,
and run it with the custom CUDA kernels on your own GPU server. Two models ship:
MedGemma-27B (four recipes) and BioMistral-7B (one recipe). Every command below works for
both; only the artifact directory changes. BioMistral-7B can also be served over HTTP with
prompt caching (§11).

Read §1 before you start. §1.3 covers the most common setup problems.

A recipe (also called an arm) is one shipped compression configuration, for example
`blk1632_b4` (§2). All our numbers were measured on one MIG 2g.48gb slice of an RTX PRO 6000
Blackwell: a Multi-Instance GPU partition with 94 SMs and 48 GB.

---

## 0. If you have the big-files archive, skip stages 1 and 2

The repository does not contain two things you need: the calibration set (`.gitignore`
excludes `results/`) and the compressed weights. We send them as a separate archive. Unpack
it at the root of your clone; the files then land where the code expects them. The archive
contains no code and no documentation.

```bash
git clone <repo> && cd <repo>
tar -xf cobalt-biomistral-bigfiles.tar   # at the repository root; adds results/ and artifacts/
sha256sum -c SHA256SUMS                  # optional; detects a truncated download

export PYTHONPATH=$PWD/src
python -m prod doctor                                              # §1.3
python -m prod verify   artifacts/biomistral-7b-blk1632_b4         # §5, ~2 s, no GPU
python -m prod verify   artifacts/biomistral-7b-blk1632_b4 --kernel   # §5, kernel vs torch reference
python -m prod generate artifacts/biomistral-7b-blk1632_b4 --prompt "A 54-year-old presents with" -n 64
python -m prod bench    artifacts/biomistral-7b-blk1632_b4 --prompt 512 --gen 128 --out bench.json   # §7
```

To serve BioMistral-7B over HTTP with prompt caching and measure cached latency, continue
with §11.

The MedGemma-27B archive is `cobalt-bigfiles.tar`. It unpacks the same way, to
`artifacts/medgemma-27b-<recipe>`. Both archives can be unpacked into one clone.

What an archive adds:

| path | what it is | needed for |
|---|---|---|
| `artifacts/<model>-<arm>/` | packed CBK1 weights, plus `config.json` and the tokenizer | everything below |
| `results/accel4bit/calib_*` | the calibration set the recipes pin | **only** if you re-run stage 1 |

The weights are already built, so stages 1 (§3) and 2 (§4) are done. You do not run the
quantizer, and you do not need the calibration file. You do not need `--config` or a Hugging
Face download either: `config.json` and the tokenizer are beside the weights. The recipe is
read from `manifest.json`, and the model target (per-model kernel tuning and reference
numbers) from `config.json`. An artifact therefore cannot be paired with the wrong kernel
configuration.

Read §1 (prerequisites), §5 (what verify checks), §7 (measurement protocol) and §8 (where this
design does not win). §3 and §4 describe how the weights were made; you do not need to run
them.

We recommend this path for reproducing our numbers. The calibration data and the quantizer
are then identical on both sides, so any difference comes from the kernel or the hardware.

---

## 1. Prerequisites

### 1.1 Hardware

| requirement | why |
|---|---|
| NVIDIA GPU, compute capability **8.0+** (Ampere or newer) | the prefill kernel uses `mma.sync.m16n8k16.bf16`, which is sm_80+ |
| **cooperative launch** support | the whole design is one `cudaLaunchCooperativeKernel` per step |
| VRAM ≥ artifact + KV cache | MedGemma-27B: 11.0–14.2 GB of weights, plus ~0.48 MiB per token of context; BioMistral-7B: 2.9 GB plus 0.125 MiB per token |

Our numbers were measured on one MIG 2g.48gb slice of an RTX PRO 6000 Blackwell
(compute capability 12.0, 94 SMs, 770.8 GB/s measured read bandwidth). The kernels run on
Ampere, Ada, Hopper and Blackwell cards. Decode speed is limited by memory
bandwidth, so tok/s changes with the card's bandwidth.

A 24 GB card is enough for MedGemma-27B. The KV cache needs 0.484 MiB per token for every
recipe. For the 11 GB recipes:

| context | weights | KV cache | total |
|---|---|---|---|
| 2 048 | 10.4 GB | 1.0 GB | 11.4 GB |
| 4 096 | 10.4 GB | 1.9 GB | 12.3 GB |
| 16 384 | 10.4 GB | 7.7 GB | 18.1 GB |

BioMistral-7B fits on any 8 GB card. Its KV cache needs 0.125 MiB per token (32 layers,
8 KV heads of 128, bf16), so the 2.92 GB artifact plus a 16k-token context needs less than
5 GB. The peak we measured (512-token prompt, 128 generated tokens, in-kernel batch of 8) was
3.9 GB.

Serving needs much less memory than quantizing. §3 streams a 27B checkpoint through a 48 GB
GPU. If your card is smaller, use the prebuilt archive (§0) instead of building the artifact.
Quantizing BioMistral-7B needs 5.6 GB and takes about six minutes.

### 1.2 Software

```
python >= 3.10
torch  >= 2.4    (built against the same CUDA major version as your nvcc)
CUDA toolkit     nvcc on PATH, or CUDA_HOME exported
ninja            pip install ninja   -- torch shells out to the BINARY
safetensors, numpy
transformers     only for quantization and the tokenizer helpers
```

The CUDA extension is JIT-compiled by `torch.utils.cpp_extension` on first use and cached
afterwards in `TORCH_EXTENSIONS_DIR`. There is nothing to `pip install` and no build step
of your own. The first build takes 10–20 minutes, because `megakernel.cu` is one large
templated file and nvcc compiles it on one thread. Nothing is printed while it compiles. §9
explains how to tell a running compile from a blocked one. Each recipe and each batch size
has its own build directory, so each one is built once.

### 1.3 Check the machine before anything else

```bash
export PYTHONPATH=/path/to/repo/src
python -m prod doctor
```

This prints the detected compute capability, SM count, nvcc version, ninja location and
build environment. For each problem it finds, it prints a message and exits with a non-zero
code. Fix every reported problem before you continue; otherwise you get a less clear error
later.

The two most common problems:

* **`ninja` not found.** It is installed in your venv's `bin/`, and torch calls the binary by
  name. Calling `…/venv/bin/python` by absolute path is not enough; the venv's `bin` must be
  on `PATH`.
* **Cache directories on a small home volume.** The JIT build cache, the CUDA cache and
  the HF cache all land under `$HOME` by default. Point `COBALT_CACHE` (and `HF_HOME`,
  `TMPDIR`) at a large volume if your home quota is tight.

`doctor` checks the toolchain and the device: compute capability, nvcc, ninja and
cooperative launch. It does not check that your nvcc supports your GPU's compute capability,
that free VRAM is larger than the artifact, or that input files exist. A clean
`"blockers": []` therefore does not guarantee that the next command works. If nvcc reports
`Unsupported gpu architecture 'compute_XXa'`, your CUDA toolkit is too old for your card.
Choose the CUDA toolkit version for your GPU generation, not only for torch.

You can also check the package itself, which needs no GPU and no artifact:

```bash
python -m prod.selftest
```

It checks that every recipe still produces the exact command line that built the shipped
artifacts, and that all diagnostic settings are cleared. Run it after changing
anything under `src/prod/`.

### 1.4 Layout

```
src/prod/            this package -- one entry point per stage
src/cobaltkernel/    the implementation: quantizer, packer, CUDA sources, reference model
  csrc/              the CUDA kernels (see docs/KERNELS.md)
docs/                this documentation
```

`src/prod` contains no copy of the algorithms or the CUDA code. It provides one supported
command per stage, one fixed configuration per shipped recipe, and the checks that tell you
whether a build is good. Both directories are required.

---

## 2. Pick a recipe

```bash
python -m prod recipes                 # all four recipes, with what each measured per model
python -m prod recipes blk1632_b4      # one recipe
python -m prod targets                 # the two shipped models, their tuning, the protocol
```

A **recipe** (also called an arm) is one shipped configuration with every setting fixed:
quantizer flags, packer flags, and the kernel settings that belong to the weight layout. A
recipe does not depend on the model: the same `blk1632_b4` recipe built the MedGemma-27B and
the BioMistral-7B artifacts. A **target** is one shipped model: the per-model kernel tuning
added on top of the recipe, and the numbers each recipe measured on that model.

The artifact's `manifest.json` identifies its recipe (`prod.recipe_for_artifact`), and its
`config.json` selects the target. An artifact therefore cannot be paired with the wrong kernel
configuration. A model with no target runs the recipe without per-model tuning.

For MedGemma-27B, use `blk1632_b4_oproj` unless you have a reason not to. It has the best
quality per byte of the four recipes, and its decode rate is within 0.4% of the fastest.
BioMistral-7B ships `blk1632_b4` only.

> **Diagnostic settings.** The kernel reads about 40 environment variables. Eleven of them
> (`COBALT_BLK1632_NOOVH`, `COBALT_ATTN_DIAG`, `COBALT_BLK1632_HALFJ`, `COBALT_BLK1632_NOLD`,
> `COBALT_XSYNC`, `COBALT_BLK1632_NOXB`, ...) are diagnostics that intentionally compute a
> wrong result, to measure the cost of one part of the kernel. If one of them is set in your
> shell, the model runs fast but generates worse text, with no error. Every `prod` command
> runs inside `recipes.activate()`, which sets the recipe's values and unsets every
> diagnostic.

---

## 3. Stage 1 — quantize

```bash
python -m prod quantize \
    --recipe blk1632_b4_oproj \
    --model  /models/medgemma-27b-text-it \
    --out    /artifacts/medgemma-27b-raw
```

Add `--dry-run` first to see the exact underlying command.

The model is never materialised: decoder layers are constructed on `meta` and their
weights streamed from the snapshot one layer at a time, with calibration activations held
in pinned host memory. A 27B model therefore quantizes inside a 48 GB slice — but it takes
**hours**, so run it detached:

```bash
setsid nohup python -m prod quantize ... > quant.log 2>&1 < /dev/null & disown
```

Progress is one line per layer in the log. Output: `layer_XX.safetensors` per decoder
layer plus `manifest.json` recording the full quantizer configuration.

### What the quantizer does

Per matrix, using a calibration set of 128 sequences × 2048 tokens:

1. **Wanda importance** `|W_ij| · ‖X_j‖₂`: weight magnitude times the norm of the input
   column.
2. **Row and column quantile normalisation** (the "column balance", exponent β = 0.5). This
   step is specific to CoBALT. Dividing by per-row and per-column quantiles before selection
   keeps every input column from losing most of its weights.
3. **Selection**: either one global top-k over the matrix (`dense4`), or, with
   `mask_block=32`, exactly 16 kept weights in every aligned block of 32 input columns. Both
   give exactly 50% sparsity.
4. **OBS compensation**: the error from pruning is moved into the kept weights using
   `H = XᵀX + λI` from the calibration pass. This preserves the layer's output, not its
   weights.
5. **Per-column scale and group-128 asymmetric round-to-nearest (RTN) quantization** of the
   kept weights.

Steps 1, 2, 4 and 5 are the same in all four recipes. Only step 3 changes, and, for
`blk1632_b6_oproj4`, the number of bits. The BioMistral-7B artifact is the
plain `blk1632_b4` recipe applied to the BioMistral-7B checkpoint: same calibration set,
same 128 sequences, same flags (`python -m prod quantize -r blk1632_b4 --model <snapshot>`).

### Calibration data

> **On a new clone, stage 1 fails here.** The recipes use
> `results/accel4bit/calib_ultrachat_512x2048.txt`. `.gitignore` excludes `results/`, so the
> file is not in the repository, and stage 1 stops with `FileNotFoundError`. `doctor` does
> not check for it. Choose one:
>
> * `--calib wikitext2`: built in, downloaded automatically. This is not the data our
>   recipes were calibrated on, so expect small quality differences.
> * `--calib-file <your own text>`: one sample per block, blocks separated by a blank line.
>   This is the best choice for deployment: use text similar to your traffic.
> * Regenerate our file with `src/accel4bit_dump_calib.py`. It downloads
>   ultrachat_200k/train_sft and packs it the same way (seed 42, 2048 tokens).
>
> The big-files archive (§0) contains this file at this path. Reproducing our numbers does
> not run this stage.

The calibration file has 512 sequences from ultrachat_200k/train_sft (seed 42, packed to 2048
tokens); the quantizer uses the first 128. Calibrate on text similar to your deployment
traffic. The compensation step fits the input covariance, and a mismatch causes a quality loss
that kernel changes cannot recover.

---

## 4. Stage 2 — pack

```bash
python -m prod pack \
    --recipe blk1632_b4_oproj \
    --raw    /artifacts/medgemma-27b-raw \
    --out    /artifacts/medgemma-27b-cbk1 \
    --model  /models/medgemma-27b-text-it
```

This takes minutes. `--model` is required because the embedding / lm_head and the RMSNorm
weights are read from the Hugging Face checkpoint; the quantizer writes only the seven linear
layers of each decoder layer.

The output directory is a byte-for-byte image of what the kernel reads. Loading is `open()`
plus `cudaMemcpy`, with no unpacking, so the bytes on disk equal the bytes in VRAM. `manifest.json` gives every array's offset and length. The command prints the
bpw accounting; check it against the recipe:

```json
{ "params": 25598361600, "packed_bytes": 10871635968, "bpw_packed": 3.2408 }
```

Format details, including how to write your own reader: [FORMAT.md](FORMAT.md).

---

## 5. Stage 3 — verify

Run this before any benchmark. It takes about two seconds and needs no kernel build.

```bash
python -m prod verify /artifacts/medgemma-27b-cbk1
```

It reads the packed bytes back with the torch dequantizer and asserts:

* every blob is long enough for the arrays the manifest places in it;
* the bpw accounting recomputes from the per-matrix byte counts;
* the dequantized weights are finite and ~50% zero;
* for the 16:32 layouts, every aligned 32-column block of every row has exactly 16 kept
  weights. The decoder is only correct when this holds;
* every pruned position decodes to exactly 0.0.

The last check is the most important one, and it matters if you write your own reader. An
asymmetric quantizer stores a zero-point, so a pruned position decodes as
`(0 − zero) · scale`. This is not zero unless the packer placed the zero on a representable
code. If it is wrong, the model still produces fluent text but scores lower on every task.

### Full kernel verification

```bash
python -m prod verify artifacts/biomistral-7b-blk1632_b4 --kernel      # config.json beside the weights
python -m prod verify /artifacts/medgemma-27b-cbk1 --config /models/medgemma-27b-text-it --kernel
```

This builds the CUDA extension and compares the kernel with a pure-torch reference forward
pass (`src/cobaltkernel/ref_gemma3.py` or `ref_llama.py`, selected from `config.json`). The
reference dequantizes the same packed bytes, so a difference can only come from a kernel bug,
not from quantization. It reports:

* per-position max |logit difference| and argmax agreement over the whole prompt;
* 32 greedy decode steps, token for token, free-running and teacher-forced;
* batch M=4 over four prompts against four separate M=1 runs. On the row-loop build (every
  MedGemma recipe) the results must be bit-exact. On the tensor-core decode build that serves
  BioMistral-7B, M=1 computes qkv/o_proj with `mma` and f32 partial sums, while M>1 uses the
  row loop. There the check requires identical greedy tokens and max |logit diff| ≤ 0.5
  (measured 0.09–0.14; one bf16 ulp at these values). `prod` selects the rule from the active
  kernel configuration and prints it with the result;
* prefill-kernel → decode-kernel handoff through the shared KV cache.

An exact tie in the reference's top-2 logits counts as agreement in every check. bf16
logits between 16 and 32 lie on a 0.125 grid, so the reference cannot decide a tie. In the
free-running greedy check, a tie makes the two token streams differ from that point on. The
rule there is: the tokens before the tie must match, and the teacher-forced check covers the
rest. (The teacher-forced check feeds the kernel the reference's tokens and compares every
step.) The verifier reports every tie it used. On BioMistral-7B the default prompt has one
such tie at the eighth generated token. The tensor-core build's f32 atomic sums decide that
tie randomly. For this reason the teacher-forced check, not the free-running one, is the
decode check that must pass.

Keep `--prompt-len` at its default of 1152. The pass threshold below was set at that length;
over only 128 positions, a single difference changes the result by 0.8 points.

**The pass threshold is 98.5% argmax agreement, not 100%.** Two bf16 implementations of this
model that are mathematically identical (Hugging Face eager and sdpa attention) agree on only
98.61% of argmax positions, because the order of bf16 additions changes the result. 98.5% or
more, with a matching greedy token stream, is a pass. A result of 100% usually means you are
comparing something with itself.

---

## 6. Stage 4 — serve

```python
import sys; sys.path.insert(0, "/path/to/repo/src")
from prod import CobaltModel

m = CobaltModel.load_pretrained("artifacts/biomistral-7b-blk1632_b4", max_ctx=2048)
# or, for an artifact without config.json beside the weights:
# m = CobaltModel.load_pretrained("/artifacts/medgemma-27b-cbk1",
#                                 config_dir="/models/medgemma-27b-text-it", max_ctx=2048)

print(m.generate_text("A 54-year-old presents with crushing chest pain and",
                      max_new_tokens=128))
```

or from the shell:

```bash
python -m prod generate /artifacts/medgemma-27b-cbk1 \
    --config /models/medgemma-27b-text-it \
    --prompt "A 54-year-old presents with" -n 64
```

The recipe is inferred from the artifact manifest; pass `recipe=` to override.

* `m.prefill(ids)` — the whole prompt in one cooperative launch, returns logits.
* `m.step(tokens, positions)` — one decode launch; token ids travel in the kernel
  parameter block, so a decode step performs *no* host-to-device copy at all.
* `m.generate(ids, n)` — the two composed, greedy.
* `m.stats` — recipe, bpw, bytes streamed per token, grid size.

**Prompt caching and HTTP serving (BioMistral-7B).** `python -m prod serve <artifact>`
provides a llama-server-compatible `POST /completion` (streaming, `cache_prompt`, greedy,
batch 1). It reuses the KV cache of the system prompt and prefills only the user input.
Steps: §11. Reference: [PROMPT_CACHING.md](PROMPT_CACHING.md).

**Batching.** `batch=M` selects the in-kernel batch size, `M ∈ {1, 2, 4, 8}`. It is a
compile-time parameter, so a new value triggers a rebuild. This design is fastest at M=1;
see §8.

---

## 7. Stage 5 — benchmark

```bash
python -m prod bench /artifacts/medgemma-27b-cbk1 \
    --config /models/medgemma-27b-text-it \
    --prompt 512 --gen 128 --out bench.json
```

Protocol: a 512-token prompt through the prefill kernel, then 128 tokens through the
decode kernel, greedy, batch 1. `decode_tok_s` covers tokens 2 to 128 only, so TTFT is not
included.

The output ends with a comparison against our measurement of the same recipe on the same
model (the target is read from the artifact's `config.json`). On other hardware the absolute
tok/s will differ, because decode speed follows memory bandwidth. The ratios between recipes
should be similar. If you benchmark a model we have no numbers for, the comparison prints no
ratios.

### Two measurement rules

1. **Benchmark the real kernel, not a proxy.** A standalone matrix-vector benchmark measures
   throughput; a decode step is limited by latency. Predictions from such a benchmark were
   20–28% too high for this kernel.
2. **Test variants on the same GPU size you report on.** With fewer SMs the ranking can
   change: a build that was fastest on a 1g MIG slice was slowest on the 2g slice.

Repeated runs of the per-phase breakdown differ by about 2.4%, so per-phase differences
below 2% are noise. End-to-end tok/s is much more stable. Use it for comparisons, and use
the phase table only to see where time is spent.

---

## 8. Measured results, and where this design does not win

**BioMistral-7B.** One 2g.48gb slice, 512-token prompt, 128 generated tokens, batch 1.
llama.cpp Q4_K_M (imatrix) ran in the same time window, interleaved with our runs and pinned
to the same CPU cores. Mean of two passes:

| | Q4_K_M | `blk1632_b4` |
|---|---|---|
| weights | 4.37 GB | **2.92 GB** |
| decode | 143.8 tok/s | **164.3 tok/s** (1.14×; 164.8 generated inside one launch) |
| TTFT (512 tok) | 77 ms | 112 ms |
| medical avg | 53.23 | 49.72 |
| wikitext PPL | 13.57 | 15.47 |

The speed comes from the tensor-core decode build (`python -m prod targets` lists its
settings; [KERNELS.md](KERNELS.md) §6 explains each). The row-loop kernel measured 146.7
tok/s on the same artifact in the same window. The quality advantage seen on MedGemma does
not hold here: on this 7B model the recipe is 3.5 points below Q4_K_M on the medical average
(bf16: 53.47). We ship the artifact as measured. The same layout with medical calibration
data and block-wise reconstruction measured 0.9 points below Q4_K_M (mean of three
calibration samples), at the same size and kernel speed. That version is not shipped.

**MedGemma-27B.** One 2g.48gb slice, 512-token prompt, 128 generated tokens, batch 1.
llama.cpp Q4_K_M measured on the same slice with the same protocol:

| | Q4_K_M | `blk1632_b4` | `blk1632_b4_oproj` |
|---|---|---|---|
| weights | 16.55 GB | 10.95 GB | 11.12 GB |
| decode | 40.10 tok/s | **46.92** | 46.74 |
| TTFT (512 tok) | 237 ms | 329 ms | 330 ms |
| medical avg | 60.14 | 62.25 | **63.59** |

Limits:

* **The speed advantage is at batch 1.** At M=32, our batched throughput is about 0.90× that
  of the `dense4` recipe, and the advantage from smaller weights shrinks because the KV cache
  (0.484 MiB per token, the same for every recipe) becomes the larger part. This design is
  for one stream or few concurrent streams, not for a high-throughput server.
* **Prefill (512-token prompt) is slower than llama.cpp.** TTFT is about 1.4× llama.cpp's.
  The prefill kernel uses batched `mma.sync`, but it is less tuned than decode. (The
  BioMistral-7B HTTP server in §11 uses a faster prefill kernel for long prompts.)
* **Perplexity is worse** even where task accuracy is better: 16.6 against 11.6 on wikitext
  for Q4_K_M. We optimised for the medical and ARC-easy accuracy.
* **Two model families are supported: Gemma3 and Llama (Mistral / Llama).** Reference forward
  passes, RoPE tables, norms and attention patterns are defined per family
  (`src/cobaltkernel/arch.py`). Adding a third family takes significant work; see
  [KERNELS.md](KERNELS.md) §5–§6.
* **The batch check is weaker on the tensor-core build.** On BioMistral-7B, M=4 agrees with
  four M=1 runs to one bf16 ulp, not bit-exactly (§5), because only M=1 uses the tensor-core
  path. Batched decode (M>1) uses the row-loop kernel and does not get the tensor-core
  speed-up.

---

## 9. Troubleshooting

> **A stale build lock looks like a hang.** If a JIT build is interrupted (Ctrl-C, a
> timeout, a closed shell), torch leaves a zero-byte `lock` file in its build directory.
> The next run then waits for that lock forever. The process is alive, the log is empty,
> and it uses no GPU memory, so `nvidia-smi` shows nothing. It looks like a slow compile.
>
> ```bash
> find "$TORCH_EXTENSIONS_DIR" -name lock -delete     # then run the command again
> ```
>
> How to tell: the process is running, but it has no `nvcc` child process and no new `.o`
> files appear.

| symptom | cause and fix |
|---|---|
| `Ninja is required to load C++ extensions` | `pip install ninja`, and put the venv's `bin/` on `PATH` — torch invokes the binary by name |
| `incompatible redefinition for option 'std'` | you passed `--std` to the extension; torch already appends `-std=c++20`. Drop yours |
| build fails on `cudaDeviceProp::clockRate` | CUDA 13 removed several `cudaDeviceProp` fields. Use `cudaDeviceGetAttribute(cudaDevAttrClockRate)` etc. |
| illegal memory access at launch, no compile error | an `extern __shared__` kernel launched with **0 bytes** of dynamic shared memory. Always request ≥ 4 B |
| model loads, output is fluent but slightly wrong | a diagnostic variable is set in your shell. Run `env \| grep COBALT` and unset it, or use the `prod` commands, which unset them |
| verify reports "pruned positions do not decode to exactly zero" | the packer put the quantization grid's zero off-grid; do not deploy this artifact |
| a run waits and `nvidia-smi` shows nothing | a stale build lock (see above). On a shared machine, another user's killed `nvcc` can leave one. Check `TORCH_EXTENSIONS_DIR` for `lock` files |
| first run waits 10–20 minutes before anything happens | the JIT build (§1.2). It is cached; later runs start in seconds. Each recipe has its own build directory |

---

## 10. End-to-end, copy-pasteable

```bash
export PYTHONPATH=/path/to/repo/src
export COBALT_CACHE=/big/volume/cobalt-cache        # optional, if $HOME is small

python -m prod doctor                                # 1. is the machine ready?
python -m prod recipes                               # 2. pick a recipe

setsid nohup python -m prod quantize \
    -r blk1632_b4_oproj \
    --model /models/medgemma-27b-text-it \
    --out   /artifacts/mg27b-raw \
    > quant.log 2>&1 < /dev/null & disown            # 3. hours

python -m prod pack \
    -r blk1632_b4_oproj \
    --raw   /artifacts/mg27b-raw \
    --out   /artifacts/mg27b-cbk1 \
    --model /models/medgemma-27b-text-it             # 4. minutes

python -m prod verify /artifacts/mg27b-cbk1          # 5. seconds -- do not skip
python -m prod verify /artifacts/mg27b-cbk1 \
    --config /models/medgemma-27b-text-it --kernel   # 6. minutes, first build

python -m prod bench  /artifacts/mg27b-cbk1 \
    --config /models/medgemma-27b-text-it            # 7. the number
```

With the big-files archive (§0), you skip quantize and pack and need no `--config`:

```bash
python -m prod verify   artifacts/biomistral-7b-blk1632_b4 --kernel
python -m prod bench    artifacts/biomistral-7b-blk1632_b4 --out bench.json
python -m prod generate artifacts/biomistral-7b-blk1632_b4 --prompt "..." -n 64
```

---

## 11. BioMistral-7B served over HTTP with prompt caching

`python -m prod serve` serves the BioMistral-7B artifact through a llama-server-compatible
`POST /completion`. It caches the KV cache of the system prompt, so each request prefills only
the user input. A client written for `llama-server` works without changes. Reference:
[PROMPT_CACHING.md](PROMPT_CACHING.md).

It uses the same artifact and archive as above (`cobalt-biomistral-bigfiles.tar`). There is
nothing new to download.

### 11.1 Set up and check (once)

From the root of the clone, with the archive unpacked (§0):

```bash
export PYTHONPATH=$PWD/src
python -m prod doctor
python -m prod.selftest
python -m prod verify artifacts/biomistral-7b-blk1632_b4
python -m prod verify artifacts/biomistral-7b-blk1632_b4 --kernel
```

| command | expected |
|---|---|
| `doctor` | `"blockers": []` |
| `prod.selftest` | ends with `all checks passed` |
| `verify` | `"ok": true` |
| `verify --kernel` | builds the decode kernel (10–20 minutes the first time), then `RESULT: PASS` |

### 11.2 Start the server and send two requests

Terminal 1:

```bash
export PYTHONPATH=$PWD/src
python -m prod serve artifacts/biomistral-7b-blk1632_b4 --port 18080 \
    --system-file src/prod/examples/system_prompt.txt
```

Any free port works. These documents use 18080 for `prod serve` and 18081 for `llama-server`.
The first start also compiles the prefill kernel (about 40 s on our GPU, during
`runtime warm-up`). Later starts take about 7 s. The server prints `[prod serve] ready` when
`/health` returns ok.

Terminal 2:

```bash
until curl -sf http://127.0.0.1:18080/health; do sleep 2; done; echo
curl -sN http://127.0.0.1:18080/completion --data-binary @src/prod/examples/request_1.json | tail -n 2
curl -sN http://127.0.0.1:18080/completion --data-binary @src/prod/examples/request_2.json | tail -n 2
```

Each request is the system prompt plus one user input, 40 tokens, streamed. The last chunk
shows how much was reused:

```
data: {"index":0,"content":"","tokens":[],"id_slot":0,"stop":true,"model":"cobalt","tokens_predicted":40,
       "tokens_evaluated":1987,...,"tokens_cached":1987,"timings":{"cache_n":1950,"prompt_n":37,"prompt_ms":29.9,...}}
data: {...,"tokens_evaluated":1996,...,"tokens_cached":1996,"timings":{"cache_n":1953,"prompt_n":43,"prompt_ms":29.2,...}}
```

`cache_n` is the number of prompt tokens reused, `prompt_n` the number prefilled. Both requests
are cached because `--system-file` pinned the system prompt at start-up.

Stop the server (Ctrl-C in terminal 1) before §11.3: the client starts its own.

### 11.3 Measure cached latency

`python -m prod.bench_http` is the client. It runs the protocol in
[PROMPT_CACHING.md](PROMPT_CACHING.md) §4. Each session starts a new server and sends 1 cold
request, 3 warm-up requests and 24 warm requests, each with a different user input. Each
request generates 40 tokens (`ignore_eos`, streaming). Latency is the client wall clock to the
40th token. With `--server-cmd`, the client starts and stops the server for every session, so
each cold request is real. A warm request reuses the cached system prompt; a cold request is
the first request to a new server.

CoBALT:

```bash
python -m prod.bench_http --url http://127.0.0.1:18080 --sessions 5 \
    --server-cmd "python -m prod serve artifacts/biomistral-7b-blk1632_b4 --port 18080" \
    --out cobalt.json
```

Your llama-server, same inputs (set the binary and the GGUF path):

```bash
python -m prod.bench_http --url http://127.0.0.1:18081 --sessions 5 \
    --server-cmd "/path/to/llama-server -m /path/to/biomistral-7b-Q4_K_M.gguf -ngl 99 -fa on -c 4096 -np 1 --cache-prompt -b 512 -ub 512 --port 18081" \
    --out llamacpp.json
```

Run the two commands one after the other, on an otherwise idle GPU. Each run takes 1–1.5
minutes after the kernels are compiled. The client prints one line per request, then a
summary:

```
[client] starting server: python -m prod serve artifacts/biomistral-7b-blk1632_b4 --port 18080
[client] session 0: http://127.0.0.1:18080 healthy after 6.7 s
[cold   s0] e2e   488.3 ms  ttft  210.2 ms  decode  140.3 tok/s  tokens 40  prefilled 1987  reused 0
[warmup s0] e2e   414.7 ms  ttft  149.5 ms  decode  147.0 tok/s  tokens 40  prefilled 43  reused 1953
[warmup s0] e2e   297.5 ms  ttft   32.8 ms  decode  147.3 tok/s  tokens 40  prefilled 35  reused 1953
...
cold  e2e  n=  5    489.6 ms median,   489.7 ms P95
warm  e2e  n=120    296.2 ms median,   297.2 ms P95
warm  TTFT           31.3 ms median,    32.3 ms P95
warm  decode        147.3 tok/s median,   147.4 tok/s P95
warm  prefilled tokens per request (server prompt_n): 31-50
results -> cobalt.json
```

The JSON file contains every request: client timings, the server's `timings`, and the
generated tokens and text. The server log for session N is `cobalt_serverN.log` (the name
follows `--out`). Send us both JSON files.

### 11.4 Our numbers

Measured with the commands above on one MIG 2g.48gb slice of an RTX PRO 6000 Blackwell
(94 SMs). The host was otherwise idle (load about 1), and the two servers ran one after the
other. 5 sessions each: 5 cold and 120 warm requests per server. llama.cpp: Q4_K_M with
imatrix, flash attention, all layers on the GPU.

| client wall clock | llama.cpp Q4_K_M `llama-server` | CoBALT `blk1632_b4` `prod serve` |
|---|---|---|
| warm e2e, median / P95 | 300.1 / 302.8 ms | **296.2 / 297.2 ms** |
| warm TTFT, median | **18.3 ms** | 31.3 ms |
| warm decode, median | 138.4 tok/s | **147.3 tok/s** |
| cold e2e, median / P95 | 561.8 / 570.5 ms | **489.6 / 489.7 ms** |
| new tokens prefilled per warm request | 31–50 | 31–50 |

The first warm-up of each session is slower (414.7 ms above) because it captures a CUDA graph
for a new input length. For this reason the client does not count warm-ups. If you start the
server with `--system-file`, the first request is already fast.

A separate measurement with token-id prompts and both servers interleaved
([PROMPT_CACHING.md](PROMPT_CACHING.md) §5) gave warm 294.4 ms (CoBALT) against 297.7 ms, and
cold 485.7 ms against 562.8 ms. Both measurements agree within 4 ms.

On another GPU the absolute numbers will differ, mostly with memory bandwidth, because the 40
decode steps are most of a warm request. The ratio between the two servers can also change, so
measure both on your card. We have not measured an RTX 4090.

### 11.5 Troubleshooting

| symptom | cause and fix |
|---|---|
| `/health` returns 503 for minutes on the first start | the prefill kernel is compiling. The client waits up to 30 minutes (`--health-timeout`). A stale build lock looks the same: see §9 |
| `[prod serve] cannot listen on ...` | the port is taken. Pick another `--port`, and use the same port in the `curl` URLs and in `--url` |
| the `until curl ... /health` loop never ends | the server failed to start (read terminal 1), or another service answers on that port |
| start-up takes 10–20 minutes again after the clone was moved or re-cloned | the build cache is keyed on the source paths, so the kernels recompile once. Expected |
| `server exited with N before becoming healthy` | read `cobalt_server0.log` (the name follows `--out`). Usual causes: port already in use, wrong artifact path, `PYTHONPATH` not exported |
| `WARNING: warm requests prefilled more than 64 tokens` | the cache is not hit: the system prompt is not identical across requests, not first, or `cache_prompt` is false |
| `WARNING: ... fewer than 40 tokens` | the server stopped at EOS; send `ignore_eos: true` (the client does) |
| HTTP 400 `prompt (...) + n_predict (...) > context (4096)` | the request does not fit `-c` (4096 tokens). The server does not truncate |
| `--sessions > 1 needs --server-cmd` | without `--server-cmd` the client cannot restart the server, so only one session (and one cold request) is possible |
| warm latency 100+ ms higher on the first request of a new length | a CUDA graph capture (about 120 ms, once per length bucket). Use `--system-file`, or ignore the warm-ups |
| generated text differs from ours after the first few tokens | expected between different quantizations. Between two CoBALT runs, see [PROMPT_CACHING.md](PROMPT_CACHING.md) §3, rule 9 |
