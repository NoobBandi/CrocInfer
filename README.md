# CrocInfer

CrocInfer is a standalone LLM inference engine for Intel Arc Pro B70 GPUs (Xe2, Battlemage G31),
written in C++20 and SYCL. At run time it needs neither vLLM nor llama.cpp nor PyTorch. One process
loads pre-split weight packs, drives two cards with its own kernels, and serves an OpenAI-compatible
API.

It runs two models. Each has its own forward pass and kernels, tuned for the B70:

| model | weights | cards | context | decode, batch 1 (en / zh / code) |
|---|---|---|---|---|
| **NemoChonk-Nano-95B-A7B** (Mistral 5 Nano) | MXFP4 experts, MXFP8 / BF16 dense | 2 × B70 | 500K | **156 / 139 / 181 tok/s** with MTP speculation, 109 without |
| **Qwen4-35B-A3B-FP8** | block FP8, dense projections FP8 | 2 × B70 | 256K | **172 / 157 / 246 tok/s** with MTP speculation, 137 without |

The numbers are greedy decoding on short chat prompts. For comparison, the vLLM XPU path runs
Qwen4-35B-A3B at 123 / 114 / 172 tok/s with MTP 2 on the same machine. For NemoChonk Nano, vLLM on
XPU would need four B70s (estimated, not measured here).

> The code still uses its working name in places: the binaries are `crocinfer-serve`, `crocinfer-pack`, `crocinfer-run`,
> the C++ namespace is `crocinfer::`, and the build image is `crocinfer-dev`.

## What it does

- **Two cards, one process.** Tensor parallelism across both B70s: attention and recurrent heads,
  expert hidden dimensions and the vocabulary are split between the cards. The all-reduces between
  them go through host-USM flags, not a collective library. Qwen4 fits its full 256K context, Nano 500K.
- **Own kernels for every hot op.** Small-M GEMVs for FP8, MXFP8 (DPAS), BF16 and MXFP4 experts;
  grouped MoE for prefill; Gated DeltaNet / GDP recurrences; sparse attention with on-device top-k
  indexers; MTP heads; sampling. Each kernel has a test against a CPU reference.
- **One SYCL graph per step.** Each decode or verify step is recorded once per card and replayed.
  The host only uploads tokens and reads results.
- **Speculative decoding with the models' own MTP layers.** A verify step runs the last token and its
  drafts as one batch. Recurrent states are snapshotted per row and rolled back to the accepted
  prefix. Sampled requests use exact speculative sampling, so the output follows the same
  distribution as plain sampling. Under greedy decoding, speculation does not change the output: for
  Nano it is checked to be bit-identical to plain decoding.
- **Fast prefill.** Prompts run in chunks on DPAS: GEMMs, expert-grouped MoE, chunked recurrences,
  sparse attention. Measured: Qwen4 6.2K tok/s on a 4K prompt; Nano 4.4K tok/s on an 8K prompt, 4.2K on 13K, 3.4K on 246K.
- **An OpenAI-compatible server** (`crocinfer-serve`). It has reasoning and tool-call parsing that matches
  vLLM's parsers, prefix reuse across conversation turns, streaming, and image input for Qwen4.

## Scope and limits

- The models need exactly two B70 cards: not one, not more than two.
- Batch 1: the server runs one sequence at a time, and further requests queue.
- NemoChonk Nano has no image input (its vision tower is not packed); images work for Qwen4 only.
- Kernels are compiled ahead of time for `bmg-g31` only.
- The supported models are exactly the two listed above, each with its own hand-written forward pass.
- Packs are made from the official checkpoints listed under Requirements.

How the engine is built, and what these limits come from: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Requirements

- Two Intel Arc Pro B70 cards (32 GB each). Kernels are compiled ahead of time for `bmg-g31` only;
  other Xe2 parts are untested.
- Linux with the Intel `xe` kernel driver, and Docker.
- Host RAM to keep the host pack locked in memory: 20 GB for Qwen4 (its n-gram embedding table),
  1.6 GB for Nano. The tested machine has 128 GB.
- The model checkpoint, as published:
  - `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`consolidated-*.safetensors`, `params.json`, `tekken.json`)
  - `Qwen/Qwen4-35B-A3B-FP8` (safetensors, `config.json`, tokenizer files)

## Quick start

```sh
docker/build-image.sh                                           # once: the pinned build image
scripts/run.sh "cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx && cmake --build build -j"
scripts/pack.sh  --model "$CKPT" --out "$PACKS"                 # once per model (Qwen4: add --dense-fp8)
scripts/serve.sh --model "$CKPT" --packs "$PACKS" --port 8000   # OpenAI API on 127.0.0.1:8000
```

`$CKPT` is the downloaded checkpoint directory and `$PACKS` an empty directory with about 60 GB free.

## Build

Everything builds and runs inside one pinned image: Intel oneAPI DPC++ 2026.1 with compute-runtime
26.35 and IGC 2.41.5. Battlemage AOT needs that runtime and compiler; the oneAPI base image ships
older ones. `docker/build-image.sh` tags it `crocinfer-dev:2026.1-26.35` (and a dated tag), which
the scripts use by default; `CROCINFER_IMAGE` selects another tag.

`scripts/run.sh "<command>"` runs a command in the image with the repository mounted at `/src`.
- `CARDS` selects the cards as Level Zero indices: default `1`, use `0,1` for the models.
- `CROCINFER_DOCKER_ARGS` adds docker options, such as read-only mounts of the checkpoint and the packs.

The binaries find their shared library next to themselves, so the build directory can be used from
anywhere; `scripts/run.sh "cmake --install build --prefix /src/dist"` makes a relocatable copy
(`bin/`, `lib/`) that `scripts/serve.sh --bin` accepts.

## Convert a checkpoint into packs

`crocinfer-pack` converts a checkpoint once into three files: one per card, holding that card's half of
every split tensor in the layout its kernel reads, and one host file. Loading then needs no
conversion. It finds the model type from the directory. It needs no GPU.

```sh
scripts/pack.sh --model "$CKPT" --out "$PACKS"                 # NemoChonk Nano
scripts/pack.sh --model "$CKPT" --out "$PACKS" --dense-fp8     # Qwen4
```

| model | files | size (rank 0 / rank 1 / host) |
|---|---|---|
| Nano | `nano-95b-a7b.{rank0,rank1,host}.b70pack` | 28.6 / 28.6 / 1.6 GB |
| Qwen4 | `qwen4-35b-a3b.{rank0,rank1,host}.b70pack` | 19 / 19 / 20.5 GB |

- For Qwen4, `--dense-fp8` stores the BF16 dense projections as FP8 with per-column scales.
  Without it they stay BF16 and decode is slower.
- `crocinfer-pack --verify FILE...` re-checks the header, the directory and every tensor's CRC.
- [docs/PACK.md](docs/PACK.md) describes the format and the split rules.

## Serve

```sh
scripts/serve.sh --model "$CKPT" --packs "$PACKS" --port 8000 --capacity 131072      # foreground
scripts/serve.sh --model "$CKPT" --packs "$PACKS" --detach --name crocinfer          # returns once /health answers
scripts/serve.sh --model "$CKPT" --packs "$PACKS" -- --spec 0 --served-model-name m  # crocinfer-serve options after --
```

`--capacity` is the context length in tokens (prompt plus output): a multiple of 64. Qwen4 takes up
to 262144. Nano takes up to 1049600 (its 1M positions plus room for drafts), but its caches need about
7 KB per token on each card, so two B70s hold about 512K: `--capacity 513024` (500K plus room for
drafts) leaves about 460 MiB free on each card (the load line prints it). The server refuses a capacity
the cards cannot hold.

Nano at 500K (`--capacity 513024`). Decode and the needles were measured through the server; prefill
with `crocinfer-run --prefill-bench` (MTP rows included, as the server runs them):

| prompt | prefill | decode after it |
|---|---|---|
| 8K tokens | 4115 tok/s | 150 tok/s (on a 7.3K prompt) |
| 246K tokens | 3424 tok/s (72 s) | 132 tok/s sustained over 8192 sampled tokens |
| 471K tokens | 2983 tok/s (158 s) | 161 tok/s (short answer); 3 of 3 needles at depths 0.1 / 0.5 / 0.9 found |

`crocinfer-serve` serves one sequence at a time; further requests queue. It binds `127.0.0.1` and has no
authentication, so put it behind a local proxy (llama-swap, nginx) rather than on a public port.

- **Endpoints:** `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`.
  Streaming uses server-sent events, with `stream_options.include_usage`.
- **Model type and name:** detected from `--model`. The default served names are `nemochonk-nano`
  and `qwen4-35b-a3b`; `--served-model-name` overrides them.
- **Reasoning and tools:** reasoning comes back as `reasoning_content` (and `reasoning`), and tool
  calls as OpenAI `tool_calls`. For Nano, the `[THINK]` / `[TOOL_CALLS]` parser was checked against
  vLLM's Mistral parsers: 1048 of 1048 token sequences match in every streamed delta. For Qwen4, it
  was checked against the checkpoint's `qwen4_detector.py`. `reasoning_effort` selects the thinking
  level: low / high / max for Nano.
- **Sampling defaults** come from the model card:
  - Nano: temperature 1, top-p 1, min-p 0.005.
  - Qwen4: temperature 1, top-k 20, top-p 0.95.
  - `seed`, `stop`, `max_tokens`, `top_k`, `min_p` and `ignore_eos` are honoured.
  - `logprobs`, `n > 1` and structured output are refused with a 400.
- **Speculation:** every request decodes speculatively with the MTP layer.
  - `--spec 0` turns it off.
  - `--drafts N` sets the Nano drafts per cycle (0..3, default 2).
  - `--max-draft` sets the Qwen4 limit.
- **Prefix reuse:** the server snapshots the recurrent state at the end of each prompt. A prompt that
  extends the previous one, such as the next turn of a conversation, runs only its new tokens. For
  Nano the turns must keep the same `reasoning_effort`. `--reuse 0` turns this off.
- **Images:** Qwen4 only. Images arrive as `data:` URLs and go through its vision tower on the GPU.

## Run and benchmark without the server

`crocinfer-run` takes the model type from `--model`, like the server.

```sh
export CARDS=0,1 CROCINFER_DOCKER_ARGS="-v $CKPT:/model:ro -v $PACKS:/packs:ro"

# a chat prompt (Nano: --reasoning-effort low|high|max, --greedy, --spec D drafts)
scripts/run.sh "build/crocinfer-run --packs /packs --model /model --prompt 'Hello' --max-new 128"
scripts/run.sh "build/crocinfer-run --packs /packs --decode-bench 200"                 # plain decode speed
scripts/run.sh "build/crocinfer-run --packs /packs --model /model --prefill-bench 1024,8192,32768"
scripts/run.sh "build/crocinfer-run --packs /packs --model /model --ppl a.txt,b.txt"   # Qwen4: perplexity

# the README's speed table: three chat prompts x draft counts, plus prefill
scripts/bench.sh --model "$CKPT" --packs "$PACKS"
```

The benchmark prompts and their exact settings are in [bench/prompts](bench/prompts/README.md).
Run benchmarks on an idle host: speculation cycles are driven from the CPU, and a busy host costs
a few percent.

### Compared with vLLM, by prompt length

![Qwen4-35B-A3B-FP8 decode and prefill speed against prompt length, vLLM and CrocInfer](bench/curves/qwen4-curves.png)

Decode and prefill speed of Qwen4-35B-A3B-FP8 on the same two B70s under CrocInfer and vLLM
(`qwen4-vllm-xpu`, TP=2, MTP 2), 1K to 226K-token prompts: CrocInfer decodes 1.25-1.38x faster and
prefills 4.05-5.38x faster. The interactive chart, the numbers as a table and the method are in
[bench/curves](bench/curves/README.md).

`crocinfer-nano-check` compares Nano with reference activations made by `ref/nano` (layer by layer, MTP,
teacher-forced decoding).

## Accuracy

Both forward passes are checked layer by layer against reference activations of the Hugging Face /
mistral_common models: `ref/oracle`, `ref/nano`, `crocinfer-run --oracle` and `crocinfer-nano-check --full`.

- **Qwen4:** the whole-model NLL on the three benchmark prompts is 1.929 / 1.267 / 0.873; vLLM gives
  1.926-1.934 / 1.261-1.266 / 0.877-0.881.
- **Nano:** teacher-forced greedy decoding agrees with the reference on 64-65 of 65 tokens per
  prompt; every miss is at a near-tie in the reference. Two precision choices are the engine's own;
  `NanoOptions` can turn both off:
  - The GDP `in_proj` (BF16 in the checkpoint) is quantised to MXFP8 at load time. The logit error
    stays within the reference's own FP8 mode.
  - The MTP drafts read an MXFP8 copy of `lm_head`. Verify steps keep the BF16 head, so the output
    is unchanged.

## Tests and profiling

```sh
scripts/test.sh                  # everything: cpu, gpu (card 1), gpu2 (both cards)
scripts/test.sh gpu -- -LE slow  # the quick kernel pass
scripts/test.sh cpu --host       # no GPU or Docker needed (CPU-only build with the host compiler)
scripts/check_repo.sh            # SPDX headers, no weights / dumps / local paths (also run by CI)
```

- The tests are registered with CTest under the labels `cpu`, `gpu`, `gpu2`, `slow` and `needs-ref`
  (tests that need local reference data, named by `CROCINFER_*` variables listed in `cmake/tests.cmake`;
  they are skipped without it). `ctest -L` takes a regular expression: use `-L '^gpu$'`.
- Each kernel test compares with a CPU reference, and most also time the kernel.
- `-DCROCINFER_CPU_ONLY=ON` builds only what needs no SYCL compiler (tokenizers, parsers, pack I/O, image
  preprocessing) with any C++20 compiler; GitHub Actions runs that build and its tests.
- The Python checkers in `tests/` compare the chat rendering and the parsers with the models' own
  Python code; they need the checkpoint and a transformers / vLLM environment (see each docstring).
- `scripts/profile.sh` records a per-kernel device timeline of a real two-card decode with
  [unitrace](https://github.com/intel/pti-gpu). It must run on the legacy Level Zero adapter
  (`SYCL_UR_USE_LEVEL_ZERO_V2=0`).
- `crocinfer-run --bench-sections M` times each Qwen4 section alone inside a graph.

## Layout

```
include/crocinfer/     kernel interfaces (raw device pointers, shapes, a sycl::queue; no allocation inside)
src/kernels/     SYCL / ESIMD kernels
src/model/       qwen4.cpp, nano.cpp: forward passes on two cards, graphs, speculation
src/runtime/     cluster (context, queues, pack upload), host-USM all-reduce, copy-engine exchange
src/io/          safetensors and pack readers, pack format
src/tokenizer/   tiktoken BPE and tekken tokenizers, Qwen4 and Mistral chat rendering
src/server/      crocinfer-serve: HTTP, streamed text, reasoning and tool-call parsers
src/vision/      image decode and preprocessing for the Qwen4 vision tower
src/tools/       crocinfer-pack, crocinfer-run (both models), crocinfer-nano-check, crocinfer-tokenize
scripts/         run.sh, pack.sh, serve.sh, bench.sh, test.sh, check_repo.sh, profile.sh
bench/prompts/   the benchmark prompts and their reference results
bench/curves/    vLLM vs CrocInfer speed curves (Qwen4), the measurement script and the chart
cmake/           test registration, CPU-only build
tests/           kernel and model tests, parser and tokenizer checkers
ref/             reference exporters (Hugging Face / mistral_common, CPU)
docker/          pinned build image
docs/            ARCHITECTURE.md, PACK.md, NANO_ARCH.md; history/ holds the development logs
probes/, sim/, bench/   hardware probes, speculation simulator, baseline notes
third_party/stb/ stb_image.h v2.30 (public domain / MIT)
```

## Development rules

- Every GPU spin is bounded well below one second: the `xe` driver resets a queue after a 5 s job.
- SYCL kernel functors get file-unique names. Same-named functors in anonymous namespaces of two
  files collide at launch.
- Weights, activation dumps, local paths and keys are never committed.
- Every source file carries an SPDX header.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for the build, the tests and the development rules, and
[SECURITY.md](SECURITY.md) for reporting a vulnerability and the server's threat model.

## License

Apache-2.0 ([LICENSE](LICENSE)). Every source file carries an SPDX header. A few files also hold code
translated from MIT-licensed tiktoken or tables from the Unicode Character Database
(`Apache-2.0 AND MIT`, `Apache-2.0 AND Unicode-3.0`); the vendored `third_party/stb/stb_image.h`
keeps its public domain / MIT license. [NOTICE](NOTICE) lists the third-party components. Model
weights are not part of this repository and keep their own licenses.
