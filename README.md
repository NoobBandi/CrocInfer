# b70-engine

A standalone LLM inference engine for Intel Arc Pro B70 GPUs (Xe2, Battlemage G31), written in
C++20 and SYCL. It needs neither vLLM nor llama.cpp nor PyTorch when it runs: one process loads
pre-split weight packs and drives both cards with its own kernels.

The first model is **Qwen4-35B-A3B-FP8**, run with tensor parallelism across two B70s (32 GB each).

## Status

| phase | what | result |
|---|---|---|
| P1 correctness | every op checked against a CPU reference; whole-model NLL compared with vLLM | done: NLL en/zh/code 1.929 / 1.267 / 0.873 (vLLM 1.926-1.934 / 1.261-1.266 / 0.877-0.881) |
| P2 parity | FP8 dense projections, one SYCL graph per step | done: 115.7 tok/s |
| P3 decode | fused decode kernels (GDN, MoE glue, hyper-connections) | done: **130.2 tok/s** without speculation |
| P4 speculation | MTP drafts, verify step with roll-back, adaptive draft count | done: **166 / 152 / 240 tok/s** (en / zh / code) |
| P5 serving | OpenAI-compatible server, fast prefill | in progress: the server runs (speculative sampling, prefix reuse); prefill **6.2K tok/s** on a 4K prompt; images and 256K context next |

Decode speed, batch 1, greedy, 300 tokens on the three prompts of the reference benchmark:

| | en | zh | code |
|---|---:|---:|---:|
| this engine, MTP speculation | 166.2 | 151.6 | 240.1 |
| this engine, no speculation | 130.2 | 130.2 | 130.2 |
| vLLM XPU plugin, MTP 2 | 123 | 114 | 172 |

See [docs/ROADMAP.md](docs/ROADMAP.md) for the problems found in existing stacks, the design choices
and the measurements behind them.

## How it works

- **Weight packs.** `b70-pack` converts the official safetensors checkpoint once into three files:
  one per card, holding that card's half of every split tensor, and one host file for the 20 GB
  PLE n-gram table. Each tensor is stored in the layout its kernel reads, so loading needs no
  conversion. See [docs/PACK.md](docs/PACK.md).
- **Two cards, one process.** Attention heads, GDN heads, experts and the lm_head vocabulary are
  split between the cards. The two all-reduces per layer go through host USM flags, not a
  collective library.
- **One graph per step.** Each step is recorded once as a SYCL graph per card and replayed. The
  cards meet on the device (all-reduces and the sampling barrier spin on host-USM flags), so the
  host only uploads tokens and reads results.
- **Own kernels.** Small-M FP8 GEMV (`gemv_small`), BF16 GEMV (`gemv_kn`), block-FP8 MoE
  (`moe_decode`), Gated DeltaNet decode and verify (`gdn_decode`), QSA indexer with on-device
  top-k, sparse attention, hyper-connection mix and combine, PLE, sampling. Each has a CPU-reference
  test under `tests/`.
- **Speculation.** The MTP layer drafts tokens. A verify step runs [last token | drafts] as one
  batch. GDN states are snapshotted per row, and a device kernel finds the accepted prefix and rolls
  the recurrent states back. A draft is added only while the product of the MTP probabilities
  stays high enough (`Qwen4::SpecConfig`).
- **PLE table on the host.** The n-gram embedding table is a read-only, mlocked file mapping. The
  host hashes each step's tokens, gathers 16 rows per token and uploads them with the tokens.
- **Prefill.** Prompts run in micro-batches of up to 1024 rows on DPAS (GEMMs, grouped MoE, chunked
  Gated DeltaNet, attention over the whole micro-batch). Two micro-batches take turns per layer, so
  one computes while the other's all-reduce crosses PCIe on the copy engines.

## Requirements

- Two Intel Arc Pro B70 cards (other Xe2 parts are untested; kernels are compiled ahead of time
  for `bmg-g31` only).
- Linux with the Intel GPU kernel driver (`xe`) and Docker. The host must have enough RAM to keep the
  20 GB host pack locked in memory (tested with 128 GB). The container therefore needs
  `--ulimit memlock=-1:-1`, which `scripts/run.sh` passes.
- The Qwen4-35B-A3B-FP8 checkpoint (safetensors, `config.json` and the tokenizer files).

## Build

Everything builds and runs inside a pinned image: Intel oneAPI DPC++ 2026.1 plus compute-runtime
26.35, which is needed for AOT compilation on Battlemage.

```sh
docker/build-image.sh                      # -> b70-engine-dev:2026.1-26.35-<date>
B70_IMAGE=b70-engine-dev:<tag> scripts/run.sh \
  "cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx && cmake --build build -j"
```

`scripts/run.sh "<command>"` runs a command in the image with the repository mounted at `/src`.
`CARDS` selects the cards (Level Zero indices; default `1`, use `0,1` for the model).
`B70_DOCKER_ARGS` adds docker options, for example read-only mounts of the checkpoint and packs.

## Make the packs

```sh
B70_DOCKER_ARGS="-v $CKPT:/model:ro -v $PACKS:/packs" scripts/run.sh \
  "build/b70-pack --model /model --out /packs --dense-fp8"
```

This writes `qwen4-35b-a3b.rank0.b70pack`, `qwen4-35b-a3b.rank1.b70pack` and
`qwen4-35b-a3b.host.b70pack` (about 19 + 19 + 20.5 GB). `--dense-fp8` stores the BF16 dense
projections as FP8 with per-column scales; without it they stay BF16 and decode runs slower.
`b70-pack --verify FILE...` re-checks the header, the directory and every tensor's CRC.

## Run

```sh
export B70_DOCKER_ARGS="-v $CKPT:/model:ro -v $PACKS:/packs:ro"
export CARDS=0,1

# chat prompt, greedy
scripts/run.sh "build/b70-run --packs /packs --model /model --prompt 'Hello' --max-new 128"

# decode speed (steps of M tokens: M > 1 is the cost of a verify step)
scripts/run.sh "build/b70-run --packs /packs --decode-bench 200 [--decode-m 2]"

# speculative decoding on the benchmark prompts (--max-draft, --run-cum, --min-cum, --compare 1, --text 1)
scripts/run.sh "build/b70-run --packs /packs --model /model --spec-bench 300"

# MTP first-draft acceptance, teacher-forced
scripts/run.sh "build/b70-run --packs /packs --model /model --mtp-check 300"

# perplexity of text files
scripts/run.sh "build/b70-run --packs /packs --model /model --ppl a.txt,b.txt"
```

## Serve

`b70-serve` is an OpenAI-compatible HTTP server for one sequence at a time (requests queue for the
engine). It is meant to sit behind a local proxy such as llama-swap, not on a public port.

```sh
docker run -d --network host --device /dev/dri --ulimit memlock=-1:-1 ... \
  build/b70-serve --packs /packs --model /model --port 8000 --capacity 32768 \
    --served-model-name qwen4-35b-a3b
```

- `GET /health`, `GET /v1/models` (with `max_model_len`), `POST /v1/chat/completions`,
  `POST /v1/completions`; streaming as server-sent events, `stream_options.include_usage` and
  `continuous_usage_stats`.
- Chat behaves like vLLM with `--reasoning-parser qwen4 --tool-call-parser qwen4`. Reasoning comes
  back as `reasoning_content` (and `reasoning`), and tool calls as OpenAI `tool_calls`. The thinking
  level comes from `reasoning_effort` or `chat_template_kwargs` (`enable_thinking`,
  `reasoning_effort`, `preserve_thinking`); OpenAI spellings such as `none`, `minimal` and `medium`
  map onto Qwen4's `off`, `low` and `high`.
- The sampling defaults are the checkpoint's `generation_config.json`: temperature 1, top-k 20,
  top-p 0.95. `seed`, `stop`, `max_tokens` / `max_completion_tokens` and `ignore_eos` are honoured.
  Images, `logprobs`, `n > 1` and structured output are refused with a 400.
- Every request decodes speculatively with the MTP layer. Sampled requests use exact speculative
  sampling: a verify row keeps its draft with the probability the sampling distribution gives it,
  and otherwise samples that distribution without the draft. The output is distributed as plain
  sampling, though a given seed yields different tokens. `--spec 0` turns speculation off.
- Prefix reuse: the server snapshots the recurrent state at the end of each prompt. A request whose
  prompt extends the previous one, such as the next turn of a conversation, runs only the new tokens.
  The KV caches hold one sequence, so any other prompt starts over. `--reuse 0` turns this off.
- The chat rendering is checked token for token against the checkpoint's Python encoder
  (`tests/tokenizer_check.py`, tools included). The tool-call parser is checked against its
  `qwen4_detector.py` (`tests/tool_parser_check.py`).

## Tests and profiling

- `build/test_*`: kernel tests against CPU references, for example `test_gdn check`,
  `test_moe_decode`, `test_attention`, `test_qsa`, `test_ple`. Several also time the kernel (for
  example `test_gdn dtime`).
- `ref/oracle`: a layer-streaming run of the Hugging Face modules that dumps per-layer activations
  (local only, not in the repository), used by `b70-run --oracle` and `test_oracle_layers`.
- `b70-run --bench-sections M` times each section alone inside a graph. With `B70_FLUSH=1`, L2 is
  flushed before every call. `B70_SKIP=label,...` leaves sections out of a real decode (timing only).
- `scripts/profile.sh [STEPS [M]]` records a per-kernel device timeline of a real two-card decode
  with [unitrace](https://github.com/intel/pti-gpu) and summarises it per section
  (`UNITRACE_DIR`, `B70_PACKS`). It runs on the legacy Level Zero adapter: on the default v2
  adapter, unitrace blocks for about 10 s per step.

## Layout

```
include/b70/     kernel interfaces (raw device pointers, shapes, a sycl::queue; no allocation inside)
src/kernels/     SYCL kernels
src/model/       Qwen4 forward on two cards, graphs, speculation
src/runtime/     cluster (context, queues, pack upload), host-USM all-reduce
src/io/          safetensors and pack readers, pack format
src/tokenizer/   tiktoken BPE, chat template
src/server/      b70-serve: HTTP, streamed text, tool-call parser
src/vision/      image decode and preprocessing for the vision tower (CPU, matches the HF processor)
src/tools/       b70-pack, b70-run, b70-tokenize
tests/           kernel and model tests, oracle exporter
docker/          pinned build image
docs/            ROADMAP.md (design, measurements), PACK.md (pack format, split rules)
probes/, sim/, bench/   hardware probes, speculation simulator, baseline notes
third_party/stb/ stb_image.h v2.30 (public domain / MIT, license text at its end)
```

## Development rules

- Every GPU spin is bounded well below one second (the `xe` driver resets a queue after a 5 s job).
- Weights, activation dumps, local paths and keys are never committed.
- Every source file carries an SPDX header.

## License

Apache-2.0: every source file carries `SPDX-License-Identifier: Apache-2.0`. The vendored
`third_party/stb/stb_image.h` keeps its own public domain / MIT license.
