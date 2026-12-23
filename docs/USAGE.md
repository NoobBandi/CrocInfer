<!-- SPDX-License-Identifier: Apache-2.0 -->
# Using CrocInfer

The [README](../README.md) shows the one-command path. This page covers what it does and the
manual steps behind it.

## The `crocinfer` command

`./crocinfer` (repository root) needs only bash, Docker and curl on the host. Everything else
runs in a container: the release image of this version (`ghcr.io/noobbandi/crocinfer:VERSION`,
docker/Dockerfile.release), or, once there is a local build in `build/`, the pinned build image.

| command | what it does |
|---|---|
| `./crocinfer serve MODEL` | gets what is missing (engine, model, packs), then starts the server |
| `./crocinfer run MODEL --prompt TEXT` | answers one prompt in the terminal (`crocinfer-run` options pass through) |
| `./crocinfer bench MODEL` | the speed table of [bench/prompts](../bench/prompts/README.md) |
| `./crocinfer pull MODEL` | download and pack only |
| `./crocinfer list` | supported models and what is cached |
| `./crocinfer doctor` | checks the cards, the `xe` driver, `/dev/dri` access, Docker, RAM and disk |
| `./crocinfer build` | builds the engine from source; the other commands then use that build |

`MODEL` is `nano`, `qwen4`, their Hugging Face ids, or a local checkpoint directory.

- **First run.** `serve` pulls the release image (about 160 MB compressed). Nano then downloads its
  packed model, when `CROCINFER_NANO_BUNDLE` names one (62 GB: the packs, the tokenizer and the
  vision weights, made by scripts/make_bundle.py), and starts with no conversion. Otherwise, and for
  Qwen4, whose packs are larger than its checkpoint, it downloads the checkpoint (63 GB or 40 GB) and
  converts it into packs (a few minutes, about 55 GB). `CROCINFER_NO_BUNDLE=1` forces that route.
- **From source.** `./crocinfer build` (or `CROCINFER_FROM_SOURCE=1`) builds the pinned build image
  and the engine instead, about 25 minutes the first time; with a build in `build/`, every command
  uses it. A version whose release image cannot be pulled falls back to this.
- **Cache.** Each step is cached under `~/.cache/crocinfer` (`CROCINFER_HOME` moves it), so later
  starts take only the load time. Nano takes about 15 s when its files are in the page cache and
  55 s straight from disk (PCIe 4.0 NVMe); Qwen4 longer, with its 20 GB host pack.
  The download resumes if it is interrupted, and every large file is checked against the SHA-256
  that the Hub publishes.
- **Gated models.** `HF_TOKEN` is passed to the download.
- **Context.** `serve` defaults to the largest context the two cards hold: 513024 tokens for Nano
  (500K plus room for drafts) and 262144 for Qwen4 (on one card too). `--context 128k` asks for less.
- **Options.** `--port`, `--host`, `--packs DIR` (existing packs) and `--detach`. Arguments after
  `--` go to `crocinfer-serve` unchanged.
- **Cards.** The two B70s are found with `sycl-ls` in the image. `CARDS=0,1` sets them explicitly.
- **One card.** `./crocinfer serve qwen4-1card` packs Qwen4 for a single B70 (`--world 1
  --experts-mxfp4`, below) and serves it there; `CARDS=0` picks the card. The two-card host pack is
  shared when it exists. Nano needs both cards.

The scripts below are what `./crocinfer` runs. Use them for custom paths and options.

## Build

Everything builds and runs inside one pinned image: Intel oneAPI DPC++ 2026.1 with compute-runtime
26.35 and IGC 2.41.5. Battlemage AOT needs that runtime and compiler; the oneAPI base image ships
older ones. `docker/build-image.sh` tags it `crocinfer-dev:2026.1-26.35` (and a dated tag), which
the scripts use by default; `CROCINFER_IMAGE` selects another tag.

`scripts/run.sh "<command>"` runs a command in the image with the repository mounted at `/src`.
- `CARDS` selects the cards as Level Zero indices: default `1`, use `0,1` for the models.
- `CROCINFER_DOCKER_ARGS` adds docker options, such as read-only mounts of the checkpoint and the packs.

**Other Battlemage cards (untested).** The kernels are compiled for the B70 (`bmg-g31`) only. A build
configured with `-DCROCINFER_AOT_DEVICES=bmg-g31,bmg-g21` also carries binaries for Battlemage G21
(Arc Pro B60, Arc B580). Nobody has run it on such a card yet: the tuning is the B70's, and a 24 GB
B60 holds the two-card Qwen4 packs (11.3 GB each with `--experts-mxfp4`) but not Nano's, nor the 21 GB
one-card pack with much context. `./crocinfer` looks for B70s, so set `CARDS` (Level Zero indices)
yourself. Reports are welcome.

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
scripts/pack.sh --model "$CKPT" --out "$PACKS" --dense-fp8 --world 1 --experts-mxfp4   # Qwen4, one card
```

| model | files | size (rank 0 / rank 1 / host) |
|---|---|---|
| Nano | `nano-95b-a7b.{rank0,rank1,host}.b70pack` | 28.6 / 28.6 / 1.6 GB |
| Qwen4 | `qwen4-35b-a3b.{rank0,rank1,host}.b70pack` | 19 / 19 / 20.5 GB |
| Qwen4, one card | `qwen4-35b-a3b.{rank0,host}.b70pack` | 21.0 / - / 20.5 GB |

- For Qwen4, `--dense-fp8` stores the BF16 dense projections as FP8 with per-column scales.
  Without it they stay BF16 and decode is slower.
- For Qwen4, `--experts-mxfp4` also requantizes the routed experts from FP8 to MXFP4: 11.3 GB per
  card instead of 19 GB, plain decode 153 instead of 137 tok/s. The perplexity is unchanged, but the
  next token agrees with the BF16 reference a little less often ([PACK.md](PACK.md#mxfp4-experts-option---experts-mxfp4)).
- `--world 1` packs for one card: every head, expert column and vocabulary row in `rank0`. Qwen4
  only, and only with `--experts-mxfp4` (FP8 experts alone are 34 GB). The engine takes the card count
  from the packs.
- `crocinfer-pack --verify FILE...` re-checks the header, the directory and every tensor's CRC.
- [docs/PACK.md](PACK.md) describes the format and the split rules.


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

`crocinfer-serve` runs one request at a time unless `--parallel N` (Nano, 1..8) gives it N slots:
then up to N requests decode together in one batched step, each with its own context of `--capacity`
tokens, and further ones queue. `./crocinfer serve nano --parallel 4` divides the 500K the cards
hold (128K per request). A request alone keeps its speculative drafts; with others it decodes
without them, at a lower speed per request but a higher one in all (Nano, 512 tokens each, 4 slots):

| requests at once | tok/s in all | tok/s per request |
|---|---|---|
| 1 | 110 | 110 (speculative) |
| 2 | 184 | 92 |
| 3 | 238 | 80 |
| 4 | 283 | 71 |

A new prompt runs in slices of `--prefill-slice` tokens (1024) between the decode steps of the
others. It binds `127.0.0.1` by default.
`--api-key KEY` or the `CROCINFER_API_KEY` environment variable (which `./crocinfer serve` and
`scripts/serve.sh` pass into the container) makes every `/v1` request carry the key, as
`Authorization: Bearer KEY` or Anthropic's `x-api-key: KEY`; `/health` and `/metrics` stay open. The
server speaks plain HTTP, so anything beyond the local network still belongs behind a TLS proxy.

- **Endpoints:** `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`,
  `POST /v1/messages` and `POST /v1/messages/count_tokens` (Anthropic), `POST /v1/responses` (OpenAI
  Responses). Streaming uses server-sent events, with `stream_options.include_usage`.
- **Anthropic and Responses APIs:** these requests are translated into chat completions and run through
  the same rendering, reasoning and tool-call parsing; the replies and streams come back in each API's
  own shape (thinking, text and tool_use blocks; reasoning, message and function_call items). Checked
  with the official `anthropic` and `openai` Python SDKs (streams, tool round trips, images, token
  counts) and with Claude Code. Thinking: Anthropic `thinking.type` and `output_config.effort`,
  Responses `reasoning.effort`; Nano maps every level onto low / high / max and cannot turn thinking
  off (`disabled` gives `low`). Not supported: server-side tools (web search and the like are left
  out of the tool list), `previous_response_id` (send the whole conversation), structured output on
  these two APIs, and PDF documents.
- **Coding agents:** point them at the server.
  - Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=x ANTHROPIC_MODEL=nemochonk-nano
    ANTHROPIC_SMALL_FAST_MODEL=nemochonk-nano claude`.
  - Codex: a `[model_providers.crocinfer]` with `base_url = "http://127.0.0.1:8000/v1"` and
    `wire_api = "responses"`, and `model = "nemochonk-nano"`.
  - Anything that speaks OpenAI chat completions (OpenCode, Cline, Continue, Open WebUI) takes
    `http://127.0.0.1:8000/v1` as its base URL.
- **Metrics:** `GET /metrics` in the Prometheus text format: requests by endpoint and finish reason,
  errors by status, the running and queued requests, prompt / reused / generated tokens, and the time
  spent in prefill, decode and image encoding (`crocinfer_*`). `crocinfer-serve --version` prints the
  version, which `crocinfer_info` and the startup line carry too.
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
- **Images:** images arrive as `data:` URLs (PNG, JPEG, GIF, BMP) in `image_url` parts.
  - Qwen4 runs its vision tower on each of its cards. `--image-max-pixels` caps the image size.
  - Nano runs its vision encoder on card 0 with the weights streamed from host memory (3.3 GB of
    RAM), so the full context stays available. Images larger than 1540 px on a side are scaled down,
    as mistral_common does. `--image-tokens` caps the image tokens per request (default 16384).
  - `--images 0` turns image input off for either model.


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

The benchmark prompts and their exact settings are in [bench/prompts](../bench/prompts/README.md).
Run benchmarks on an idle host: speculation cycles are driven from the CPU, and a busy host costs
a few percent.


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
src/vision/      image decode and preprocessing for the vision towers
src/tools/       crocinfer-pack, crocinfer-run (both models), crocinfer-nano-check, crocinfer-tokenize
crocinfer        the one-command front end (serve, run, bench, pull, doctor)
scripts/         run.sh, pack.sh, serve.sh, bench.sh, test.sh, check_repo.sh, profile.sh, hf_download.py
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
