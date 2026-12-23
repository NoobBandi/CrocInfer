# CrocInfer

**A from-scratch LLM inference engine for two Intel Arc Pro B70 GPUs.** C++20 and SYCL with its own
kernels, and an OpenAI-compatible server. No vLLM, llama.cpp or PyTorch at run time.

[![ci](https://github.com/NoobBandi/CrocInfer/actions/workflows/ci.yml/badge.svg)](https://github.com/NoobBandi/CrocInfer/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![hardware](https://img.shields.io/badge/hardware-2%C3%97%20Arc%20Pro%20B70-0071c5)

[Quick start](#quick-start) · [Performance](#performance) · [Models](#models) · [Usage](docs/USAGE.md) · [Architecture](docs/ARCHITECTURE.md)

- **Fast without cutting precision.** Qwen4-35B-A3B runs on its published FP8 weights: 137 tok/s
  plain, **172 / 157 / 246 tok/s** with MTP. That is 1.3x vLLM's decode and 4-5x its prefill on the same cards.
- **500K context on two cards.** NemoChonk-Nano-95B-A7B fits entirely in 64 GB of VRAM. Prefill holds
  **3.4K tok/s at 246K tokens**, and 3 of 3 needles are found at 471K.
- **One command.** `./crocinfer serve nano` builds the engine, downloads the model, packs it and serves it.
- **One card works too.** `./crocinfer serve qwen4-1card` runs Qwen4 on a single B70 at 113 tok/s
  (170 on code with MTP), up to 256K context, with 4-bit experts.
- **Checked, not guessed.** Both models are compared layer by layer against the reference
  implementations. For Nano, greedy output with speculation is bit-identical to plain decoding.
- **Drop-in API.** OpenAI chat completions, Anthropic Messages and OpenAI Responses, so Claude Code
  and Codex connect directly. Streaming, reasoning and tool calls (parsers checked against vLLM's),
  prefix reuse across turns, and image input for both models.

## Quick start

Needs Linux with the `xe` driver, Docker and two Arc Pro B70 cards (one for `qwen4-1card`), and free
disk for the model: about 65 GB for Nano, 100 GB for Qwen4 (checkpoint and packs).

```sh
git clone https://github.com/NoobBandi/CrocInfer && cd CrocInfer
./crocinfer serve nano            # or: qwen4, or qwen4-1card on one B70
```

The first run pulls the prebuilt engine (`ghcr.io/noobbandi/crocinfer`, about 160 MB) and downloads
the model; Qwen4's checkpoint is then converted into packs once. Each step is cached, so later
starts only load the model (Nano: about 15 s, or 55 s when the files are not in the page cache).
`./crocinfer build` builds the engine from source instead.

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "nemochonk-nano", "messages": [{"role": "user", "content": "Hello!"}]}'
```

- `./crocinfer doctor` checks the machine.
- `./crocinfer run nano --prompt "..."` answers a prompt in the terminal.
- `./crocinfer bench nano` runs the speed table.

Options, manual steps and the server reference are in [docs/USAGE.md](docs/USAGE.md).

## Performance

Single stream on two Arc Pro B70 cards (one where marked), in tok/s. "Ours" rows were measured on one machine with greedy
decoding; "published" rows are the authors' own numbers.
Decode is given for English / Chinese / code chat prompts.

**Qwen4-35B-A3B**

| engine | weights | decode, plain | decode, speculative | prefill at 4K | source |
|---|---|---|---|---|---|
| **CrocInfer** | FP8 | **137** | **172 / 157 / 246** (MTP) | 5,696 | ours |
| **CrocInfer, one card** | MXFP4 experts, FP8 dense | **113** | **123 / 118 / 170** (MTP 2) | 4,916 | ours |
| vLLM (XPU) | FP8 | 89 | 123 / 114 / 172 (MTP 2) | 1,089 | ours |
| [xe-serve](https://github.com/SergiioB/xe-serve) | EXL3 4.17 bpw | 149 | 241 (MTP 2) | 13,909 | published, T=1.0 |

**NemoChonk-Nano-95B-A7B**

| engine | weights | decode, plain | decode, speculative | prefill | source |
|---|---|---|---|---|---|
| **CrocInfer** | MXFP4 experts, MXFP8 / BF16 dense | **109** | **156 / 139 / 181** (MTP) | 4,103 at 8K, **3,424 at 246K** | ours |
| vLLM XPU | | needs four B70 | | | |
| [xe-serve](https://github.com/SergiioB/xe-serve) | MXFP4 | | 163-172 (MTP 3, code) | 6,791 at 4K, 1,912 at 256K | published, T=1.0 |
| [B-Line](https://github.com/nxtlvlyt/b-line) | MXFP4 + Q8_0 | | 158-160 (tree drafts) | 4,508 at 4K, 3,330 at 256K | published, T=1.0 |

- The 4-bit engines read about half as many weight bytes per token. CrocInfer keeps Qwen4's published FP8 weights.
- With `--parallel` CrocInfer decodes up to 8 Nano requests at once (4 at once: 283 tok/s in all).
- Prompts and settings: [bench/prompts](bench/prompts/README.md). The vLLM measurements are in
  [bench/curves](bench/curves/README.md) and [bench/baselines](bench/baselines/RESULTS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/curves/qwen4-curves-dark.png">
  <img alt="Qwen4-35B-A3B-FP8 decode and prefill speed against prompt length: CrocInfer 1.25-1.38x vLLM's decode and 4.05-5.38x its prefill" src="bench/curves/qwen4-curves.png">
</picture>

Against vLLM, by prompt length (1K to 226K tokens, same model and cards): CrocInfer decodes 1.25-1.38x
faster and prefills 4.05-5.38x faster.

## Models

| model | `./crocinfer serve` | download | context | input |
|---|---|---|---|---|
| [NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano) | `nano` | 63 GB | 500K | text, images |
| [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `qwen4` | 40 GB | 256K | text, images |
| the same, on one card (MXFP4 experts) | `qwen4-1card` | 40 GB | 256K | text, images |

Each model has its own hand-written forward pass. Supporting a new architecture means porting it;
there is no generic loader.

## How it works

- **Two cards, one process.** Tensor parallelism splits heads, expert dimensions and the vocabulary
  across both cards. The all-reduces go through host memory with their own flag protocol, not a collective library.
- **Own kernels for every hot op.** These cover FP8 / MXFP8 / MXFP4 GEMVs, grouped MoE, Gated DeltaNet
  and GDP recurrences, sparse attention with on-device top-k, and sampling. Each one is tested against a CPU reference.
- **One SYCL graph per decode step**, recorded once and replayed. The host only uploads tokens.
- **Speculative decoding with the models' own MTP layers.** Recurrent state rolls back to the
  accepted prefix. Sampled requests use exact speculative sampling.
- **Pre-split weight packs.** Each card's half is stored in the layout its kernels read, so loading
  needs no conversion.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PACK.md](docs/PACK.md).

## Limits

- It needs two Arc Pro B70 cards; Qwen4 also runs on one, with its experts requantized to MXFP4
  (next tokens agree with the BF16 reference a little less often than FP8's). Kernels are compiled
  ahead of time for `bmg-g31`; a build for Arc Pro B60 / B580 (`bmg-g21`) is possible but untested
  ([docs/USAGE.md](docs/USAGE.md#build)).
- Nano serves up to 8 requests at once (`--parallel`), which split the context room (500K in all,
  no paging); Qwen4 one at a time. Further requests queue.
- Only the two models above are supported.
- The server binds `127.0.0.1` and speaks plain HTTP. Set `CROCINFER_API_KEY` and put it behind a
  TLS proxy before exposing it.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for the build, the tests and the rules, and [SECURITY.md](SECURITY.md)
for reporting a vulnerability. CrocInfer is licensed under Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Model weights
are not part of this repository and keep their own licenses.
