<!-- SPDX-License-Identifier: Apache-2.0 -->
# Speed curves: vLLM vs CrocInfer (Qwen4-35B-A3B-FP8)

Prefill and decode speed of the same model on the same two B70s under both engines, as a function of
prompt length.

Open `qwen4-curves.html` in a browser: it is one self-contained file (no network), with light and
dark themes, a hover / arrow-key readout and a table toggle. The same numbers are in
`qwen4-curves.csv` and `qwen4-curves.txt`. `plot_curves.py` draws the README images from the CSV
(`qwen4-curves.png`, `qwen4-curves-dark.png`): `uv run --with matplotlib python bench/curves/plot_curves.py`.

| prompt tokens (vLLM / CrocInfer) | vLLM decode tok/s | CrocInfer decode tok/s | vLLM prefill tok/s | CrocInfer prefill tok/s | vLLM TTFT s | CrocInfer TTFT s |
|---|---|---|---|---|---|---|
| 1,039 / 1,041 | 125.5 | 173.2 | 1273 | 5151 | 0.82 | 0.20 |
| 2,258 / 2,255 | 126.6 | 174.8 | 1164 | 5578 | 1.94 | 0.40 |
| 4,317 / 4,315 | 136.6 | 170.0 | 1089 | 5696 | 3.96 | 0.76 |
| 8,068 / 8,068 | 132.2 | 179.2 | 1069 | 5747 | 7.55 | 1.40 |
| 15,888 / 15,886 | 130.1 | 169.3 | 1040 | 5413 | 15.28 | 2.94 |
| 32,030 / 32,032 | 131.7 | 175.1 | 1004 | 5092 | 31.91 | 6.29 |
| 64,148 / 64,147 | 124.5 | 164.5 | 958 | 4659 | 66.97 | 13.77 |
| 127,885 / 127,885 | 122.0 | 157.0 | 898 | 4067 | 142.36 | 31.45 |
| 226,118 / 226,116 | 121.4 | 155.3 | 830 | 3566 | 272.56 | 63.41 |

CrocInfer decodes 1.25-1.38x faster and prefills 4.05-5.38x faster across the range. Its prefill
falls from 5151 to 3566 tok/s between 1K and 226K (vLLM: 1273 to 830 tok/s), and its decode holds
155 tok/s at 226K against vLLM's 121.

There is no vLLM column for NemoChonk-Nano-95B-A7B: vLLM on XPU would need four B70s for it.

## How it was measured

`curve_bench.py` drives one OpenAI-compatible server (the server itself, no llama-swap in front)
through `/v1/chat/completions`:

- **Prompt:** a slice of the Python standard library source tree (4 MB) sized to the target length,
  with a random session nonce in front so the prefix cache stays cold, followed by a fixed request
  to write an essay.
- **Request:** `temperature 0`, `max_tokens 512`, `ignore_eos`, `enable_thinking false`, streaming
  with `include_usage`. TTFT runs from the request to the first content token; decode tok/s is
  `(completion_tokens - 1) / (end - first token)`; prefill tok/s is `prompt_tokens / TTFT`.
- **Runs:** one 1K warm-up, then two runs per length; the mean is shown (both runs are in the JSON).
- **Lengths:** 1, 2, 4, 8, 16, 32, 64, 128 and 224K target prompt tokens. The two tokenizers differ by
  a few tokens on the same text (the table gives both counts).

Engines (both two cards, TP=2, context 262144, MTP speculation on):

- **vLLM** `v0.35.0rc1.dev111+g3d7020db2.xpu` in `qwen4-vllm-xpu:dflash2-20261204`, run as the
  llama-swap entry does: `--max-model-len 262144 --tensor-parallel-size 2 --gpu-memory-utilization 0.92
  --max-num-seqs 4 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --speculative-config
  '{"method":"mtp","num_speculative_tokens":2}'`. The first pass ran while other LAN clients shared
  the server; the 128K and 224K points were re-measured on an idle server and those values are used.
- **CrocInfer** in `crocinfer-dev:2026.1-26.35`: `scripts/serve.sh --model CKPT --packs b70-pack-fp8
  --port 5810 --capacity 262144 -- --served-model-name qwen4-35b-a3b-fp8` (defaults: `--max-draft 7`,
  `--spec 1`, `--reuse 1`).

Run benchmarks on an idle host: speculation cycles are driven from the CPU and a busy host costs a
few percent.

## Reproduce

```sh
# vLLM: its server listens on 127.0.0.1:5803 while loaded in llama-swap (the first request loads it)
python3 bench/curves/curve_bench.py http://127.0.0.1:5803 qwen4-35b-a3b-fp8 bench/curves/qwen4-vllm.json

# CrocInfer: stop vLLM first (it fills both cards), then serve on a spare port
curl -X POST http://127.0.0.1:8080/api/models/unload/qwen4-35b-a3b-fp8
scripts/serve.sh --model "$CKPT" --packs "$PACKS" --port 5810 --capacity 262144 --name crocinfer-curve --detach
python3 bench/curves/curve_bench.py http://127.0.0.1:5810 qwen4-35b-a3b-fp8 bench/curves/qwen4-crocinfer.json
docker rm -f crocinfer-curve
```

`--merge --lengths 128,224` re-measures only those points and keeps the rest of the output file.
`qwen4-vllm.json` and `qwen4-crocinfer.json` hold every run; the HTML embeds both.
