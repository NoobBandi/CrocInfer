<!-- SPDX-License-Identifier: Apache-2.0 -->
# Benchmark prompts

The decode speeds in the top-level README were measured on these prompts. Each file holds one user
message (the trailing newline is not part of it). `scripts/bench.sh` runs them with the settings
below; `crocinfer-run --bench-prompts DIR` runs them directly.

```sh
scripts/bench.sh --model $CKPT --packs $PACKS                 # either model, both cards
```

## NemoChonk-Nano-95B-A7B (`nano/`)

| file | user message |
|---|---|
| `en.txt` | Explain why the sky is blue in three sentences. |
| `zh.txt` | 請用三句話解釋天空為什麼是藍色的。 |
| `code.txt` | Write a Python function that returns the n-th Fibonacci number iteratively. |

- Chat rendering: the tekken v15 format, as vLLM's mistral tokenizer mode renders it, with the
  system message `You are a helpful assistant.` and `reasoning_effort` `low`. The prompts are 33 /
  41 / 37 tokens.
- Greedy decoding, 256 tokens (the first one from the prompt's last step), `</s>` ignored.
- Timing: `prefill()` of all but the last prompt token and one step of the last token, then the
  decode of the other 255 tokens, timed alone: plain steps, or MTP speculation with 1 / 2 / 3 drafts
  per cycle. One process, cold graphs (each verify shape is recorded during its first run).
- Command (what `scripts/bench.sh` runs):

  ```sh
  build/crocinfer-run --packs /packs --model /model --capacity 33792 --bench-prompts bench/prompts/nano \
    --system 'You are a helpful assistant.' --reasoning-effort low --greedy --ignore-eos \
    --max-new 256 --spec 0,1,2,3 --prefill-bench 1024,8192,32768
  ```

## Qwen4-35B-A3B-FP8 (`qwen4/`)

| file | user message |
|---|---|
| `en.txt` | Write a long, detailed story about a lighthouse keeper who finds a message in a bottle. |
| `zh.txt` | 請用繁體中文寫一篇很長的故事，主角是一位在燈塔工作的守塔人，某天撿到一個漂流瓶。 |
| `code.txt` | Write a complete Python implementation of a red-black tree with insert, delete and search, with comments. |

These are the prompts `crocinfer-run --spec-bench` has built in.

- Chat rendering: the checkpoint's chat template, no system message, reasoning effort `off`
  (the template's own system line and an empty `<think></think>`).
- Greedy decoding, 300 tokens, EOS ignored.
- Timing: the prompt in 8-row steps, then the other 299 tokens timed. Every prompt and draft
  setting runs twice and the second run is reported. The drafts value is the most drafts per cycle:
  the adaptive draft count (`SpecConfig`) decides below it. The README's figure uses 7, the default.
- Command:

  ```sh
  CROCINFER_PF_BENCH_SPLITS=160 build/crocinfer-run --packs /packs --model /model --capacity 33792 \
    --bench-prompts bench/prompts/qwen4 --max-new 300 --spec 0,1,2,3,7 --prefill-bench 1024,8192,32768
  ```

## Prefill

`--prefill-bench` times `prefill()` of a prompt of N tokens: the tokens of `prefill.txt` (an English text written for this),
repeated. For Nano the MTP layer's cache rows are written as well, as `crocinfer-serve` does when it
speculates; best of two runs. For Qwen4: best of three runs, at the default micro-batch split.

## Reference results

`scripts/bench.sh` on the development machine (two B70s, decode tok/s, 2026-12-22):

| prompt | Nano plain | Nano 1 / 2 / 3 drafts | Qwen4 plain | Qwen4 max 7 drafts |
|---|---|---|---|---|
| en | 109.4 | 153.2 / 156.3 / 153.2 | 137.2 | 171.9 |
| zh | 109.7 | 137.1 / 138.8 / 124.9 | 137.1 | 156.9 |
| code | 109.7 | 162.1 / 180.9 / 176.9 | 137.3 | 246.3 |

Prefill tok/s at 1K / 8K / 32K tokens: Nano 3985 / 4103 / 3954 (with the MTP rows), Qwen4
6111 / 6059 / 5202.

- Nano's greedy output with speculation equals plain decoding for all 256 tokens (the
  "same as plain" column). Qwen4's verify steps run M > 1 kernels that round differently, so its
  speculative text leaves the plain one after some tokens; both are valid greedy decodes.
- The speculative cycles are driven by the host. A busy host CPU (a parallel build, for example)
  cost Nano up to 5 % in our runs; benchmark on an idle machine.
