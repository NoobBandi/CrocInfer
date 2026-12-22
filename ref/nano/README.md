# Nano CPU reference

`nano_ref.py` is a CPU-only fp32 reference of NemoChonk-Nano-95B-A7B-Preview. It covers the
text model and the depth-3 MTP head, written from Mistral's vLLM implementation. The math it
implements is specified in `docs/NANO_ARCH.md`. It needs no GPU and about 21 GB of RAM: the
non-expert weights are cached and 6 GB of dequantized experts are kept in an LRU.

```
MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview ref/nano/run.sh                 # en, zh, code: 128 greedy tokens + MTP
MODEL=... ref/nano/run.sh --prompts en --gen 4 --dump-steps 1                 # smoke test
MODEL=... ref/nano/run.sh --mode check                                        # prefill / chunked / decode agreement
MODEL=... ref/nano/run.sh --mode check --topk 16                              # same, with the indexer really selecting
MODEL=... ref/nano/run.sh --mode check --check-variants none --emulate-fp8    # logits of the served numerics
MODEL=... ref/nano/run.sh --prompts long --gen 16                             # 3.7K-token needle prompt (top-2048 drops positions)
```

`run.sh` runs the script in docker, on the CPU only, in the image built from `ref/Dockerfile`
(public `python:3.14-slim` base, the packages pinned in `ref/requirements.txt`); it builds the image
on first use. Without docker, `pip install -r ref/requirements.txt` gives the same environment.

`check_modules.py` holds the unit cross-checks against the official plain-torch functions,
which are copied into it. Run it with `SCRIPT=check_modules.py ref/nano/run.sh`.

`vision_ref.py` is the reference of the vision path (image to `[IMG]` embeddings, in bf16 as vLLM
serves it; about a minute per image):

```
MODEL=... SCRIPT=vision_ref.py ref/nano/run.sh --make-test-images /dumps/in   # two synthetic test images
MODEL=... SCRIPT=vision_ref.py ref/nano/run.sh --fp32 --image /dumps/in/chart.png --image /dumps/in/shapes.png
```

The first writes `in/chart.png`, `in/shapes.png` and `vision/<name>/`; the second writes the fp32 yardstick
`vision/<name>-fp32/`. `test_nano_vision oracle MODEL DUMPS` (CTest `test_nano_vision_dumps`) checks
the C++ preprocessing and encoder against both.

## Numerics

The defaults (`--weights fp8`, no `--emulate-fp8`) are:

- Weights with a `qscale_weight` are quantized to MXFP8 with the stored scales and
  dequantized again. This gives the served weights exactly.
- The MXFP4 experts are dequantized exactly.
- All other weights are BF16.
- Every activation, the KV cache and the indexer are fp32.

`--emulate-fp8` adds three quantizations of the official CUDA serving path:
- dynamic MXFP8 activations for the MXFP8 linears and the experts;
- the 528-byte FP8 KV cache rows;
- the FP8 indexer.

`--weights bf16` uses the raw checkpoint values instead.

## Dumps

Dumps go to `<main checkout>/ref/dumps/nano` (gitignored), or to `$DUMPS`. The tensor
documentation is in `index.json` (`tensor_docs`).

Each prompt has its own directory, containing:

- `manifest.json`, with:
  - the rendered prompt and its segment ids;
  - the input and generated ids and text;
  - the greedy margins;
  - the MTP acceptance;
  - per step, the tensor files.
- `input_ids.npy`, `generated_ids.npy`, `greedy_top20_{ids,logits}.npy`.
- `prefill/`, `decode<N>/`, one per dumped step:
  - all 3 residual streams after the mixer and after each block;
  - mixer and FFN inputs and outputs;
  - GDP gated-norm output; all GDP internals and states for blocks 0 and 4;
  - MQA q/k/v;
  - indexer q/k/weights/scores/top-k;
  - router logits, top-10 ids and weights;
  - MoE latent, routed and shared outputs;
  - final hidden, logits and top-20.

  Prompts longer than 128 tokens keep rows 0 and the last 8.
- `mtp/`:
  - `drafts.npy`, holding `[positions, 3]`; `drafts[i, k-1]` is the depth-k draft at
    position i, a prediction of token i+1+k;
  - the teacher-forced pass at the last prompt position;
  - the depth 2 and 3 forwards there.

Greedy rule: fp32 logits, ties go to the lowest id, and EOS does not stop the loop.
