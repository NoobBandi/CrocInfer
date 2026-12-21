# EXL3 (mul1 trellis) weights on the B70: research notes and first measurements

This note records what was learned about EXL3, the weight format of
[ExLlamaV3](https://github.com/turboderp-org/exllamav3) (MIT), and about
[xe-serve](https://github.com/SergiioB/xe-serve) (Apache-2.0), an independent Battlemage engine that
runs EXL3 and its own "XeBit" formats. It also gives the results of two probes in this repository:
how fast a mul1 trellis GEMV runs on one B70, and how much error EXL3-style requantization adds to
NemoChonk Nano's MXFP4 experts.

## The format in short

EXL3 is QTIP (Tseng et al. 2024, "QTIP: Quantization with Trellises and Incoherence Processing")
with a few engineering choices of its own.

- **Incoherence processing.** Each weight matrix gets random signs and a 128-point Hadamard
  transform on both sides, with per-channel scales folded into two fp16 vectors. The rotated weights
  look Gaussian. At inference the activations are rotated on the way in and the outputs on the way
  out, so every expert needs its own input and output transform.
- **Bitshift trellis.** A tile of 256 weights is one tail-biting ring of 256·K bits. Weight t is
  decoded from the 16-bit window that ends at bit (t+1)·K, so each weight costs K bits while the
  decoder sees 16. Fractional rates (2.5, 3.5) alternate K and K+1.
- **Codebook "mul1"** (the default since mid-2026): `p = state * 0x83DCD12D`, and the weight is
  `(bytesum(p) - 510) / 147.7`. Its value set is small (about 800 distinct fp16 values) but its MSE
  equals the other codebooks'. Because the value is affine in a byte sum, one dp4a computes it.
- **Quantization** is Viterbi over each tile, guided by LDLQ with per-layer Hessians from calibration
  data (default 250 rows of 2048 tokens). ExLlamaV3's converter needs CUDA or ROCm.
- **Quality** (ExLlamaV3's chart, Qwen 3.8 Flash Next MoE, KL to BF16): 0.068 at 2.05 bpw, 0.0177
  at 3.05, 0.0067 at 4.05. GGUF IQ4_XS (about 4.05 bpw) gives 0.0165, NVFP4 W4A16 (about 4.8 bpw) 0.0100.

## Probe 1: decode speed on one B70 (`probe_trellis_gemv`)

A GEMV with M = 1 over 65536 × 4096 random trellis weights (67-134 MB, far beyond L2). The decoder
follows xe-serve's approach.

- One ESIMD thread handles 16 output rows, and each SIMD16 instruction decodes the same weight
  index of all 16 rows.
- Every 16-bit window lies inside two adjacent halfwords, so one shift extracts it.
- `dp4a(state * 0x83DCD12D, 0x01010101, 0x6400)` produces the fp16 bit pattern of `1024 + bytesum`
  directly. DPAS multiplies and accumulates that against the activations, and the constant offset
  is removed once at the end.

| bits per weight | bandwidth | weights per second |
|---|---|---|
| 3 | 591 GB/s | 1576 G/s |
| 4 | 531-595 GB/s | 1062-1190 G/s |
| 2 | 156 GB/s | 624 G/s (the 2-bit case is not optimised) |

- **How it compares with MXFP4.** Our MXFP4 path streams about 990 G weights/s (4.25 bits at about
  90 % of bandwidth). At 3 bits the trellis delivers 1.6 times more weights per second. At 4 bits it
  is about level with MXFP4, but has less error per bit.
- **The approaches that did not work.** A SIMT version that converted each value to fp32 and did
  the FMA on the ALU stopped at about 870 G weights/s, which makes it compute bound. An int8
  activation variant using mixed-sign dp4a was slower still (310-340 G/s).

## Probe 2: requantizing Nano's MXFP4 experts (`probe_trellis_quality`)

Nano's routed experts ship in MXFP4, so EXL3 can only start from those weights. The probe works on
18 expert matrices (blocks 3, 20 and 36; experts 0, 177 and 411; w1 and w2; 512 sampled tiles
each):

1. Decode each matrix from MXFP4.
2. Apply the incoherence transform.
3. Quantize each tile with tail-biting Viterbi and the mul1 codebook. This uses no Hessian and no
   LDLQ, so it overstates the output error somewhat.

The table gives the relative squared error added. The yardstick is the error MXFP4 itself makes on
the same rotated weights, 0.0129.

| bits per weight | added error | vs MXFP4's own error | expert bytes per card |
|---|---|---|---|
| 4 | 0.0050 | 0.39 × | 23.3 GB (-6 %) |
| 3.5 (interpolated) | about 0.0097 | about 0.75 × | 20.4 GB (-18 %) |
| 3 | 0.0188 | 1.46 × | 17.5 GB (-29 %) |
| 2 | 0.0721 | 5.6 × | 11.7 GB |

What this means for Nano:

- The model was released in MXFP4, so its experts are exact as they stand. Any requantization is
  pure added error.
- **4 bits** adds little error but also saves little.
- **3.5 bits** frees about 4.4 GB per card. That is enough for a 1M-token context (the caches need
  about 7 KB per token per card).
- **3 bits** frees 7.3 GB per card and would decode faster, at an error larger than MXFP4's own.
- **The real measure is end to end.** That means teacher-forced agreement and KL against the
  current engine on the reference dumps, after quantizing with calibration Hessians (LDLQ).

EXL3 pays off more for models that ship in BF16 or FP8. For those it is the best quality per byte
known on this hardware. For example, Qwen4-35B-A3B at about 4 bits instead of FP8 halves the weight
bytes per token.

## What an integration would take

1. **A GPU Viterbi encoder with LDLQ.** The encoder in this probe runs on the host at about 1600
   tiles per second, so the 350 M tiles of Nano would take days on the host. The pack tool would
   produce the trellis packs.
2. **Calibration through the engine.** Capture each layer's expert inputs (routing-weighted, as
   ExLlamaV3's `moe_affinity`) to build the Hessians.
3. **Kernels for the trellis format:**
   - MoE decode (M ≤ 8) with the per-expert input and output Hadamard transforms;
   - grouped MoE prefill on DPAS, as int8 (ExLlamaV3 and xe-serve shift `bytesum >> 2` into int8)
     or as fp16;
   - the dense GEMV and GEMM paths, if dense layers are converted too.
4. **A pack-format extension:** a trellis dtype, the sign and scale vectors, and the bits per tensor.
5. **Evaluation** against the reference dumps and the current MXFP4 engine.

## Other xe-serve techniques worth borrowing

These come from xe-serve's documentation and source. Its performance figures are self-reported.

- **MXFP4 prefill on INT8 DPAS.** A pair of E2M1 values converts exactly to an int8 in -12..12, so
  grouped MoE prefill can run on INT8 DPAS with no error in the weights. xe-serve reports 6.8K tok/s
  prefill for Nano on two B70s, against our 2.7K.
- **All-reduce fused with the residual add and RMSNorm** in one kernel, with device-side epoch
  flags. It removes a launch and a host synchronisation per layer and can be recorded into a graph.
- **INT8 collectives during prefill only.** This halves the bytes sent over PCIe while decode stays
  exact.
- **L2-sized weight strips** for prefill GEMMs, and separate 128- and 256-register builds of each
  kernel with a check that nothing spills.
- **Sampling inside the decode graph** (top-64 and top-p computed on the GPU, 512 B copied back).
- **Compressed KV for very long contexts:** k8v4, and vector-quantized V with exact attention sinks.

The xe-serve source records two dead ends, which these numbers make it possible to skip:

- lookup tables in SLM, limited to 236-441 GB/s by bank conflicts;
- reading cold experts straight from host USM, 31 % slower than copying them on a copy engine.
