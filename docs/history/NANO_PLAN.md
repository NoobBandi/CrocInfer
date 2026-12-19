# NemoChonk Nano on two B70s: plan (P6)

The plan for NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano), written before the port. The exact
model spec is docs/NANO_ARCH.md; the CPU reference is ref/nano/.

## Checkpoint facts (consolidated-*.safetensors, 63.3 GB)

| part | stored | size | note |
|---|---|---|---|
| routed experts, 28 MoE layers x 512 | MXFP4 (U8 pairs, E8M0 scale per 32) | 47.9 GB | w1 4096x768, w2 768x4096 (latent 768) |
| GDP projections, 32 layers | BF16, no scales | 3.9 GB | wq 3072, wk 9216, wv 4608, wo, wo_gate |
| 112 dense weights with `qscale_weight` | BF16 + F32 scale per 32 | ~2.9 GB | sparse-MQA layers, dense FFN, shared experts, indexer wq_b, MTP; vLLM rounds them to MXFP8 at load, so FP8 storage is the official numerics |
| tok_embeddings, output | BF16 | 1.6 + 1.6 GB | vocabulary 262144 |
| vision tower (Pixtral, 30 blocks) + adapter | BF16 | 3.3 GB | |
| MTP layer | experts MXFP4, rest BF16 + scales | 1.9 GB | depth 3 |

## Per-card budget (TP = 2, 34.2 GB per card)

- experts split by expert hidden (4096 -> 2 x 2048) or by expert id: 24.0 GB
- dense: qscaled weights as FP8 1.45 GB; GDP projections BF16 1.95 GB (FP8 0.98 GB if it holds up)
- lm_head split by vocabulary 0.8 GB (FP8 0.4); embeddings stay on the host (row gather, as PLE)
- MTP 0.95 GB; vision 1.65 GB (could live on one card, or load on demand)
- KV: 8 attention layers x one KV head x 256 (+ indexer keys 128), FP8: ~5 KB per token, both cards
  (one KV head does not split): 256K = 1.3 GB
- total ~30.5-31.5 GB per card: 256K fits with ~2 GB for workspaces and states.

## Decode cost floor (585 GB/s per card)

Per token and card: experts 10 of 512 at 3.3 MB, 28 layers, half per card: 0.46 GB = 0.79 ms;
dense BF16 GDP 1.95 GB = 3.3 ms (FP8: 1.7 ms); qscaled FP8 0.73 GB = 1.2 ms; head 0.4-0.8 GB.
The GDP projections dominate: about 5.5 ms (180 tok/s) at BF16, 3.9 ms (250 tok/s) with FP8 GDP,
before MTP. Qwen4 reached ~70% of its floor.

## Order

1. Reference and spec (ref/nano, docs/NANO_ARCH.md); tekken tokenizer (done: exact vs mistral_common);
   chat rendering (src/tokenizer/chat_mistral).
2. Pack: crocinfer-pack for Nano (MXFP4 experts kept as is, re-laid for the kernels; MXFP8 for qscaled
   weights; per-rank split).
3. Kernels: MXFP4 latent-MoE decode (dequant in registers, DPAS for verify/prefill), GDP decode and
   chunked prefill (3 Householder steps), sparse MQA with the DSA indexer (top-2048), wide residual
   (3 streams) fused with the norms, clamped ReLU^2 FFN.
4. Model: step and prefill against the reference layer by layer; then MTP depth 3 speculation.
5. Server: tekken chat, [THINK] and [TOOL_CALLS] output parsing, images (Pixtral).
