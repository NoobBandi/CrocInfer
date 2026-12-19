# Expert-deduplicated MoE for verify batches (M = 2..8)

Status: implemented as `moe_decode_dedup` (include/crocinfer/moe_decode.h), bit-identical to `moe_decode`;
measured below. Next step (DPAS for the M x 16 products) is described at the end.

## Why

At TP = 2 a rank holds every expert with half the intermediate (gate/up 2048 x 512 and down
256 x 2048 FP8): 1.5 MB of weights per expert per rank. `moe_decode` runs one row per
(token, top-8 slot), so a verify batch of M tokens reads 8 M expert slices even when tokens share
experts. Consecutive tokens share a lot. Distinct experts per window of M consecutive tokens, layer
routing of the three oracle prompts (all 40 layers, every window of the prefill):

| M | rows (8 M) | distinct mean | p10 | p50 | p90 |
|---|---|---|---|---|---|
| 1 | 8 | 8.0 | 8 | 8 | 8 |
| 2 | 16 | 12.5 | 10 | 12 | 15 |
| 4 | 32 | 19.3 | 15 | 19 | 24 |
| 6 | 48 | 25.1 | 19 | 25 | 32 |
| 8 | 64 | 30.3 | 23 | 30 | 39 |

At M = 8 the bandwidth floor drops from 168 us (64 slices at 600 GB/s) to about 80 us (30 slices).
L2 hides part of the duplicate traffic already (a duplicate slice is often still in L2), so
`moe_decode` lands between the two floors.

## Design

1. **plan** (one work-group of 64 lanes): from `topk_ids [M][8]` build the sorted list of
   distinct experts `uexp[nu]` and `rowof[u][m]`, the (token, slot) row of token m that routes to
   distinct expert u, or -1. Ascending expert order matches the reference's `index_add` order.
   The plan lives at the end of the workspace (`moe_decode_dedup_workspace_bytes`).
2. **gate_up** (one work-group per (distinct expert, K slice); the grid is sized for 8 M rows and
   work-groups past `nu` exit at once): each 16-byte weight load is decoded once and multiplied
   into M x 16 fp32 accumulators (all tokens of the batch, using x staged in SLM; tokens that do not
   route there cost FLOPs only and are not stored). The SLM reduction and the partial store run per
   token that routes there, into the same `h [KS1][row][N2]` layout as `moe_decode`.
3. **down** (one work-group per (distinct expert, I slice, H tile)): the bf16-rounded activation of
   every routed token is formed into SLM, then each weight load feeds M x 16 accumulators; partials
   go to the routed rows of `p [row][KS2][H]` with the row's routing weight.
4. **sum**: unchanged (shared code), so the rank output and the `add` hook are the same.

The per-row arithmetic is the same sequence as in `moe_decode`, so outputs are bit-identical
(`test_moe_glue pool` compares every output element).

## Measured (one card, per-rank shapes, eager device time, us)

Top-8 sets drawn from a pool of D experts, `test_moe_glue pool`:

| M | D | moe_decode | dedup | floor rows | floor distinct |
|---|---|---|---|---|---|
| 2 | 8 | 39 | 34 | 42 | 21 |
| 2 | 16 | 56 | 55 | 42 | 42 |
| 4 | 16 | 91 | 72 | 84 | 42 |
| 4 | 24 | 100 | 105 | 84 | 63 |
| 8 | 16 | 153 | 98 | 168 | 42 |
| 8 | 24 | 176 | 139 | 168 | 63 |
| 8 | 32 | 206 | 167 | 168 | 84 |
| 8 | 64 | 233 | 280 | 168 | 168 |

At the realistic M = 8 (D ~ 30) dedup saves ~40 us per layer per rank (~1.6 ms per verify step
over 40 layers). Without sharing (D = rows) it is slower: the M x 16 FMAs per load make gate_up
ALU-bound at M = 8 (gate_up reaches ~350 GB/s against ~450 GB/s for the row kernel). Selection
rule for now: dedup for M >= 6, `moe_decode` below; M = 4..5 is break-even around D ~ 22.

## Next step: XMX for the M x 16 products

At M = 8 the token count equals the DPAS row count. gate_up per expert is
[8 x K] x [K x 512] and down is [8 x 256] x [256 x 2048]: one DPAS (8 x 16 x 16, fp16 in, fp32
accumulate) replaces 128 FMAs per lane-load. The e4m3 -> fp16 bit trick already yields fp16
operands (exact, scaled by 2^-8), so weights need no extra conversion; x must go bf16 -> fp16
(exact for |x| in [6e-5, 65504]; MoE inputs are well inside, but it needs a range check or a
per-token scale). Expected: gate_up back to the bandwidth limit, i.e. M = 8, D = 30 near
90-100 us instead of 167. Also open: the device could pick dedup vs rows from `nu` in the plan
kernel (both kernel pairs early-exit), removing the host-side M rule.
