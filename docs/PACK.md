# Pack format (.b70pack) and the Qwen4-35B-A3B tensor-parallel split

`crocinfer-pack` (src/tools/pack.cpp, rules in src/tools/pack_plan.cpp) turns the official
Qwen4-35B-A3B-FP8 safetensors checkpoint into three files:

| file | content | tensors | bytes |
|---|---|---:|---:|
| `qwen4-35b-a3b.rank0.b70pack` | everything card 0 needs (replicated + its half of every split tensor) | 1088 | 20.32 GB |
| `qwen4-35b-a3b.rank1.b70pack` | same for card 1 | 1088 | 20.32 GB |
| `qwen4-35b-a3b.host.b70pack` | PLE n-gram table (host memory) + its small buffers | 5 | 20.48 GB |

The runtime maps a file with `io::PackFile` (src/io/pack_reader.h) and uploads the tensors itself. No
conversion happens at load time: every tensor is already in the layout its kernel reads.

## Source inventory

64361 tensors, 60.16 GB in 33 shards (`crocinfer-pack --model DIR --inventory` lists every tensor;
`--plan` prints the full pack plan). Grouped:

| group | tensors | GB | dtype / shapes |
|---|---:|---:|---|
| routed experts (40 layers x 256) | 61440 | 32.220 | gate/up F8_E4M3 [512, 2048] + F32 scale [4, 16]; down F8_E4M3 [2048, 512] + F32 [16, 4] |
| PLE n-gram table (layer 1) | 128 | 20.480 | `ngram_embedding.shard_0..127` F8_E4M3 [1250028, 128] each |
| gated deltanet (30 layers) | 270 | 2.023 | in_proj_qkv [8192, 2048], in_proj_z [4096, 2048], in_proj_a/b [32, 2048], conv1d [8192, 1, 4], A_log / dt_bias [32], norm [128], out_proj [2048, 4096]; all BF16 |
| lm_head | 1 | 1.017 | BF16 [248320, 2048] |
| embed_tokens | 1 | 1.017 | BF16 [248320, 2048] |
| MTP (`mtp.*`, one full-attention layer + MoE) | 1565 | 0.912 | fc_embedding / fc_hidden [2048, 2048], pre_fc_norm_embedding [2048], pre_fc_norm_hidden [8192], mixer, layers.0 as below |
| vision tower (`model.visual.*`) | 333 | 0.893 | **not packed** (text-only engine) |
| hyper-connections (attn + mlp per layer, final mixer) | 323 | 0.686 | hc_norm [8192], input_mix_weight_down [256, 8192], input_mix_weight_up [8192, 256], block_inject_weight [4, 8192]; BF16 |
| full attention (10 layers) | 60 | 0.545 | q_proj [8192, 2048], k_proj / v_proj [512, 2048], o_proj [2048, 4096], q_norm / k_norm [256]; BF16 |
| shared expert | 120 | 0.252 | gate/up [512, 2048], down [2048, 512]; BF16 |
| router + shared-expert gate | 80 | 0.042 | mlp.gate [256, 2048], shared_expert_gate [1, 2048]; BF16 |
| PLE other (layer 1) | 10 | 0.042 | key_proj [8192, 2048], value_proj [2048, 2048], norm_query/key/conv [8192], conv1d [8192, 1, 4]; layer_multipliers I64 [3], ngram_heads_offsets / vocab_sizes I64 [16], ngram_embedding.weight_scale BF16 [1] |
| QSA indexer (10 layers) | 30 | 0.026 | index_qk_proj [640, 2048] (4 q heads x 128 + 1 key head), q/k_layernorm [128]; BF16 |

Only the routed experts and the n-gram table are FP8; every dense projection is BF16 in this
checkpoint. There is no per-layer input/post-attention RMSNorm (the hyper-connection hc_norm is it) and
no final `norm` (the final hyper_connection_mixer's hc_norm). `config.json` says `ple_layer_ids: [2]`
but the checkpoint's PLE block is `layers.1.ple`; the packer takes the PLE layers from the tensors and
records them in the metadata (`ple_layers`).

## Pack sizes by group

From `crocinfer-pack --plan` (tensor bytes; file sizes add < 1 MB of 4 KiB padding and directory):

| category | rank0 GB | rank1 GB | host GB |
|---|---:|---:|---:|
| experts (40 layers) | 16.110 | 16.110 | 0 |
| embed (replicated) | 1.017 | 1.017 | 0 |
| linear_attn | 1.012 | 1.012 | 0 |
| hyper_connection | 0.686 | 0.686 | 0 |
| lm_head (vocab half) | 0.509 | 0.509 | 0 |
| mtp (all of it, same rules) | 0.479 | 0.479 | 0 |
| attention | 0.273 | 0.273 | 0 |
| shared_expert | 0.126 | 0.126 | 0 |
| ple (projections, norms, conv, buffers) | 0.042 | 0.042 | 0 |
| router | 0.042 | 0.042 | 0 |
| indexer | 0.026 | 0.026 | 0 |
| ple_table | 0 | 0 | 20.480 |
| **total** | **20.321** | **20.321** | **20.480** |

That leaves about 11.5 GB of each 32 GB card for KV cache, recurrent state and activations.

## Naming

Pack names are the source names without the `model.language_model.` prefix (`layers.3.self_attn.q_proj.weight`,
`embed_tokens.weight`, `hyper_connection_mixer.hc_norm.weight`); `lm_head.weight` and `mtp.*` keep
their names. The 256 experts of a layer are fused into four tensors:
`layers.N.mlp.experts.{w13,s13,w2,s2}` (and `mtp.layers.0.mlp.experts.*`). The host table is
`layers.1.ple.ple_embedding.ngram_embedding.weight`. `conv1d.weight` loses its middle 1-dim ([C, k]).

## Split rules (TP = 2, rank r in {0, 1})

| tensor | split | layout | rank r holds |
|---|---|---|---|
| hyper-connection weights, every RMSNorm weight, mlp.gate, shared_expert_gate, QSA indexer, PLE layer weights, embed_tokens, MTP fc_* / pre_fc_norm_* / mixer | replicated | KN for projections, row_major otherwise | everything |
| self_attn.q_proj | column | KN [2048, 4096] | q heads 8r .. 8r+7; per head the 512 columns are [q (256) \| output gate (256)] as in the source (`view(..., -1, head_dim * 2).chunk(2)`) |
| self_attn.k_proj, v_proj | column | KN [2048, 256] | kv head r (q head h reads kv head h / 8, so the halves line up) |
| self_attn.o_proj | row | KN [2048, 2048] | input rows of q heads 8r .. 8r+7; ranks' outputs are summed |
| q_norm, k_norm | replicated | row_major [256] | per head-dim weight |
| linear_attn.in_proj_qkv | column | KN [2048, 4096] | columns [q of key heads 8r..8r+7 (1024) \| k of the same heads (1024) \| v of value heads 16r..16r+15 (2048)] |
| linear_attn.conv1d | column | row_major [4096, 4] | the same channels in the same order as in_proj_qkv |
| linear_attn.in_proj_z | column | KN [2048, 2048] | value heads 16r .. 16r+15 |
| linear_attn.in_proj_a, in_proj_b | column | KN [2048, 16] | value heads 16r .. 16r+15 |
| linear_attn.A_log, dt_bias | column | row_major [16] | value heads 16r .. 16r+15 |
| linear_attn.norm | replicated | row_major [128] | shared by all heads |
| linear_attn.out_proj | row | KN [2048, 2048] | input rows of value heads 16r .. 16r+15 |
| shared_expert.gate_proj, up_proj | column | KN [2048, 256] | intermediate 256r .. 256r+255 |
| shared_expert.down_proj | row | KN [256, 2048] | same intermediate rows |
| experts.w13 | column | EKN F8 [256, 2048, 512] | per expert [gate (256) \| up (256)] columns of intermediate 256r .. 256r+255 |
| experts.s13 | column | EKN block scale F32 [256, 16, 4] | matching 128 x 128 block scales: columns [gate blocks 2r, 2r+1 \| up blocks 2r, 2r+1] |
| experts.w2 | row | EKN F8 [256, 256, 2048] | per expert the 256 intermediate rows of this rank, transposed down_proj |
| experts.s2 | row | EKN block scale F32 [256, 2, 16] | blocks 2r, 2r+1 of the intermediate dim |
| lm_head | column | KN [2048, 124160] | vocab 124160r .. 124160r+124159 |
| PLE n-gram table | host | row_major F8 [160003584, 128] | shards 0..127 concatenated in order (row = hashed n-gram id); weight_scale (BF16 [1], per-tensor) and the hash buffers are copied alongside |

Value head j of the gated deltanet reads key head j / 2 (`repeat_interleave`), and q head h of the
attention reads kv head h / 8 (`repeat_kv`), so contiguous halves keep every dependency on one rank.

### One card (`--world 1`)

With `--world 1` (Qwen4, with `--experts-mxfp4`) the same rules give rank 0 everything: q_proj KN
[2048, 8192] (both KV heads' 8 query heads), k / v [2048, 512], in_proj_qkv [2048, 8192] = q (16 key
heads) | k | v (32 value heads), the shared expert's 512 intermediate columns, the experts' full 512
(w1 [256, 1024, 1024]) and lm_head [2048, 248320]. Header `world` is 1 and there is no rank1 file;
the host file is the same as for two cards. Rank 0 is 21.0 GB with `--dense-fp8`. The runtime runs
the attention once per KV head (the outputs side by side, `AttnDesc::ldo`), the GDN with 16 / 32
heads, `lm_candidates` on each vocabulary half, and has nothing to all-reduce: the output projections
write the bf16 sums directly.

On one B70 (MXFP4 experts): NLL 1.917 / 1.266 / 0.880, teacher-forced steps that differ from the
BF16 oracle 15 / 10 / 5 of 127 (two cards, same packs' content: 15 / 12 / 4), plain decode 113 tok/s,
MTP 2 drafts 123 / 118 / 170 tok/s, prefill 4,916 tok/s at 4K and 2,820 at 128K. 262144 tokens of
context leave 3.5 GB free with the vision tower loaded.

## Layouts

`Layout` tags (src/io/pack_format.h); kernels assert them through `PackFile::get(name, layout, dtype)`:

| tag | value | meaning | consumer |
|---|---:|---|---|
| `row_major` | 0 | source orientation, C order | norms, conv weights, embeddings, buffers, the n-gram table |
| `kn` | 1 | nn.Linear weight transposed: W[K, N] row major, y = x @ W | BF16: gemv_kn (include/crocinfer/gemv_kn.h); FP8 (`--dense-fp8`): gemv_small with `scale_per_col` |
| `kn_block_scale` | 2 | F32 [K/128, N/128] scales of an FP8 KN weight | gemv_small `Desc::scale` (unused: the checkpoint has no block-FP8 dense weights) |
| `ekn` | 3 | expert stack [E, K, N] row major | moe_decode `w13` [E, K, N2], `w2` [E, N2/2, H] |
| `ekn_block_scale` | 4 | F32 [E, K/128, N/128] | moe_decode `s13`, `s2` |
| `kn_col_scale` | 5 | F32 [N] per-output-column scales of an FP8 KN weight, named `<weight>_scale` | gemv_small `Desc::scale` with `scale_per_col` (`--dense-fp8` packs only) |

FP8 bytes are the source e4m3fn bytes unchanged. Scales are the checkpoint's `weight_scale_inv` values
unchanged, i.e. the dequantisation multipliers (w = fp8 * scale); the kernels' 2^-8 decode trick
multiplies by 256 internally. BF16 stays BF16 unless the pack is written with `--dense-fp8` (below).
The runtime picks the kernel per projection from the entry's dtype: BF16 `kn` -> gemv_kn, F8_E4M3 `kn`
(+ `<name>_scale`, `kn_col_scale`) -> gemv_small; metadata `dense_fp8` records the options used.

### Why KN for BF16 too (gemv_kn vs row_gemv)

Every BF16 projection is stored KN. The alternative, the source orientation [N, K] read by `row_gemv`
(include/crocinfer/gemv_bf16.h, used by the HC and PLE layer kernels on checkpoint tensors), was measured
against gemv_kn on the same bytes for every per-rank dense shape at M = 1, 4 and 8 (`test_gemv_kn
bench`, card 1, weights streamed from DRAM, graph time per call): KN is faster on every shape at every
M (1.2-2.7x; the gap grows with M because row_gemv's SIMT FMAs scale with M while gemv_kn's bf16 DPAS
does not), and row_gemv cannot run K = 256 (HC up, shared-expert down). There is no `nk` layout. The HC
and PLE kernels have to move their down / inject / key / value GEMVs to gemv_kn on the pack tensors
(row_gemv's HC-down epilogue becomes an epilogue on the gemv_kn output).

"% floor" = (weight bytes / 585 GB/s) / time; 585 GB/s is the measured streaming read rate (peak 608),
so the 508 MB lm_head slightly exceeds it. The small shapes are latency bound (~1.5-2 us per launch in a
graph whatever the size).

| K x N | role (calls/token/rank) | BF16 MB | KN BF16 us (M=1/4/8) | KN % floor (M=1/4/8) | row_gemv [N,K] us (M=1/4/8) | FP8 gemv_small us (M=1/4/8) | FP8 % floor (M=1/4/8) |
|---|---|---:|---|---|---|---|---|
| 2048x4096 | in_proj_qkv (30), q_proj (10) (40) | 16.777 | 31.54 / 33.12 / 33.70 | 91 / 87 / 85 | 43.25 / 55.77 / 71.69 | 17.76 / 19.95 / 24.03 | 81 / 72 / 60 |
| 2048x2048 | in_proj_z, out_proj (30 each), o_proj (10), ple value (1) (81) | 8.389 | 16.38 / 17.74 / 17.24 | 88 / 81 / 83 | 23.25 / 31.69 / 38.12 | 9.63 / 11.08 / 13.91 | 75 / 65 / 52 |
| 2048x16 | in_proj_a, in_proj_b (30 each) (60) | 0.066 | 2.15 / 2.48 / 2.88 | 5 / 4 / 4 | 2.68 / 3.66 / 4.94 | stays BF16 | |
| 2048x32 | fused in_proj_a + b (not packed) | 0.131 | 2.07 / 2.37 / 2.66 | 11 / 10 / 8 | 3.19 / 4.13 / 5.22 | stays BF16 | |
| 2048x256 | k/v_proj (20), router (40), shared gate/up (80) (140) | 1.049 | 3.63 / 3.88 / 4.05 | 49 / 46 / 44 | 4.68 / 5.44 / 6.47 | 2.93 / 3.23 / 4.10 (router stays BF16) | 31 / 28 / 22 |
| 2048x512 | fused shared gate + up, or k + v (not packed) | 2.097 | 5.37 / 5.66 / 5.75 | 67 / 63 / 62 | 6.91 / 9.16 / 11.50 | 4.22 / 4.99 / 7.23 | 43 / 36 / 25 |
| 2048x640 | QSA index_qk_proj (10) | 2.621 | 6.53 / 6.84 / 7.18 | 69 / 66 / 62 | 8.45 / 11.61 / 15.28 | 4.41 / 5.36 / 7.67 | 51 / 42 / 29 |
| 8192x256 | HC input_mix down (81) | 4.194 | 9.52 / 10.00 / 10.42 | 75 / 72 / 69 | 13.41 / 17.75 / 22.67 | 6.14 / 7.11 / 8.44 | 58 / 50 / 42 |
| 256x8192 | HC input_mix up (81) | 4.194 | 8.63 / 9.18 / 9.09 | 83 / 78 / 79 | n/a (K % 512) | 5.23 / 5.95 / 7.76 | 70 / 61 / 47 |
| 8192x4 | HC block_inject (80) | 0.066 | 2.32 / 2.39 / 2.54 | 5 / 5 / 4 | 3.57 / 5.53 / 6.77 | stays BF16 | |
| 2048x1 | shared_expert_gate (40) | 0.004 | 1.40 / 1.67 / 1.81 | 0 / 0 / 0 | 2.50 / 3.49 / 4.79 | stays BF16 | |
| 256x2048 | shared_expert down (40) | 1.049 | 3.06 / 3.24 / 3.32 | 59 / 55 / 54 | n/a (K % 512) | 2.34 / 2.67 / 3.11 | 39 / 34 / 29 |
| 2048x8192 | ple key_proj (1) | 33.554 | 61.43 / 66.13 / 63.81 | 93 / 87 / 90 | 79.56 / 102.70 / 130.29 | 34.27 / 39.44 / 45.80 | 84 / 73 / 63 |
| 2048x124160 | lm_head (vocab half) (1) | 508.559 | 850.99 / 868.78 / 873.20 | 102 / 100 / 100 | 1091.55 / 1412.71 / 1839.05 | 444.63 / 499.15 / 575.27 | 98 / 87 / 76 |

Summed over a decode step (calls x time, these shapes only): BF16 KN 6.04 / 6.40 / 6.48 ms per rank at
M = 1 / 4 / 8 against a 4.78 ms read floor; dense FP8 3.81 / 4.31 / 5.25 ms against 2.41 ms. Fusing
in_proj_a + b into one 2048 x 32 tensor would save another ~2 us per linear-attention layer; the
skinny shapes (2048x16, 8192x4, 2048x1: 180 calls) cost ~0.4 ms per token at any M.

## Dense FP8 option (`--dense-fp8`)

`crocinfer-pack ... --dense-fp8 [--dense-fp8-min-numel N] [--dense-fp8-skip REGEX]` stores every BF16 KN
projection that passes the filters as F8_E4M3 `kn` under its usual name plus `<name>_scale`, F32 [N],
layout `kn_col_scale` (w[k, n] = fp8[k, n] * scale[n]), which is gemv_small's `scale_per_col` input.
The conversion is checked bit for bit against torch's float8_e4m3fn cast by
`tests/pack_check.py --synthetic --dense-fp8`: scale[n] = max(amax_k |w[n, k]|, 1e-12) / 448
over this rank's K slice (row-split tensors: each rank scales its own half), fp8 = round-to-nearest-even
of clamp(w / scale, +-448). The same conversion on the vLLM XPU path moved the NLL on three fixed
texts en/zh/code from 1.926/1.266/0.881 (BF16) to 1.934/1.261/0.877 (FP8).

Filters (src/tools/pack_plan.h `PlanOptions`):
- shape: gemv_small's per-column XMX rule (`gemv_small::check`, `choose`): N >= 64, N % 16 == 0,
  K % 32 == 0. in_proj_a / in_proj_b (N = 16), block_inject (N = 4) and shared_expert_gate (N = 1)
  stay BF16 for gemv_kn.
- `--dense-fp8-skip` (searched regex on the pack name), default
  `(^|\.)mlp\.gate\.weight$|shared_expert_gate\.weight$|^mtp\.`: the MoE router (routing precision,
  kept BF16 in the vLLM measurement above) and MTP (also BF16 there).
- `--dense-fp8-min-numel` (per-rank K * N), default 0: everything else is converted, as in the
  vLLM measurement above.

Real packs (`test_gemv_kn pack BF16PACK FP8PACK`, 17 tensors of layers 0, 1, 3 and lm_head): gemv_small
on the FP8 pack matches the dequantised reference to ~1e-7 rel_l2 (the scale convention is right), and
the FP8 output differs from the BF16 one by 2.1-2.8% rel_l2 (e4m3's 3-bit mantissa).

Result: 425 projections per rank converted, rank file 18.997 GB instead of 20.322 GB (1513 tensors instead of 1088) (host file
unchanged: write it from the BF16 run or reuse it, `--ranks 0,1`).

## MXFP4 experts option (`--experts-mxfp4`)

`crocinfer-pack ... --experts-mxfp4` requantizes the routed experts (FP8 e4m3 with 128 x 128 block
scales in the checkpoint) to MXFP4 and stores them, per layer and the MTP layer, in place of
`experts.{w13,s13,w2,s2}`:

| name | split | layout / dtype / shape (per rank) | content |
|---|---|---|---|
| experts.w1 | column | row major U8 [256, 512, 1024] | per expert 512 rows of 2048 MXFP4 elements: gate rows 256r .. 256r+255, then the same up rows |
| experts.w1_scale | column | row major U8 [256, 512, 64] | E8M0 scale per 32 elements of each w1 row |
| experts.w2 | row | row major U8 [256, 2048, 128] | per expert the 2048 down_proj rows, each its 256 intermediate columns of this rank |
| experts.w2_scale | row | row major U8 [256, 2048, 8] | E8M0 scale per 32 elements of each w2 row |

Element 2i of a 32-element block is the low nibble of byte i (E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and
negatives); scale byte 0 means an all-zero block. Each block's scale is 2^e with e the smallest
exponent that keeps amax / 2^e <= 6, or e - 1 (the largest values clip to 6) when that gives a
smaller squared error; elements round to nearest, ties to even (src/io/mxfp4.h). The weights are
dequantized first (fp8 x block scale, fp32). `tests/pack_check.py --synthetic --experts-mxfp4`
re-derives every byte in numpy. Metadata `experts` is `"mxfp4"` (else `"fp8"`).

The runtime takes MXFP4 when a layer has `experts.w1` (moe_mxfp4 with `swiglu`: the gate and up
rows of the same columns in one work-group, act = bf16(silu(g) * u), the bf16 output with the gated
shared expert added, as moe_decode). A pack mixing both kinds is refused.

Result: rank file 11.25 GB instead of 19.00 GB (experts 8.36 instead of 16.11 GB; together with
`--dense-fp8`, which the numbers below use). On two B70s, Qwen4 against the FP8 experts:

| | FP8 experts | MXFP4 experts |
|---|---|---|
| NLL on the three texts en / zh / code | 1.926 / 1.264 / 0.882 | 1.916 / 1.261 / 0.877 |
| teacher-forced steps that differ from the BF16 oracle (of 127, en / zh / code) | 7 / 9 / 2 | 15 / 12 / 4 |
| plain decode | 137 tok/s | 153 tok/s |
| MTP 2 drafts, en / zh / code | 170 / 157 / 221 tok/s | 183 / 166 / 238 tok/s |
| prefill 1K / 8K | 6,063 / 6,011 tok/s | 6,776 / 6,439 tok/s |

The NLL does not move; next-token agreement with the BF16 reference drops by a few steps per 127.

## Decode weight reads per token

Bytes one rank reads per decode token (M = 1, main model; experts at 8 of 256 active, all four expert
tensors scaled by 8/256; embed_tokens one row; norms and conv weights included; the n-gram table is
read from host memory and not counted), from `crocinfer-pack --plan`:

| part | BF16 pack MB | dense-FP8 pack MB |
|---|---:|---:|
| gated deltanet (30 layers) | 1011.56 | 509.22 |
| full attention (10 layers) | 272.64 | 136.59 |
| QSA indexer | 26.22 | 13.14 |
| hyper-connections (81, replicated) | 686.05 | 349.05 |
| shared expert | 125.83 | 63.32 |
| router + shared-expert gate | 42.11 | 42.11 |
| routed experts (8 of 256) | 503.44 | 503.44 |
| PLE (device part) | 42.06 | 21.13 |
| lm_head (vocab half) | 508.56 | 254.78 |
| **total per token** | **3218.5** | **1892.8** |
| weight-read floor at 585 GB/s | 5.502 ms | 3.236 ms |
| floor without lm_head (MTP draft steps) | 4.632 ms | 2.800 ms |

MTP (one layer, 88.8 MB per draft step in either pack: it stays BF16 by default) is extra. The floor is
per rank; both ranks read in parallel, so it is also the per-token floor of the TP = 2 step (dense
FP8: ~309 tok/s if nothing but weight reads took time).

## File format (version 1)

All integers little-endian. Regions in file order:

```
[0, 4096)                  header (PackHeader, zero padded to 4 KiB)
[data_offset, +data_bytes) tensor data; every tensor starts on a 4096-byte boundary, zero padding between
[dir_offset, +dir_bytes)   tensor directory: n_tensors x 256-byte PackEntry, in data order
[meta_offset, +meta_bytes) UTF-8 JSON metadata
```

The directory and metadata come last so the writer can stream the data; `file_bytes` in the header
lets a reader detect a truncated file. The writer writes `<name>.partial`, fsyncs and renames.

**PackHeader** (112 bytes):

| offset | type | field | |
|---:|---|---|---|
| 0 | char[8] | magic | `B70PACK\0` |
| 8 | u32 | version | 1 |
| 12 | u32 | header_bytes | 4096 |
| 16 | i32 | rank | 0 .. world-1, or -1 for the host file |
| 20 | u32 | world | 2 (1: one-card packs, `--world 1`) |
| 24 | u32 | alignment | 4096 |
| 28 | u32 | entry_bytes | 256 |
| 32 | u64 | n_tensors | |
| 40 | u64 | data_offset | 4096 |
| 48 | u64 | data_bytes | |
| 56 | u64 | dir_offset | |
| 64 | u64 | dir_bytes | n_tensors * 256 |
| 72 | u64 | meta_offset | |
| 80 | u64 | meta_bytes | |
| 88 | u64 | file_bytes | |
| 96 | u32 | dir_crc32c | CRC-32C of the directory |
| 100 | u32 | meta_crc32c | CRC-32C of the metadata |
| 104 | u32 | data_crc_kind | 1 = every entry has the CRC-32C of its data |
| 108 | u32 | header_crc32c | CRC-32C of these 112 bytes with this field zero |

**PackEntry** (256 bytes):

| offset | type | field | |
|---:|---|---|---|
| 0 | char[160] | name | NUL terminated and padded |
| 160 | u8 | dtype | 1 F8_E4M3, 2 BF16, 3 F32, 4 I64 (5 F16, 6 I32, 7 U8 reserved) |
| 161 | u8 | layout | table above |
| 162 | u8 | split | 0 replicated, 1 column, 2 row, 3 host |
| 163 | u8 | ndim | 1 .. 4 |
| 164 | u32 | reserved | 0 |
| 168 | i64[4] | shape | unused dims 0 |
| 200 | u64 | offset | absolute, multiple of 4096 |
| 208 | u64 | nbytes | product(shape) * dtype size |
| 216 | u32 | crc32c | CRC-32C of the nbytes data bytes |
| 220 | u32 + u8[32] | reserved | 0 |

**Checksums**: CRC-32C (Castagnoli, reflected 0x82F63B78, init/xorout 0xFFFFFFFF;
`crc32c("123456789") = 0xE3069283`), SSE4.2 instruction with a table fallback (src/io/crc32c.h). Opening a
pack checks the header, directory and metadata CRCs and every entry's bounds, alignment and size;
`PackFile::verify_all()` / `crocinfer-pack --verify FILE...` re-checks every tensor's data CRC.

**Metadata** JSON: `format` ("b70pack"), `version`, `packer`, `model` (source directory name), `rank`,
`world`, `tensors`, `ple_layers`, `split` (a one-line description of the rules) and `config` (the source
config.json verbatim, so the runtime needs no other file for the dimensions).

## Tools and tests

```
scripts/run.sh "cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx && cmake --build build"
CROCINFER_DOCKER_ARGS="-v $MODEL:/model:ro" scripts/run.sh build/crocinfer-pack --model /model --plan       # dry run
CROCINFER_DOCKER_ARGS="-v $MODEL:/model:ro -v $OUT:/out" scripts/run.sh "build/crocinfer-pack --model /model --out /out && build/crocinfer-pack --verify /out/*.b70pack"
CROCINFER_DOCKER_ARGS="-v $MODEL:/model:ro -v $OUT8:/out" scripts/run.sh "build/crocinfer-pack --model /model --out /out --ranks 0,1 --dense-fp8"
tests/pack_check.py --synthetic                          # tiny random checkpoint, every tensor vs numpy
tests/pack_check.py --synthetic --dense-fp8              # same with --dense-fp8: FP8 bytes and scales vs torch
tests/pack_check.py --synthetic --experts-mxfp4          # same with --experts-mxfp4: MXFP4 experts vs numpy
tests/pack_check.py --real $MODEL --pack-dir $OUT        # spot check of the real packs vs numpy (either kind)
build/test_io                                            # JSON, CRC-32C, safetensors reader, e4m3 encoder
```

The packer refuses to write when any non-vision source tensor is not consumed by the plan, and checks
every source tensor's dtype and shape against config.json before touching data. `tests/pack_check.py`
re-implements the split rules independently in numpy; the synthetic run compares all 309 tensors of
the three files byte for byte (plus layout/split tags and CRCs).
