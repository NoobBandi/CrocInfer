# b70 pack format and the Qwen4-35B-A3B tensor-parallel split

`b70-pack` (src/tools/pack.cpp, rules in src/tools/pack_plan.cpp) turns the official
Qwen4-35B-A3B-FP8 safetensors checkpoint into three files:

| file | content | tensors | bytes |
|---|---|---:|---:|
| `qwen4-35b-a3b.rank0.b70pack` | everything card 0 needs (replicated + its half of every split tensor) | 1088 | 20.32 GB |
| `qwen4-35b-a3b.rank1.b70pack` | same for card 1 | 1088 | 20.32 GB |
| `qwen4-35b-a3b.host.b70pack` | PLE n-gram table (host memory) + its small buffers | 5 | 20.48 GB |

The runtime maps a file with `io::PackFile` (src/io/pack_reader.h) and uploads the tensors itself. No
conversion happens at load time: every tensor is already in the layout its kernel reads.

## Source inventory

64361 tensors, 60.16 GB in 33 shards (`b70-pack --model DIR --inventory` lists every tensor;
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

From `b70-pack --plan` (tensor bytes; file sizes add < 1 MB of 4 KiB padding and directory):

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

## Layouts

`Layout` tags (src/io/pack_format.h); kernels assert them through `PackFile::get(name, layout, dtype)`:

| tag | value | meaning | consumer |
|---|---:|---|---|
| `row_major` | 0 | source orientation, C order | norms, conv weights, embeddings, buffers, the n-gram table |
| `kn` | 1 | nn.Linear weight transposed: W[K, N] row major, y = x @ W | gemv_small (`Desc::w` is [K, N] fp8; the BF16 KN weights of this checkpoint need a bf16 variant or the FP8 conversion option) |
| `kn_block_scale` | 2 | F32 [K/128, N/128] scales of an FP8 KN weight | gemv_small `Desc::scale` (unused: no FP8 dense weights yet) |
| `ekn` | 3 | expert stack [E, K, N] row major | moe_decode `w13` [E, K, N2], `w2` [E, N2/2, H] |
| `ekn_block_scale` | 4 | F32 [E, K/128, N/128] | moe_decode `s13`, `s2` |

FP8 bytes are the source e4m3fn bytes unchanged. Scales are the checkpoint's `weight_scale_inv` values
unchanged, i.e. the dequantisation multipliers (w = fp8 * scale); the kernels' 2^-8 decode trick
multiplies by 256 internally. BF16 stays BF16 (an FP8 conversion of the dense projections can come
later as an option, with `kn_block_scale` tensors next to the weights).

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
| 20 | u32 | world | 2 |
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
`PackFile::verify_all()` / `b70-pack --verify FILE...` re-checks every tensor's data CRC.

**Metadata** JSON: `format` ("b70pack"), `version`, `packer`, `model` (source directory name), `rank`,
`world`, `tensors`, `ple_layers`, `split` (a one-line description of the rules) and `config` (the source
config.json verbatim, so the runtime needs no other file for the dimensions).

## Tools and tests

```
scripts/run.sh "cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx && cmake --build build"
B70_DOCKER_ARGS="-v $MODEL:/model:ro" scripts/run.sh build/b70-pack --model /model --plan       # dry run
B70_DOCKER_ARGS="-v $MODEL:/model:ro -v $OUT:/out" scripts/run.sh "build/b70-pack --model /model --out /out && build/b70-pack --verify /out/*.b70pack"
tests/pack_check.py --synthetic                          # tiny random checkpoint, every tensor vs numpy
tests/pack_check.py --real $MODEL --pack-dir $OUT        # spot check of the real packs vs numpy
build/test_io                                            # JSON, CRC-32C, safetensors reader
```

The packer refuses to write when any non-vision source tensor is not consumed by the plan, and checks
every source tensor's dtype and shape against config.json before touching data. `tests/pack_check.py`
re-implements the split rules independently in numpy; the synthetic run compares all 309 tensors of
the three files byte for byte (plus layout/split tags and CRCs).
