# NemoChonk-Nano-95B-A7B-Preview: architecture for the engine

This document specifies Mistral 5 Nano (checkpoint `NemoChonk-Nano-95B-A7B-Preview`, text
model, MTP head and vision encoder) precisely enough to write kernels
without reading vLLM. The source of truth was Mistral's vLLM implementation
(`vllm/models/mistral/mistral_large5/nvidia/`: `model.py`, `gdp.py`, `sparse_mqa*.py`,
`indexer.py`, `moe.py`, `mlp.py`, `wide_residual.py`, `mtp.py`, plus
`transformers_utils/configs/mistral.py` and `common/layer_pattern.py`). Every formula is
implemented, op for op, in `ref/nano/nano_ref.py` (the vision encoder in
`ref/nano/vision_ref.py`, from vLLM's `pixtral.py`). The checks of the text reference are in
section 14; the vision encoder is section 15.

Notation:
- `D = 3072` is the model width.
- `x[t]` is row `t` (position `t`).
- All products are `y = x @ W.T`, with `W` stored `[out, in]` row-major as in the checkpoint.
- `sigmoid`, `softplus`, `silu` and `exp` are the usual functions.
- `RMSNorm_w(x) = x * rsqrt(mean(x^2) + eps) * w`, with eps `1e-5` unless noted.
- No norm in the model has a `+1` offset on its weight.

## 1. Shape of the network

`params.json` (relevant keys):

- `dim` 3072
- `n_layers` 72: these are **sublayers**, see below
- `n_heads` 16, `n_kv_heads` 1, `head_dim` 256
- `hidden_dim` 12288
- `vocab_size` 262144
- `norm_eps` 1e-5
- `nope: "nope"`: no positional encoding anywhere. `rope_theta` is present but unused.
- `tied_embeddings` false
- `ffn_type` squared_relu, `squared_relu_tanh_clamp_scale` 16
- `unemb_logits_in_fp32` true
- `max_position_embeddings` 1048576

`hybrid_layer_pattern` has 72 characters, one per sublayer:

```
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

The characters are:
- `M`: Gated DeltaProduct (GDP) mixer.
- `*`: sparse MQA mixer with DSA indexer.
- `E`: latent MoE FFN.
- `-`: dense FFN.

A **block** is a mixer followed by at most one FFN sublayer (`blocks_of_sublayers`). That
gives 40 blocks (`.` = no FFN):

```
block  0-3 : M-  M-  M.  *E          (blocks 0, 1 dense FFN; 2 no FFN; 3 attention + MoE)
block  4-7 : ME  ME  M.  *E
...
           : M-  M-                  (blocks 38, 39)
compact    : M-M-M.*EMEMEM.*EMEMEMEM.*EMEMEMEM.*EMEMEMEM.*EMEMEMEM.*EMEMEMEM.*EMEMEM.*EMEM-M-
```

- 32 GDP blocks and 8 attention blocks; the attention blocks are 3, 7, 12, 17, 22, 27, 32 and 36.
- 28 MoE blocks.
- 4 dense-FFN blocks: 0, 1, 38 and 39.
- 8 blocks without an FFN: 2, 6, 11, 16, 21, 26, 31 and 35.
  - Each of these directly precedes an attention block.
  - The attention block itself always has a MoE FFN.

**Checkpoint naming** (`layer_naming_convention: megatron`). Tensors are named
`layers.<sublayer>.*`, where the sublayer index runs 0..71 over the pattern. The rules are:

- A mixer sublayer holds its `attention.*`, `attention_connection.*` and `attention_norm`.
- A dense FFN sublayer (`-`) holds `ffn.ffn.w1/w2`, `ffn_connection.*` and `ffn_norm`.
- **A MoE sublayer (`E`) holds nothing.** All of the MoE block's FFN tensors live under the
  *mixer's* sublayer index. That includes `gate`, `router_biases`, `experts.*`,
  `shared_experts.*`, `routed_expert_*`, `shortcut_moe_*`, `ffn_connection.*` and `ffn_norm`.
  - Example: block 3 = sublayers 5 (`*`) and 6 (`E`), and every tensor of it is `layers.5.*`.
  - Resolve a block's tensor by trying its sublayers in order.
- Sublayers 6, 8, 10, ... (every `E`) do not appear in the checkpoint at all.

Each of the 8 attention sublayers has its own indexer. `dsa.sharing` is `full` exactly at
the `*` sublayers and `off` elsewhere, and no layer reuses another's top-k.

## 2. Tensors

Everything below is BF16 unless marked.

- `qs`: an F32 `qscale_weight` stored next to the weight (see 2.2). Its shape is
  `[out, in/32]`.
- `MXFP4`: packed MXFP4 (see 2.1).

### Global

| tensor | shape | notes |
|---|---|---|
| `tok_embeddings.weight` | [262144, 3072] | also the MTP embedding (shared) |
| `norm.weight` | [3072] | final RMSNorm |
| `output.weight` | [262144, 3072] | lm_head; also the MTP lm_head (shared); BF16 even in the served model |
| `wide_residual_readout.read_logit` | [3] | final read of the 3 streams |

### Every block (`L` = its mixer sublayer)

| tensor | shape |
|---|---|
| `layers.L.attention_connection.reader.read_logit` | [3] |
| `layers.L.attention_connection.writer.write_logit` | [3] |
| `layers.L.attention_connection.writer.discount.retention_logit` | [3] |
| `layers.L.attention_norm.weight` | [3072] |
| `ffn_connection.reader.read_logit`, `ffn_connection.writer.write_logit`, `ffn_connection.writer.discount.retention_logit`, `ffn_norm.weight` | [3],[3],[3],[3072] (blocks with an FFN; under the FFN sublayer for dense, the mixer sublayer for MoE) |

### GDP mixer (`layers.L.attention.*`, 32 blocks)

| tensor | shape | layout |
|---|---|---|
| `wq.weight` | [3072, 3072] | out = head(24) x 128 |
| `wk.weight` | [9216, 3072] | out = head(24) x householder(3) x 128 |
| `wv.weight` | [4608, 3072] | out = head(24) x householder(3) x 64 |
| `wo_gate.weight` | [1536, 3072] | out = head(24) x 64 |
| `w_decay.weight` | [24, 3072] | per head |
| `w_beta.weight` | [72, 3072] | out = head(24) x householder(3) |
| `q_conv1d.weight` / `k_conv1d.weight` / `v_conv1d.weight` | [3072,4] / [9216,4] / [4608,4] | depthwise taps, oldest first; no bias |
| `decay.A_log`, `decay.dt_bias` | [24] | |
| `o_norm.weight` | [1536] | |
| `wo.weight` | [3072, 1536] | |

None of these has a `qscale_weight`: in the served model the GDP linears stay BF16.

### Sparse MQA mixer (`layers.L.attention.*`, 8 blocks)

| tensor | shape | notes |
|---|---|---|
| `wq.weight` + qs | [4096, 3072] + [4096, 96] | 16 heads x 256 |
| `wk.weight` + qs | [256, 3072] + [256, 96] | 1 KV head |
| `wv.weight` + qs | [256, 3072] + [256, 96] | |
| `wo.weight` + qs | [3072, 4096] + [3072, 128] | |
| `indexer.q_input_norm.weight`, `.bias` | [3072], [3072] | LayerNorm |
| `indexer.wq_b.weight` + qs | [512, 3072] + [512, 96] | 4 heads x 128 |
| `indexer.wk.weight` | [128, 3072] | |
| `indexer.k_norm.weight`, `.bias` | [128], [128] | LayerNorm |
| `indexer.weights_proj.weight` | [4, 3072] | |

There are no q/k norms, no biases on the projections and no attention sinks.

### MoE FFN (under the mixer sublayer `L`, 28 blocks)

| tensor | shape | notes |
|---|---|---|
| `shortcut_moe_reader.read_logit` | [3] | |
| `shortcut_moe_pre_norm.weight` | [3072] | |
| `gate.weight` | [512, 3072] | router; computed in fp32 |
| `router_biases` | [512] F32 | load-balancing bias, score space |
| `routed_expert_down_proj.weight` | [768, 3072] | latent down; BF16 when served |
| `experts.<e>.w1.weight` | [4096, 384] U8 | MXFP4, e = 0..511 |
| `experts.<e>.w1.weight_scale` | [4096, 24] U8 | E8M0 |
| `experts.<e>.w2.weight` | [768, 2048] U8 | MXFP4 |
| `experts.<e>.w2.weight_scale` | [768, 128] U8 | E8M0 |
| `routed_expert_norm.weight` | [768] | RMSNorm on the latent sum |
| `routed_expert_up_proj.weight` | [3072, 768] | latent up; BF16 when served |
| `shared_experts.w1.weight` + qs | [4096, 3072] + [4096, 96] | |
| `shared_experts.w2.weight` + qs | [3072, 4096] + [3072, 128] | |

### Dense FFN (`layers.<ffn sublayer>.ffn.ffn.*`, blocks 0, 1, 38, 39)

| tensor | shape |
|---|---|
| `w1.weight` + qs | [12288, 3072] + [12288, 96] |
| `w2.weight` + qs | [3072, 12288] + [3072, 384] |

### MTP head

| tensor | shape | notes |
|---|---|---|
| `mtp_norm_e.weight`, `mtp_norm_h.weight` | [3072] | |
| `mtp_linear.weight` + qs | [3072, 6144] + [3072, 192] | input = cat(normed embedding, normed hidden) |
| `mtp_layers.0.attention_norm.weight` | [3072] | |
| `mtp_layers.0.attention.{wq,wk,wv,wo}` + qs, `mtp_layers.0.attention.indexer.*` | as sparse MQA | the MTP's own attention and indexer |
| `mtp_layers.0.ffn_norm.weight`, `shortcut_moe_pre_norm.weight`, `gate`, `router_biases`, `routed_expert_*`, `experts.*`, `shared_experts.*` | as MoE | the MTP's own MoE (512 experts) |
| `mtp_norm.weight` | [3072] | output norm |

There are no connection logits: the MTP layer has a single residual stream.

### 2.1 MXFP4 routed experts

- For a weight `[N, K]`, the packed tensor is U8 `[N, K/2]`. Byte `b` holds element `2i` in
  its **low nibble** and element `2i+1` in its high nibble.
- Each nibble is E2M1: bit 3 is the sign, and the magnitude LUT is
  `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`.
- The scale is U8 `[N, K/32]`, E8M0: `2^(s - 127)` for 32 consecutive elements of a row.
  Observed range of `s`: 78..122.
- Value = `E2M1(nibble) * 2^(s - 127)`. This is vLLM's `dequantize_mxfp4_e8m0`.
  The reference does it with a 256-entry byte -> (even, odd) LUT and is bit exact with it.
- Experts have no gate: `w1` is `[4096, 768]` and `w2` is `[768, 4096]`, both logical.
- Size of one expert: 1,671,168 B for w1 + its scale, the same for w2, so 3.34 MB in total.
  At 10 experts per token and 28 layers, the routed experts read about 0.94 GB per token,
  before cross-token reuse.

### 2.2 `qscale_weight` and the MXFP8 trunk

`params.json` declares the MXFP8 OCP scheme in its `quantization` block:

- weights and activations e4m3;
- 1 x 32 blocks along the input dim;
- `use_ue8m0_for_qscales`;
- dynamic activations.

Every BF16 matrix with a `qscale_weight` is served in MXFP8. These are:
- the attention wq/wk/wv/wo;
- the indexer wq_b;
- the shared expert w1/w2;
- the dense FFN w1/w2;
- `mtp_linear`.

Facts about these weights:

- `qscale_weight` is F32 `[out, in/32]`. Every value is an exact power of two (checked over
  a whole tensor), equal to `2^ceil(log2(amax_block / 448))`, so `amax/scale <= 448`.
- **The stored BF16 values are not on the e4m3 grid of that scale.** Only about 6 % of the
  elements are exactly representable, and the largest error is 16 e4m3 units. The checkpoint
  is the trainer's BF16 master copy plus the scales its fake-quant used.
- vLLM (`quantize_weight_to_mxfp8` in `model.py`) quantizes at load time:
  `q = e4m3_rne(clamp(w / scale, -448, 448))`, and serves `q` with the scale as E8M0.
  The relative change versus the raw BF16 is up to about 3 % per element.
- **The engine must quantize the same way.** Use the stored scale; do not recompute it.
  The result is then bit-identical to what vLLM serves. The reference applies the same
  quantize-dequantize by default (`--weights fp8`); `--weights bf16` uses the raw values.

What stays BF16 in the served model (`fp8_scales.py`; anything without a `qscale_weight`):
- all GDP linears (wq/wk/wv/wo_gate/w_decay/w_beta/wo) and the conv;
- the router `gate`;
- the indexer `wk` and `weights_proj`;
- `routed_expert_down_proj` / `up_proj`;
- `output` and `tok_embeddings`.

### 2.3 Activation quantization in the served model (CUDA)

These are quantization points of the official serving path. The reference reproduces them
only with `--emulate-fp8`.

- **MXFP8 linears.** The input is quantized dynamically to MXFP8 per token and per 32
  elements:
  - `e = exponent(amax / 448)`, rounded **up** to the next power of two (RNE on the
    mantissa is not used for the scale);
  - values are `e4m3_rne(x / 2^e)`.

  This is fused into the residual read / norm kernel (`wide_residual._rms_norm_store`).
- **Routed experts.** They run MXFP4 weights x MXFP8 activations: the latent
  (`routed_expert_down_proj` output) is quantized before w1, and the w1 activation before w2
  (`MistralMxfp4Mxfp8BF16MoEMethod`).
- **Activation function.** `clamped_relu2` rounds the tanh clamp to the activation dtype
  (BF16) before the ReLU²: `relu(bf16(16 * tanh(h / 16)))^2`. The reference does this in
  fp32.
- **Trunk dtype.** The trunk is BF16 everywhere else: the residual streams, the block
  outputs and the projections. The reference is fp32 end to end.

## 3. Embedding and the wide residual

The model keeps **3 residual streams** `S[s]`, s = 0..2, each `[T, 3072]`.
They are not concatenated with a width multiplier: `wide_embedding: false`.

```
S[0] = S[1] = S[2] = tok_embeddings[ids]                    (no scaling)
```

A **read** with a reader logit `r[3]` and a norm weight `w`:

```
read(S) = RMSNorm_w( sum_s sigmoid(r[s]) * S[s] )      # the sigmoid factors are NOT normalised
```

A **write** of an update `u` with `write_logit a[3]` and `retention_logit b[3]`:

```
write[s]     = 2 * sigmoid(a[s])
retention[s] = 1 - 0.1 * sigmoid(-b[s])                 # max_forget = 0.1, so retention in [0.9, 1]
S[s] = S[s] * retention[s] + u * write[s]               # every stream, the same u
```

The torch fallback (`WideResidualConnection.write` / `WideResidualReadout.read`) and the
Triton kernel (an `fma` per element) compute the same thing. Example values from block 0:
- write_logit `[-4.66, -19.4, -3.42]`, so stream 1 practically never receives the GDP output;
- retention_logit `[-5.31, -5.75, -0.93]`.

## 4. One block, in order

```
x_mix = read(S; attention_connection.reader.read_logit, attention_norm)
if block.ffn == MoE:                        # shortcut_moe_pos1: read at block start
    x_sc = read(S; shortcut_moe_reader.read_logit, shortcut_moe_pre_norm)
y = GDP(x_mix) or SparseMQA(x_mix)
S = write(S, y; attention_connection.writer)
if block.ffn != none:
    x_ffn = read(S; ffn_connection.reader.read_logit, ffn_norm)
    u = DenseFFN(x_ffn)                                  if dense
    u = RoutedLatentMoE(x_sc) + SharedExpert(x_ffn)      if MoE
    S = write(S, u; ffn_connection.writer)
```

"Shortcut MoE, pos1" means two things. The router and the routed experts see the streams
*before* this block's mixer, through their own reader and norm. Only the shared expert sees
the post-mixer streams. As a consequence, the routed MoE of a block can run concurrently
with its mixer.

After the last block:

```
h      = RMSNorm_norm( sum_s sigmoid(readout[s]) * S[s] )        # wide_residual_readout
logits = h @ output.T          (in fp32)
```

`h` is also the hidden state that feeds the MTP head.

## 5. GDP mixer (Gated DeltaProduct, 3 Householder steps)

Constants:
- H = 24 heads, dk = 128, dv = 64, n = 3 Householder steps;
- conv width 4;
- the state per head is `S_h` `[dv, dk]`, fp32 (vLLM layout `[H, 64, 128]`).

```
qkv   = x @ [wq; wk; wv].T                       # [T, 16896] = 3072 + 9216 + 4608
gate  = x @ wo_gate.T                            # [T, 1536]
a     = x @ w_decay.T                            # [T, 24]
bl    = x @ w_beta.T                             # [T, 72]   (head-major, then step)
```

All four projections read the same `x` (the attention_norm read).

**Causal depthwise conv + SiLU** runs over the 16896 mixed channels. The taps are the
concatenation `[q_conv1d; k_conv1d; v_conv1d]`, `[16896, 4]`, with no bias:

```
c[t, ch] = silu( sum_{j=0..3} w[ch, j] * qkv[t - 3 + j, ch] )   # rows before position 0 are 0
```

The conv state is the last 3 pre-conv rows (oldest first). Decode computes one output from
`[state; new row]` and shifts the state.

Split the conv output:
- `q = c[:, :3072]` as `[24, 128]`;
- `k = c[:, 3072:12288]` as `[24, 3, 128]`;
- `v = c[:, 12288:]` as `[24, 3, 64]`.

Then:

```
q   = q / sqrt(sum(q^2) + 1e-6) * 128^-0.5            # per head (FLA in-kernel l2norm, eps inside the sqrt)
k_j = k_j / sqrt(sum(k_j^2) + 1e-6)                   # per head and step
g   = -exp(A_log) * softplus(a + dt_bias)             # [T, 24] log decay, fp32; no lower bound
b_j = sigmoid(bl[:, h*3 + j])                         # fp32
```

**Recurrence per token** (`_expand_householder_updates`: token t is the 3 delta-rule steps
3t, 3t+1 and 3t+2; the decay goes on the first step and the query on the last):

```
S_h = exp(g_h) * S_h
for j in 0, 1, 2:
    S_h = S_h + b_hj * (v_hj - S_h k_hj) k_hj^T        # S_h k: [64]; outer product [64, 128]
o_h = S_h q_h                                          # [64]
```

The reference prefill runs the same thing in chunked WY/UT form over the 3T expanded steps
(chunk 64; formula in `gdp_chunked`). It matches the token recurrence to about 4e-7 relative.

**Output.** This is RMSNormGated with group 64 and `norm_before_gate=False`, eps 1e-5:

```
z_h = o_h * silu(gate_h)                               # gate first
y_h = z_h * rsqrt(mean(z_h^2) + 1e-5)                  # per head (group of 64)
y   = concat_h(y_h) * o_norm.weight                    # [1536]
out = y @ wo.T                                         # [3072]
```

## 6. Sparse MQA with the DSA indexer (8 blocks)

```
q = (x @ wq.T).view(16, 256);   k = x @ wk.T  [256];   v = x @ wv.T  [256]     # NoPE
```

K and V of every position are cached. Scale `1/16 = 256^-0.5`.

**Indexer (lightning indexer).** It also reads `x`, the attention_norm output:

```
qi = LayerNorm(x; q_input_norm.weight, .bias, eps 1e-6) @ wq_b.T  -> [4, 128]
ki = LayerNorm(x @ indexer.wk.T; k_norm.weight, .bias, eps 1e-6)   [128]   (cached per position)
wi = (x @ weights_proj.T) * 128^-0.5 * 4^-0.5                       [4]
score[t, s] = sum_h wi[t, h] * relu(qi[t, h] . ki[s])      for s <= t (causal, self included)
```

**Selection and attention:**

```
I(t) = the 2048 positions s <= t with the largest score[t, s]   (all of 0..t when t < 2048)
p    = softmax_{s in I(t)}( q_h[t] . k[s] / 16 )                 # plain softmax per head, no sink
o_h  = sum_{s in I(t)} p_s v[s];   out = concat_h(o_h) @ wo.T    # [4096] -> [3072]
```

The causal rule for positions below 2048:
- For t < 2048 every earlier position and the position itself are selected. Attention is then
  ordinary dense causal attention, and the indexer has no effect on the output.
- It still has to run, because its key cache `ki` is needed later.
- The set is what matters. The order of `I(t)` does not change the result.

**Ties.** Because of the ReLU, many scores are exactly 0: with random inputs, 31 of 40 rows
had some. When fewer than 2048 visible positions have a positive score, the 2048th place is a
tie among zeros. vLLM leaves this to its kernels:
- the torch debug path uses `torch.topk`;
- the CUDA path uses a radix top-k.

Neither defines an order. The reference breaks ties toward the **lower position** (stable
sort) in both its prefill and decode paths. The engine should do the same, so that it can be
compared with the dumps.

On real data the weights `wi` are often negative, so most scores are negative rather than 0.
On the 3739-token prompt, the last row of block 22 had 761 exact zeros, but none at the
boundary. The boundary gaps there were 1e-4 to 1e-6 (see section 13, point 9).

**FP8 in the served model** (`dsa.fp8_indexer`, `fp8_kv_cache`):

- **KV cache.** `kv_cache_dtype = fp8_ds_mla`. One 528-byte row per token:
  `[K e4m3 x256 | V e4m3 x256 | 4 x fp32 scales]`.
  - There is one scale per 128 values (K0, K1, V0, V1).
  - Each scale is `2^ceil(log2(amax / 448))`, with an amax floor.
  - Attention reads the dequantized values.
- **Indexer keys.** 128 x e4m3 plus one fp32 scale per token, computed the same way.
- **Indexer queries.** Quantized per head (128 values) with the same rule. Their scale is
  folded into `wi`:

  ```
  score = sum_h (wi_h * sq_h) * relu(sk * (q8_h . k8))
  ```

  This matches `fp8_mqa_logits_torch`; the reference matches it exactly when the product is
  kept in fp32.
- **MTP attention.** `mtp.dsa.fp8_kv_cache` is false, so the MTP keeps a BF16 KV cache. Its
  indexer is still fp8.

## 7. Latent MoE and the shared expert

Inputs:
- `x_sc` is the shortcut read (taken before the mixer);
- `x_ffn` is the post-mixer ffn read.

```
logits = x_sc @ gate.T                       # [512], fp32 (vLLM computes the router in fp32)
s      = sigmoid(logits)
key    = s + router_biases                   # bias in SCORE space (router_bias_space: score)
E      = top-10 indices of key               # bias affects only the choice
w_e    = s_e / sum_{e in E} s_e * 3.16       # NORMALIZED_SIGMOID renorm on unbiased scores, routed_scale 3.16
lat    = x_sc @ routed_expert_down_proj.T    # [768]
r      = sum_{e in E} w_e * ( act(lat @ W1_e.T) @ W2_e.T )        # W1_e [4096, 768], W2_e [768, 4096]
routed = RMSNorm_{routed_expert_norm}(r) @ routed_expert_up_proj.T # eps 1e-5, [768] -> [3072]
shared = act(x_ffn @ shared_experts.w1.T) @ shared_experts.w2.T   # [3072] -> [4096] -> [3072]
u      = routed + shared
act(h) = relu(16 * tanh(h / 16))^2           # clamped ReLU^2, no gate
```

Routing details:
- There is one expert group, so no group-limited routing.
- Ties in the top-10 are not specified; torch.topk is used.
- The weights are not multiplied by anything else.
- The routed scale is applied after the experts, before `routed_expert_norm`. Because of
  that RMSNorm, the scale only matters through the norm's epsilon.

## 8. Dense FFN (blocks 0, 1, 38, 39)

```
u = act(x_ffn @ w1.T) @ w2.T          # [3072] -> [12288] -> [3072], act as above
```

## 9. MTP head (1 layer, applied 3 times)

`mtp.depth = 3` with one layer, `norm_strategy: megatron` and `target_activation_layers: -1`
(the target's last hidden). The same weights are used at every depth. The embedding and the
lm_head are the target's own `tok_embeddings` and `output`.

One application, with an input token id `x` and a hidden `h` (both `[3072]`):

```
e   = RMSNorm_{mtp_norm_e}(embed(x));   hh = RMSNorm_{mtp_norm_h}(h)
z   = cat(e, hh) @ mtp_linear.T                         # [6144] -> [3072]
a   = SparseMQA_mtp(RMSNorm_{attention_norm}(z))        # own KV + indexer cache, top-2048
r   = z + a
f   = RMSNorm_{ffn_norm}(r)
sc  = RMSNorm_{shortcut_moe_pre_norm}(z)                # shortcut: router/latent read the layer INPUT z
m   = RoutedLatentMoE(sc) + SharedExpert(f)
out = RMSNorm_{mtp_norm}(m + r)                         # draft hidden
logits = out @ output.T                                 # draft = argmax
```

The chain at target position t has these inputs:
- `h_t` is the target's final normed hidden at t;
- `x_{t+1}` is the token the target produced from `h_t`, i.e. the token at t+1.

| depth | MTP position | input token | input hidden | predicts |
|---|---|---|---|---|
| 1 | t | x_{t+1} | target h_t | x_{t+2} |
| 2 | t+1 | draft 1 | MTP `out` of depth 1 | x_{t+3} |
| 3 | t+2 | draft 2 | MTP `out` of depth 2 | x_{t+4} |

Details:
- Depth k > 1 feeds the MTP's own output hidden, as in vLLM's speculator. It does not feed a
  target hidden.
- The MTP attention has its own KV cache, indexed by position. For every position i up to t
  it holds the teacher-forced entry of `(embed(x_{i+1}), h_i)`.
- Depths 2 and 3 append speculative rows at t+1 and t+2. These rows are discarded and
  rewritten with teacher-forced entries once the target has verified those positions.
- So the MTP KV for position i can only be written after the target has produced `x_{i+1}`
  and `h_i`, one step behind the target.

## 10. Decode state and bytes per token

| component | per layer | layers | notes |
|---|---|---|---|
| GDP recurrent state | 24 x 64 x 128 fp32 = 786,432 B | 32 | fixed per sequence |
| GDP conv state | 3 x 16896 = 50,688 values; 101,376 B in BF16 (vLLM: model dtype), 202,752 B in fp32 | 32 | fixed per sequence; vLLM keeps 3 + num_speculative rows |
| MQA K+V | 528 B/token fp8 (served), 1024 B/token BF16 | 8 | grows |
| indexer keys | 132 B/token (128 e4m3 + fp32 scale) | 8 (+1 MTP) | grows |
| MTP K+V | 1024 B/token BF16 | 1 | grows |

Fixed per sequence: 32 x (786,432 + 101,376) = 28.4 MB with a BF16 conv state.

Growing:
- target 8 x (528 + 132) = 5,280 B/token;
- MTP 1,156 B/token;
- together 6,436 B/token, i.e. 1.69 GB at 256K tokens.

The residual stream is 3 x 3072 per token (a transient, not state).

## 11. Prefill versus decode

The math is identical; only the schedule differs. The reference implements each pair as
separate code and checks their agreement.

- **GDP core.**
  - Prefill runs the chunked form, starting from the incoming state, so a chunked prefill
    continues correctly.
  - Decode runs the 3-step recurrence.
  - The conv either reads the whole window, with the carried 3-row state in front, or updates
    from the state alone.
- **Sparse MQA.**
  - Prefill computes the full `[T, P]` indexer score matrix with a causal mask, takes the
    per-row top-2048 and runs a masked softmax.
  - Decode scores one row against the whole key cache and gathers the selected K/V.
  - The K/V and indexer-key rows of the chunk are appended *before* attention, so a position
    can select itself.
- **Logits.** Prefill only needs the last row.
- **MTP.** At the end of a prefill, the MTP runs teacher-forced over all prompt positions.
  This fills its cache and gives depth 1 at the last position. Depths 2 and 3 then run as
  single-token decodes.
- **No position-dependent term.** There is no RoPE or position encoding at all, so a position
  only matters through causality and the 2048 window of the indexer.

## 12. Tokenizer and chat format

The tokenizer is `tekken.json`, read through mistral_common (`InstructTokenizerV15`):
- vocabulary 262144, of which the first 1000 ids are special;
- `<s>` = 1, `</s>` = 2;
- `[INST]` 3, `[/INST]` 4;
- `[SYSTEM_PROMPT]` 17, `[/SYSTEM_PROMPT]` 18;
- `[THINK]` 34, `[/THINK]` 35;
- `[MODEL_SETTINGS]` 36, `[/MODEL_SETTINGS]` 37.

A system plus user request renders as:

```
<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]{user}[/INST]
```

The reasoning-effort switch is the JSON inside MODEL_SETTINGS, one of low / high / max
(default high). Only that one token differs: low = 2358, high = 34037, max = 5332.

The model answers with `[THINK]...[/THINK]` followed by the answer and `</s>`. It reasons
even at "low".

## 13. Points where the official code was ambiguous, and the choices made

1. **The checkpoint trunk is BF16 but the model is served as MXFP8.**
   - The reference quantizes the qscale'd weights with the stored scales by default; this is
     bit exact against `quantize_weight_to_mxfp8`.
   - Activations, KV and indexer stay fp32 unless `--emulate-fp8` is given.
   - The resulting logit differences are listed in section 14.
2. **MoE tensors sit under the mixer's sublayer**, and `E` sublayers are empty. This is
   resolved by block, as in `_map_ml5_layer_subname`.
3. **Indexer ties at the top-k boundary** are unspecified in vLLM. The reference breaks them
   toward the lower position (section 6).
4. **MTP depth > 1 hidden.** The vLLM speculator feeds the drafter's own output hidden
   (`target_dependent_ar/speculator.py`). The reference does the same.
5. **MTP KV of speculative positions.** The reference rewrites these rows with the
   teacher-forced entry once the target has verified the position (section 9). This follows
   the drafter flow of vLLM, where each draft pass first runs the newly accepted positions
   with target hiddens. A kernel that keeps the speculative rows would see different context
   at later positions.
6. **clamped_relu2** rounds its clamp to the activation dtype in vLLM. The reference keeps
   fp32; the difference is about 0.7 % relative on the activation (`check_modules.py`).
7. **Indexer amax floor.** The fp8 KV and indexer writers clamp amax from below
   (`k_amax_floor`). The reference has no floor. This only matters for all-zero rows.
8. **The final hidden fed to the MTP** is the normed readout (the lm_head input), per
   `target_activation_layers: -1`.

9. **Discrete near-ties decide long-context agreement.** This is not an ambiguity of the
   code but a property of the model that any comparison must allow for.
   - **Router.** The gap between the 10th and 11th router keys is often only 1e-6 to 1e-7.
     On a 2200-token prompt the smallest gap per layer was 2e-7 to 8e-6.
   - **Indexer.** The gaps between the 2048th and 2049th indexer scores are about 1e-4 to
     1e-6.
   - **Effect.** fp32 rounding differences, from batch shapes alone, flip a few of these
     choices. A flipped expert changes that row by about 1e-3 relative, and attention carries
     the change on to later rows.
   - **Which rows suffer.** It is largest at user-turn positions. The model was not trained to
     predict the user's text: the next-token entropy there is about 5 nats, and greedy
     "predictions" are often `[THINK]`. On assistant positions, all paths and numerics agree
     closely (section 14).
   - **For the engine.** Compare routes and selections as sets, accept flips whose gap is
     below about 1e-5, and judge logits on assistant positions.

## 14. Reference results (`ref/nano`)

Every run is CPU only, with torch 2.15 and mistral_common 1.13 (the versions
`ref/requirements.txt` pins), 12 threads, fp32 compute and MXFP8-dequantized weights. The
prompts use system "You are a helpful assistant." and reasoning effort low.

### Unit cross-checks

`check_modules.py` compares the reference against the plain-torch functions of the official
code, copied verbatim, on real weights:

| check | result |
|---|---|
| MXFP4 expert dequant vs `dequantize_mxfp4_e8m0` (w1 and w2) | bit exact |
| MXFP8 weight quantization vs `quantize_weight_to_mxfp8` | bit exact; all qscales are powers of two; up to 3.1 % relative change vs the raw BF16 |
| GDP mixer (36-token chunked prefill + 4 recurrent decode steps) vs official `causal_conv1d_ref` / `causal_conv1d_update_ref`, the GDP test recurrence `_step`, `RMSNormGated.forward_static` | 7.4e-7 relative (output), 3.9e-7 (final state), 8.7e-7 (conv state) |
| GDP recurrent path over 40 tokens vs the same | 2.5e-7 |
| GDP chunked vs float64 recurrence on real activations of a 1700-token prompt (blocks 0, 15, 30, 31, 34) | 3.9e-7 to 1.4e-6 (the fp32 recurrence: 5.6e-7 to 5.9e-6) |
| Router vs `sigmoid_bias_routing` (torch path) | identical ids, weights to 0.0 |
| Latent MoE routed sum vs a per-token loop over the official dequant and `clamped_relu2` | 1.4e-7 |
| `clamped_relu2` fp32 | exact; the official bf16 rounding point changes it by 0.7 % |
| Wide residual write / read vs `WideResidualConnection.write` / `WideResidualReadout.read` | 5.7e-8 / exact |
| FP8 indexer scores vs `fp8_mqa_logits_torch` | exact when the q.k product is kept in fp32 (2.2e-3 when it is rounded to bf16, as that torch path does); same causal mask |
| Sparse MQA, top-k 8: dense-mask path vs gather path | 3.4e-7; identical selections (2 rows had boundary ties) |

What could not be checked here:
- The Triton / CUDA kernels: FLA / cuDNN GDP prefill, FlashInfer decode, the fused
  wide-residual + MXFP8 quant kernel, the CuTe MXFP4 x MXFP8 experts, the DSA top-k kernel
  and FlashMLA sparse attention. They need a CUDA GPU.
- An end-to-end comparison with vLLM's own outputs.

### Prefill, chunked prefill and decode (`--mode check`)

The sequence is the en prompt plus its first 24 generated tokens, 57 tokens in all. Each path
is compared with one one-shot prefill:

| path | logits max abs (rel) | argmax | final hidden rel | GDP state max abs | KV max abs |
|---|---|---|---|---|---|
| chunked prefill (19 / 7 / 31 tokens) | 5.1e-5 (1.5e-6) | 57/57 | 4.9e-6 | 7.6e-6 | 6.3e-6 |
| prompt prefill + 24 decode steps | 1.0e-4 (3.0e-6) | 57/57 | 1.1e-5 | 7.6e-6 | 7.0e-6 |
| pure step-by-step decode (57 steps) | 9.1e-5 (2.6e-6) | 57/57 | 7.6e-6 | 8.6e-6 | 9.2e-6 |
| same three with `--topk 16` (real selection, rows 16..56) | <= 1.8e-6 rel | 57/57 | <= 7.6e-6 | 9.1e-6 | 1.4e-5 |

The GDP state's absmax is 20.1.

**Long sequence.** The long needle prompt plus 16 generated tokens is 3755 tokens, so the
top-2048 really drops positions. It was compared with one one-shot prefill:

| path | assistant rows (17): logits max abs, argmax, KL max | all compared rows (last 128): max abs, argmax, KL mean | final hidden all rows, rel |
|---|---|---|---|
| chunked prefill (1251 / 7 / 2497) | 0.013, 17/17, 1.7e-8 | 1.80, 126/128, 7.5e-4 | 0.071 |
| prompt prefill + 16 decode steps | 0.0088, 17/17, 5.8e-9 | 1.80, 126/128, 7.8e-4 | 0.071 |

The larger differences on user-turn rows come from discrete router and indexer near-tie
flips (section 13, point 9). They are not a path error. A 2200-token run located the first
divergences:
- the first one was a router flip in block 30 at row 1606, where the 10th / 11th key gap was
  4.8e-6;
- block 33 then flipped at row 1155 (gap 5.4e-6);
- there were no selection differences before them.

The core numerics hold up at this length. The chunked GDP prefill matches a float64
recurrence to 1e-6 on the same activations.

The served numerics give the same picture. `--emulate-fp8` on the long sequence matches the
default on all 17 assistant rows (KL max 0.022), while it agrees on only 51 of the last 128
rows overall.

### Numerics modes (en sequence, 57 rows, vs the default)

| mode | logits max abs | argmax agree | KL mean / max |
|---|---|---|---|
| `--emulate-fp8` (served fp8 activations, KV, indexer) | 3.3 | 54/57 | 0.023 / 1.02 |
| `--weights bf16` (raw checkpoint instead of MXFP8) | 2.6 | 53/57 | 0.009 / 0.14 |

33 of these 57 rows are prompt rows. On the long prompt's 17 assistant rows,
`--emulate-fp8` stays within KL 0.022 of the default, with every argmax the same.

### Greedy generations (128 tokens, effort low)

All three answer in thinking first. The thinking is English even for the Chinese prompt, and
the answer starts after `[/THINK]`.

- en (33 prompt tokens): "[THINK]I need to respond to user: Explain why sky blue in three sentences.
  I'll produce exactly three sentences. Should be concise accurate. Rayleigh scattering:
  sunlight contains all colors, air molecules scatter ..." and later drafts "Sunlight contains all the colors of
  the visible spectrum. Air molecules scatter shorter wavelengths much more strongly than longer ones through
  Rayleigh scattering, so blue light is redirected across the sky. ..."
- zh (41): "[THINK]I need to respond in Chinese, exactly three sentences explaining why sky blue. Keep it
  concise. ..." and then "陽光看起來是白色，其實包含各種顏色。空氣中的分子會把短波長的光強烈散射，而藍光比紅光更容易被散射，因此藍色光從四面八方進入"
- code (37): "[THINK]I'll respond to the user: write Python function returns nth Fibonacci iteratively.
  ... a,b=0,1; for _ in range(n): a,b=b,a+b; return a. ... [/THINK]```python"
- long (3739-token needle prompt, the needle at token 119, top-2048 active): "[THINK]I'll respond with the
  number only. User provided passcode 7419. I'll output 7419." In every attention layer the
  needle span was among the 2048 selected positions of the last prompt row.

### Top-1 / top-2 margins

The smallest top-1 / top-2 margins along the greedy paths are:
- en 0.0089 (steps 22, 63 below 0.05);
- zh 0.017 (steps 51, 56);
- code 0.019 (steps 5, 119).

An engine with fp8 numerics can legitimately diverge there.

### MTP acceptance

The drafts are greedy. Positions run from the last prompt token to the end of the 128 tokens.
The conditional acceptance of depth k is P(draft k correct | drafts 1..k-1 correct).

| prompt | raw match d1 / d2 / d3 | conditional d1 / d2 / d3 | tokens per verify step |
|---|---|---|---|
| en | 0.712 / 0.432 / 0.256 | 0.712 / 0.573 / 0.490 | 2.33 |
| zh | 0.480 / 0.208 / 0.152 | 0.480 / 0.367 / 0.455 | 1.69 |
| code | 0.768 / 0.536 / 0.432 | 0.768 / 0.667 / 0.734 | 2.61 |
| long (21 positions) | 0.857 / 0.714 / 0.524 | 0.857 / 0.778 / 0.714 | 3.00 |

### Cost

Peak RSS:
- 21.0 GB for the three generations;
- 24.3 GB for the 3739-token prefill;
- 2.6 GB for the module checks.

Most of it is the cached non-expert weights (BF16-exact) and a 6 GB expert LRU.

Speed:
- decode about 1.6 to 2.2 s per token on 12 threads;
- prefill 26 to 50 s for about 40 tokens, mostly the first read of the weights;
- prefill 273 s for 3739 tokens;
- MTP (a teacher-forced pass plus 2 x 128 chained steps) about 45 s per prompt.

The three-prompt run took 19.5 minutes and read 252 GB from the page cache, mostly experts.

## 15. Vision encoder

`params.json` `vision_encoder`: hidden 2048, 30 layers, 16 heads of 128, intermediate 6144,
patch 14, image_size 1540 (at most 110 patches a side), rope_theta 10000, spatial_merge 2,
`mm_projector_id` patch_merge, `add_pre_mm_projector_layer_norm`, no adapter bias, tanh GELU.
The weights (BF16, 3.3 GB, all in the last shard) are `vision_encoder.*`,
`pre_mm_projector_norm.weight`, `patch_merger.merging_layer.weight` [2048, 8192] and
`vision_language_adapter.{w_in,w_out}.weight` [3072, 2048] / [3072, 3072].

### Preprocessing (mistral_common `ImageEncoder`)

- Decode with PIL, no EXIF rotation; alpha composited onto white.
- If a side exceeds 1540 px, scale both down by the same factor (Python `round`), then round each
  side up to a multiple of 28 (`mistral_image_grid`).
- `cv2.resize(float32, INTER_CUBIC)`, then `/255`, minus the CLIP mean (0.48145466, 0.4578275,
  0.40821073), divided by the CLIP std (0.26862954, 0.26130258, 0.27577711).
- Tokens: per merged row, `cols` x `[IMG]` (10) then `[IMG_BREAK]` (12); the last one is
  `[IMG_END]` (13). A user message of text followed by one image renders the image first.

### Encoder

For a gh x gw patch grid (N = gh gw), all in bf16 with fp32 accumulation:

```
x = rms_norm(patches @ patch_conv^T, ln_pre)          patches: rows of (C, 14, 14), row-major
for each of the 30 blocks:
  n = rms_norm(x, attention_norm)
  q, k = rope2d(n wq^T), rope2d(n wk^T);  v = n wv^T
  x = x + wo(softmax(q k^T / sqrt(128)) v)           every patch attends to every patch of the image
  n = rms_norm(x, ffn_norm)
  x = x + w2(silu(w1 n) * w3 n)
x = rms_norm(x, pre_mm_projector_norm)
m = merge2x2(x) @ merging_layer^T                     [N / 4, 8192] -> [N / 4, 2048]
features = w_out(gelu_tanh(w_in m))                   [N / 4, 3072]
```

- RMSNorm eps 1e-5; the normalized value is rounded to bf16 before the weight multiply.
- **2D rotary:** interleaved complex pairs, 64 per head, with freqs = 1 / 10000^(2i / 128),
  i = 0..63. Pairs 0..31 rotate by row x freqs[0::2], pairs 32..63 by column x freqs[1::2].
- **Merge:** the 2 x 2 block (i, j) of merged position (bi, bj) is patch (2 bi + i, 2 bj + j). The
  8192-wide row holds element d of sub-patch k = 2 i + j at column 4 d + k (vLLM's
  `features[idx].transpose(1, 2).reshape`).
- The features replace the `[IMG]` token embeddings unscaled; the MTP layer embeds them the same way.

### Accuracy

The encoder drifts in bf16. A few channels grow past 1e4 in the last blocks, and by block 29 the bf16
reference is 0.13 to 0.16 (relative RMS) away from an fp32 run of the same math. The engine's output
is as close to the fp32 run as the bf16 reference is (features 0.136 vs 0.138 for the bar-chart test
image, 0.124 vs 0.114 for the shapes image). `test_nano_vision oracle` checks it that way.
