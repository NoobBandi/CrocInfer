# Qwen4-35B-A3B-FP8 numerical oracle

`run_oracle.py` runs the Hugging Face reference of the test model on the CPU in bf16 and dumps
activations, router choices, indexer selections and logits for three prompts. Every engine kernel
is checked against these dumps, and gate C (docs/history/ROADMAP.md) compares the engine's whole-prompt NLL with the
reference (it started as a greedy-token comparison with `generated_ids.npy`, which near-ties made
too strict).

```sh
MODEL=/path/to/Qwen4-35B-A3B-FP8 ref/oracle/run.sh            # full run, ~40 min, writes ref/dumps/
MODEL=... ref/oracle/run.sh --prompts en --gen 4 --dump-steps 1,2   # smoke test
MODEL=... ref/oracle/run.sh --facts-only                       # only config_facts.json
```

`run.sh` starts the CPU reference image built from `ref/Dockerfile` (torch 2.15.0, transformers 5.23.0
with `transformers.models.qwen4_exp`; pinned in `ref/requirements.txt`). It runs on the CPU only,
mounts the checkpoint read-only and writes to `<main checkout>/ref/dumps` (gitignored, also when
started from a git worktree) unless `DUMPS` is set. The container stays at a few GB of anonymous
memory: the safetensors tensors are memory-mapped and come from the page cache (the 57 GB checkpoint
should be cached for decent speed). The container is limited to `MEM_LIMIT` (default 96g).

## What runs

- Model: `Qwen4ExpForCausalLM` (text only) built from `config.json["text_config"]`. The checkpoint
  says `model_type: qwen4_moe`; the HF port calls the same model `qwen4_exp`. The vision tower and the
  MTP layer are not loaded.
- `attn_implementation="sdpa"` (CPU flash kernel, fp32 accumulation, no bf16 rounding of the
  probabilities). `--attn eager` is available; eager rounds the softmax to bf16 before P@V.
- Experts: the reference eager loop (`experts_implementation="eager"`).
- GDN: the torch reference paths (`causal_conv1d_fn/update`, `torch_chunk_gated_delta_rule` for
  prefill, `torch_recurrent_gated_delta_rule` for 1-token decode). The script asserts that no
  `fla` / `causal_conv1d` kernel replaced them.
- Threads: 16 (`torch.set_num_threads`). CPU bf16 GEMMs round their output to bf16 after fp32
  accumulation.

Weights. Only two kinds of tensors are not plain BF16 in the checkpoint (see `config_facts.json`):

| tensors | storage | dequantization used here (and by the engine) |
|---|---|---|
| routed experts `layers.N.mlp.experts.E.{gate,up,down}_proj.weight` | FP8 e4m3fn + `weight_scale_inv` f32 `[ceil(rows/128), ceil(cols/128)]` | `(w.float() * scale_inv[r//128, c//128]).to(bf16)` |
| PLE n-gram table `layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | FP8 e4m3fn, 128 row shards of 1,250,028 x 128, one bf16 `weight_scale` (0.005126953125) | `(row.float() * scale.float()).to(bf16)` |

Everything else (attention, GDN, shared experts, routers, hyper-connections, PLE projections,
embedding, lm_head) is BF16 and used as stored. To fit in memory the experts stay FP8 in RAM and one
expert is dequantized right before use, and the n-gram table stays on disk with only the gathered rows
read; both produce exactly the tensors a load-time dequantization would. These two stand-ins and the
observation hooks are the only code that is not the HF module code.

## Prompts and decoding

| name | user message |
|---|---|
| `en` | Explain why the sky is blue in three sentences. |
| `zh` | 請用三句話解釋為什麼天空是藍色的。 |
| `code` | Write a Python function that returns the n-th Fibonacci number iteratively. |

Chat template: the checkpoint's `Qwen4Tokenizer.apply_chat_template` (trust_remote_code, the
`encoding_qwen4.py` encoder) with `add_generation_prompt=True, enable_thinking=False`. Thinking off
means a system turn `Reasoning effort is set to off.` and an empty `<think></think>` prefill:

```
<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>user
Explain why the sky is blue in three sentences.<|im_end|>
<|im_start|>assistant
<think></think>
```

The manifest also stores the encoder's segments: text pieces with `allow_special` (control tokens are
only recognised in scaffolding segments; user text is encoded with special tokens disabled) and their
ids. Concatenated, they equal `input_ids` (asserted). These are the tokenizer oracle.

Greedy decoding with a KV cache, batch 1, no padding:

- prefill: all L prompt tokens at positions 0..L-1 in one forward; `gen[0] = argmax(logits[L-1])`.
- decode step s (s = 1..127): one forward of `gen[s-1]` at position `L+s-1`; `gen[s] = argmax`.
- 128 tokens are generated; EOS (`<|im_end|>` 248046 or `<|endoftext|>` 248044) does not stop the
  loop, so step 64 always exists. `first_eos_index` in the manifest says where the answer ended.
- argmax is over the bf16 logits of the reference; ties go to the lowest id. The top-20 of every
  step is in `greedy_top20_{ids,logits}.npy`, and the manifest lists steps whose top1-top2 margin is
  below 0.125 (where an engine with different rounding may legitimately pick another token).

## Dump layout

```
ref/dumps/
  index.json            run info (versions, threads, wall time), per-prompt summary, one line per tensor name
  config_facts.json     tensor names/dtypes/shapes for layers 0, 1, 3 and all non-layer tensors, FP8 vs BF16,
                        dequant rules, PLE hash constants, RoPE inv_freq
  <prompt>/             en, zh, code
    manifest.json       everything below, with shape and dtype of every file
    prompt.txt          rendered prompt
    input_ids.npy       i32 [L]
    generated_ids.npy   i32 [128]
    generated.txt       decoded 128 tokens (manifest also has the text up to the first EOS)
    greedy_top20_ids.npy     i64 [128, 20]   row s = top-20 of the forward that produced gen[s]
    greedy_top20_logits.npy  f32 [128, 20]
    prefill/  decode1/  decode2/  decode64/      one directory per dumped forward
      <name>.npy
```

Files are numpy `.npy` (format 1.0, little endian, C order). dtype tags in the manifest:

- `bf16`: stored as `uint16` holding the raw bf16 bits (numpy has no bf16). In Python:
  `torch.from_numpy(np.load(f).view(np.int16)).view(torch.bfloat16)`; in C++ read the uint16 payload
  and shift left by 16 to get the f32.
- `f32`, `i32`, `i64`: as stored.

Per-step `manifest["steps"][step]` gives `positions` (absolute positions of the dumped rows),
`input_ids` of those rows, `kv_len_after` and `next_token`. Prefill tensors keep every prompt
position when L <= 128 (all three prompts; `--max-full-prefill`), otherwise position 0 and the last 8.
The token axis `L` below is that row set; for a decode step L = 1.

Tensor names are `L{layer:02d}.<what>` (layer 0-based) or global. `index.json["tensor_docs"]` has
the same list:

| name | shape, dtype | meaning |
|---|---|---|
| `rope.cos`, `rope.sin` | [L,64] bf16 | RoPE tables for the step's tokens (the 64 rotary dims, halves duplicated), already cast to bf16 |
| `L00.layer_in` | [L,8192] bf16 | stream entering layer 0 = token embedding repeated 4x. For i > 0 the input is `L{i-1}.layer_out` (asserted, not stored twice) |
| `layer_out` | [L,8192] bf16 | HC stream leaving the layer |
| `attn_hc.normed` | [L,8192] bf16 | grouped RMSNorm of the stream entering the attention GatedResidual |
| `attn_hc.mixed_input` | [L,2048] bf16 | mixer input |
| `attn_hc.injection_weights` | [L,4] bf16 | 2*sigmoid(inject/4) |
| `mixer_out` | [L,2048] bf16 | GDN or attention output (after out_proj / o_proj) |
| `mlp_hc.in` | [L,8192] bf16 | stream after the attention injection |
| `mlp_hc.normed`, `mlp_hc.mixed_input`, `mlp_hc.injection_weights` | | same as attn_hc, for the MoE |
| `router.logits` | [L,256] bf16 | router logits |
| `router.topk_ids` | [L,8] i64 | top-8 experts, descending probability |
| `router.topk_weights` | [L,8] bf16 | renormalised top-8 weights |
| `moe.shared_out` | [L,2048] bf16 | shared expert output before its gate |
| `moe.shared_gate_logit` | [L,1] bf16 | shared_expert_gate logit |
| `moe.routed_out` | [L,2048] bf16 | weighted sum of the routed experts |
| `moe.out` | [L,2048] bf16 | routed + sigmoid(gate) * shared |
| `gdn.norm_out` | [L,4096] bf16 | every GDN layer: gated RMSNorm output (out_proj input) |
| `L00.gdn.qkv_proj` | [L,8192] bf16 | in_proj_qkv output before the conv (q 0-2047, k 2048-4095, v 4096-8191) |
| `L00.gdn.conv_state_in` | [8192,4] bf16 | decode only: conv state before the step, oldest column first |
| `L00.gdn.conv_out` | [L,8192] bf16 | silu(conv) output; q, k, v are its column slices |
| `L00.gdn.g`, `L00.gdn.beta` | [L,32] f32 / bf16 | log decay and beta per value head |
| `L00.gdn.state_in` | [32,128,128] f32 | decode only: recurrent state before the step, [v_head, k, v] |
| `L00.gdn.state` | [32,128,128] f32 | recurrent state after the step |
| `L00.gdn.core_out`, `L00.gdn.z` | [L,32,128] bf16 | delta-rule output and gate, the gated norm's inputs |
| `L01.ple.ngram_ids` | [L,16] i64 | n-gram row ids (heads 0-7 bigram, 8-15 trigram; head offsets included) |
| `L01.ple.embed` | [L,2048] bf16 | gathered, dequantised rows (16 x 128) |
| `L01.ple.gated_value` | [L,8192] bf16 | sigmoid(gate) * value per stream, before norm_conv |
| `L01.ple.out` | [L,8192] bf16 | PLE output, added to the stream before attn_hc |
| `attn.q_rope` | [16,L,256] bf16 | attention layers: q after q_norm and RoPE |
| `attn.k_rope` | [2,L,256] bf16 | new keys after k_norm and RoPE |
| `attn.k_cache`, `attn.v_cache` | [2,T,256] bf16 | full KV cache after the step (T = kv_len_after) |
| `attn.gated_out` | [L,4096] bf16 | attention output * sigmoid(gate) (o_proj input) |
| `indexer.q` | [L,4,128] bf16 | QSA indexer query after q_layernorm and RoPE |
| `indexer.keys` | [T,128] bf16 | raw indexer keys of all cached tokens (cached before any norm or RoPE) |
| `indexer.n_blocks` | [L] i32 | complete 4-token blocks visible to the query |
| `indexer.block_scores` | [L,max_blocks] f32 | score of every complete block (NaN padding) |
| `indexer.selected` | [L,2051] i32 | selected token ids in reference order (blocks by descending score, then the incomplete tail), -1 padding |
| `final.hidden` | [L,2048] bf16 | final hyper_connection_mixer output (lm_head input) |
| `logits` | [248320] f32 | last row of the step: the reference bf16 logits, widened |
| `logits_f32` | [248320] f32 | `final.hidden[-1].float() @ lm_head.float().T`, the unrounded logits |
| `top20_ids`, `top20_logits` | [20] i64 / f32 | top-20 of `logits` |

The indexer tensors come from a probe that recomputes the reference score loop on the side for the
dumped rows (the reference forward itself runs unchanged); the probe asserts that its selection equals
the reference's selection mask.

Note on the indexer: with prompts and decode lengths far below 2048 tokens, top-k keeps every block,
so `indexer.selected` is simply "all visible tokens". The scores are still meaningful kernel
references, but a test of the top-k cut itself needs a context longer than 2048 tokens.

## Reference math the kernels must match

Things in the HF code that are easy to get wrong:

1. **No final RMSNorm.** There is no `model.norm`; the last op before `lm_head` is the
   `hyper_connection_mixer` (a GatedResidual without injection), whose grouped `hc_norm` is the only
   normalisation. `lm_head` is not tied to the embedding.
2. **RMSNorm uses `(1 + weight)`** for every `Qwen4ExpTextRMSNorm`: `hc_norm`, attention
   `q_norm`/`k_norm`, indexer `q_layernorm`/`k_layernorm`, PLE `norm_key`/`norm_query`/`norm_conv`.
   Computed in f32: `x * rsqrt(mean(x^2) + 1e-6) * (1 + w)`, then cast to bf16. The 8192-wide norms
   are grouped: each of the 4 streams of 2048 is normalised on its own, with its slice of the
   8192-element weight.
3. **The GDN gated norm is different:** plain `weight` (stored values near 1, not 1 + w), and mixed
   precision: normalise in f32, cast to bf16, multiply by the bf16 weight, then multiply by
   `sigmoid(z)` computed in f32 (`output_gate_type: sigmoid`, not silu), cast to bf16. Per value head
   (128 wide).
4. **Hyper-connections (hc_count 4).** Layer 0's stream is the embedding repeated 4 times. A
   GatedResidual on stream x [8192]: `n = hc_norm(x)`; `w = silu(down(n) / 4)` [256];
   `w = sigmoid(up(w))` [8192]; `mixed = mean over the 4 streams of (w * n)` [2048];
   `inj = 2 * sigmoid(inject(n) / 4)` [4]. After the mixer: `x_new[s] = x[s] + inj[s] * mixer_out`.
   The mixer reads the normalised stream, the residual adds to the raw stream. Every step is a bf16
   op (the mean, the products and the sum round to bf16).
5. **PLE (layer index 1 only; `ple_layer_ids` is one-based).** It runs first in the layer:
   `x = x + ple(x, ids)`, then attn_hc.
   - n-gram ids: t0 = current token, t1, t2 = the two before. Before the first prompt token, and
     right after an `eos_token_id` (248044 from the text config, not `<|im_end|>`), the missing context
     is filled with 248044. With multipliers m (int64, from splitmix64 with seed 1234, in
     `config_facts.json`): bigram `h = t0*m0 ^ t1*m1`, trigram `h = t0*m0 ^ t1*m1 ^ t2*m2`, int64
     with wrap-around; row = `torch.remainder(h, vocab_head)` (non-negative even when h < 0) +
     `offset_head`. Heads 0-7 bigram, 8-15 trigram; per-head prime vocab sizes and offsets are in
     `config_facts.json`.
   - `e` = 16 rows x 128 = 2048. `key = norm_key(key_proj(e))` [4 x 2048], `value = value_proj(e)`
     [2048], `query = norm_query(x)` [4 x 2048]. Per stream `g = dot(key_s, query_s) / sqrt(2048)`,
     `g = sign(g) * sqrt(max(|g|, 1e-6))`, `gated_s = sigmoid(g) * value`.
   - `out = gated + silu(dwconv(norm_conv(gated)))`, the conv is depthwise over 8192 channels,
     kernel 4, dilation 3 (taps t-9, t-6, t-3, t), no bias; its state is the last 9 normed rows.
6. **GDN.** `in_proj_qkv` -> causal depthwise conv k=4 over all 8192 channels + silu -> q [16x128],
   k [16x128], v [32x128]. Value head h uses key head h // 2 (`repeat_interleave`). q and k are
   l2-normalised in f32 (`x * rsqrt(sum x^2 + 1e-6)`), q is scaled by 1/sqrt(128).
   `g = -exp(A_log) * softplus(a + dt_bias)` in f32, `beta = sigmoid(b)` (bf16). Per token:
   `S *= exp(g)`; `delta = (v - S^T k) * beta`; `S += k delta^T`; `o = S^T q`, state f32
   [32, 128 (k), 128 (v)]. Prefill uses the chunked (64) form of the same recurrence, so prefill and
   decode differ by f32 rounding only. `A_log` and `dt_bias` are stored in bf16.
7. **Attention q_proj layout:** the 8192 outputs are per head `[q (256) | gate (256)]` x 16 heads
   (`view(..., 16, 512).chunk(2)`), not all q then all gates. Output = `attn * sigmoid(gate)` with
   gate flattened as 16 x 256, then o_proj. GQA 16 q heads over 2 kv heads (q heads 0-7 use kv head
   0), scale 1/16.
8. **RoPE:** partial, the first 64 of 256 dims (`partial_rotary_factor 0.25`), theta 1e7, NeoX
   `rotate_half` pairing (dim i with i + 32 inside the 64), and cos/sin are cast to bf16 before the
   multiply. mrope `[11, 11, 10]` interleaved: frequency j takes its position from T, H, W by j mod 3,
   but for text all three position rows are equal, so it is plain RoPE. The indexer uses the same
   table on the first 64 of its 128 dims.
9. **QSA indexer** (all 10 attention layers; `layer_types` says `full_attention`, the HF port maps
   it to `indexed_attention`). `index_qk_proj` 2048 -> 640 = q 4 x 128 + one key 128. q: per-head
   q_layernorm, RoPE at the query position. The cache keeps the raw key per token. For each query, the
   visible tokens are cut into complete blocks of 4 (0-3, 4-7, ...); block key = mean of 4 raw keys in
   f32, cast to bf16, k_layernorm, RoPE at the block's first token position. Score =
   `sum over 4 heads relu(q_h . k_block) / sqrt(128)` in f32. Keep the top 512 blocks (2048 tokens)
   plus the incomplete tail block's tokens (always kept); attention runs on that set. A block's key
   does not depend on the query, so the engine can cache pooled keys (the reference recomputes them).
10. **Router:** bf16 logits, softmax in f32 over all 256, top-8, renormalise the 8 in f32
    (`norm_topk_prob` defaults to True, not in config.json), cast the weights to bf16. No routed
    scaling factor. Experts: `silu(gate) * up -> down`, times the bf16 weight, accumulated with a bf16
    `index_add_` in ascending expert id order. Shared expert (512 wide) times
    `sigmoid(shared_expert_gate(x))` (one scalar per token), added in bf16.
11. **Conv caches** in HF keep the last 4 GDN inputs (3 are needed) and the last 9 PLE normed rows;
    the n-gram context keeps 2 token ids.

## Reference run

CPU, 16 threads, sdpa; 38.6 min wall for the three prompts (about 13 s per prefill and 2.5-5 s per
decode step on an idle host; the zh run shared the CPU with compile jobs and took 21 min). Dumps:
579 MB. Rerunning `en` (prefill, decode 1, 2) gave bit-identical files for all 2371 tensors, so a run
is reproducible on the same host with the same thread count.

| prompt | prompt tokens | first EOS (index in gen) | steps with top1-top2 margin < 0.125 |
|---|---|---|---|
| en | 34 | 100 | none (min margin exactly 0.125) |
| zh | 34 | 91 | 112, 113 (exact ties, after the EOS) |
| code | 37 | none within 128 | none (min 0.375) |

Answers up to the first EOS:

- en: "Sunlight reaching Earth's atmosphere contains all colors of the visible spectrum, and as it passes
  through the air, it collides with tiny gas molecules like nitrogen and oxygen. These molecules
  scatter shorter wavelengths of light—such as blue and violet—much more strongly than longer
  wavelengths like red and yellow, a phenomenon known as Rayleigh scattering. Although violet scatters
  even more than blue, our eyes are far more sensitive to blue light and the sun emits less violet, so
  we perceive the sky as blue."
- zh: three numbered sentences on Rayleigh scattering (starts "1. 太陽光由各種波長的光組成", drifts
  from traditional to simplified characters in sentence 1, as the model does).
- code: a Markdown heading, then a `def fibonacci(n):` with a docstring and a negative-n check; 128
  tokens end inside the function body.
