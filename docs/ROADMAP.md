# b70-engine roadmap (restarted 2026-12-16)

A standalone inference engine for Intel Arc Pro B70 (Xe2, BMG-G31). No vLLM, llama.cpp or PyTorch at run time.
Test model: Qwen4-35B-A3B-FP8 (official safetensors, block 128x128 e4m3), two cards.

## Model facts the engine must implement (from the HF reference, ref/hf_qwen4, and config.json)

- hidden 2048, residual is a hyper-connection stream of hc_count 4 -> 8192 wide; 40 layers.
- Layer types: 30 Gated DeltaNet (linear attention: in_proj_qkv/z/a/b, causal conv1d k=4, recurrent gated delta
  rule with fp32 state, gated RMSNorm with sigmoid output gate, out_proj) and 10 full attention (every 4th layer:
  16 q heads / 2 kv heads, head 256, q/k RMSNorm, partial RoPE 25% with interleaved mrope [11,11,10], theta 1e7,
  gated output) with a QSA indexer (4 heads x 128 + 1 key head, keys mean-pooled over blocks of 4, relu scores,
  top 512 blocks = 2048 token budget, plus the incomplete tail block).
- Every layer: attn and mlp GatedResidual (grouped RMSNorm over 4x2048, down 8192->256, silu, up 256->8192,
  sigmoid, mean over streams; inject 8192->4, 2*sigmoid) around the mixer.
- MoE: 256 experts top 8, expert intermediate 512, shared expert 512 with sigmoid gate. FP8 block weights.
- PLE on layer index 1 only: n-gram (2,3) hashed embedding, 16 heads x 128, table ~20.5 GB FP8 kept in host
  memory; key/value projections, sqrt-signed gate, dilated depthwise conv (k=4, dilation 3) with state.
- Final hyper_connection_mixer (no combine) -> lm_head 248320 x 2048 BF16. MTP: one extra layer (mtp.*).
- Tokenizer: tiktoken BPE (tiktoken.model + tokenization_qwen4.py), chat template / parsers in qwen4_detector.py.

## What we found wrong in existing stacks, and what the engine builds instead

| # | Problem (measured) | Engine component |
|---|---|---|
| 1 | Small dense GEMMs latency-bound: 445 calls/token, 11.8 us avg in oneDNN | gemv_small (FP8, done: 1.69x on the 40-layer chain) and gemv_kn (BF16, done: 85-102% of the read floor on the big shapes) for every M<=8 projection; `b70-pack --dense-fp8` (docs/PACK.md) |
| 2 | oneCCL all-reduce 40 us eager, broadcast hangs, rank skew 2.2-2.5 ms/token | one process, one context, both cards; host-USM LL all-reduce (probe: 7 us @ 2 KiB) |
| 3 | MoE grouped GEMM 82 us/layer (ideal ~20); verify batches gather the same experts repeatedly | moe_decode (done: 33.8 us) + expert-deduplicated verify kernel |
| 4 | XPU flash attention ignores block stride / skips non-contiguous out; SDPA NaN at <=32 keys | own paged decode attention + QSA sparse attention |
| 5 | QSA indexer 1.2-1.4 ms/token in Triton | fused indexer: pooled-key cache updated incrementally, top-k on device |
| 6 | 62 unexplained M2D copies/token (1.56 ms); profiler hangs under graphs | static memory plan, no hidden copies; unitrace timeline of graph replays (scripts/profile.sh) |
| 7 | vLLM speculative budget uses stale confidences; adaptive verify blocked for Qwen4 | device-side adaptive draft count with MTP (sim: +15-22%) |
| 8 | Nobody uses int4 DPAS (734 TOPS) or s8xs4 (361); prefill is bf16 at 183 TFLOPS | prefill GEMM path on ESIMD xmx::dpas int8/int4 |
| 9 | Prefill all-reduce 0.6 s of 1.7 s per 4K chunk at TP=2 | compressed (fp8) or overlapped prefill all-reduce |
| 10 | PyTorch pinned allocator rounds to 2^n (19 GiB -> 32 GiB refused) | PLE table stays an mlocked file mapping; the host gathers each step's 16 rows (no 20 GB GPU-visible allocation) |
| 11 | llama.cpp: ~1000 launches/token, graph inert; vLLM: no fusion for this model | per-step SYCL graph of fused kernels (HC mix+norm, norm+GEMV, gate/up) |

## Phases and gates

- P1 correctness. Loader + packer, tokenizer, every op with a CPU reference test, single-card-per-layer
  forward on TP=2, prefill token by token then chunked. Gate C (revised 2026-12-16): teacher-forced NLL on
  the fixed texts of qwen4-xpu/ppl_check.py within 0.01 of vLLM (en/zh/code 1.926-1.934 / 1.261-1.266 /
  0.877-0.881). Exact greedy agreement with the HF oracle is not a usable gate: the router ranks bf16
  logits, ties are frequent, and a 0.4% difference in MoE rounding flips expert choices (with the oracle's
  routing forced, the stream stays within 0.4-1.5% over 40 layers and the first token matches).
  **PASSED 2026-12-16: 1.9292 / 1.2669 / 0.8731; eager BF16 decode already 92-93 tok/s.**
  Noise floor of this metric: replacing the hyper-connection kernels by a version whose outputs differ
  in at most one element by one bf16 ulp moved zh by 0.016 (routing flips amplify it). Treat
  differences below ~0.02 per text as equal.
- P2 parity. Graph-captured decode step, gemv_small + moe_decode + LL all-reduce. Gate G1: >= 95 tok/s
  no-spec (the vLLM plugin does 94.8).
  **PASSED 2026-12-16: 115.7 tok/s** (dense-FP8 pack, every projection read KN by gemv_small / gemv_kn,
  one recorded graph per rank and step; NLL en/zh/code 1.9095 / 1.2825 / 0.8847). Graphs alone gave
  ~1% (92.9 -> 93.7 on BF16): the step is kernel-bound, not launch-bound. Graph-mode ablation
  (`B70_SKIP=<sections> b70-run --decode-bench N`), ms per token of 8.65: MoE experts 1.89, HC 1.79,
  input projections 1.31, GDN core 1.26 (42 us per layer against a ~4 us state-traffic floor),
  all-reduce 1.09 (13.6 us each), MoE glue 1.08 (27 us, BF16 router + dequantised shared expert),
  proj_out 0.49, lm_head 0.46 (at the read floor), attention + QSA 0.38, PLE 0.15, combine 0.11.
- P3 speed. Fusions, QSA indexer, rank-skew removal. Gate G2: >= 130 tok/s no-spec (go/no-go).
  2026-12-17 GDN decode path (gdn_decode, T = 1: prep / state / norm kernels, LPC lanes per state
  column): 31 -> 6.2 us per layer in a graph (L2-flushed: 10.5), decode 115.7 -> 128.7 tok/s.
  (A 64 KiB touch of the host-USM n-gram table at load only hid part of the PLE stall: see below.)
  2026-12-17 MoE glue on KN Linear (BF16 router + shared_expert_gate padded to 272 columns, FP8
  shared gate|up and down, moe_route, the gate product in moe_decode's sum via add_scale) and every
  combine fused with the next HC norm (hc_combine_norm; NLL bit-identical): **130.3 tok/s, gate G2
  PASSED**. Measurement lesson: ablating a section that feeds the router (B70_SKIP=moe_glue) freezes
  the expert choice, the experts then stay in L2 and the saving is overstated (it "cost" 1.08 ms,
  replacing it saved nothing measurable). Trust `B70_FLUSH=1 b70-run --bench-sections 1` (L2
  flushed before every call, sums to the measured step). Cold costs per token now: MoE experts
  1.78 ms (44.5 us x 40, read floor 21), HC 1.70 (21 us x 81, floor 7.2), all-reduce ~1.0,
  in-projections 1.09, MoE glue 0.60, lm_head 0.44, proj_out 0.39, GDN 0.32.
  2026-12-17 MoE expert kernels, tried and reverted: (a) gate_up with a last-arriver act (fence +
  atomic cost 3.6 us: two waves of work-groups each pay it), (b) two sync-free kernels (gate_up
  owns whole-K column tiles and forms act; down owns all top-k x I rows of a column tile and stores
  the output), (c) (b) plus the shared expert as a ninth row. Alone after an L2 flush (b) was 39 vs
  44 us, but in the whole router -> route -> experts chain 58.0 vs 58.6, and real decode did not
  move (v1 130.0, b 129.9, c 128.1 tok/s). Measured on the way: an extra dependent kernel costs only
  ~0.4 us in the real step (5 empty kernels per layer: +0.08 ms/token), so the MoE block's ~60 us
  per layer against a 26 us read floor is not kernel count; experts spread over 16 GB change
  nothing (no TLB effect); both cards hold 2800 MHz at ~140 W during decode.
  2026-12-17 real per-kernel timeline: `scripts/profile.sh` (unitrace on the legacy L0 adapter; on
  the v2 adapter its timestamp query of a graph's counter-based events blocks ~10 s per step, which
  looked like a load hang). Device time per step on card 1 (us): MoE experts 1634 (gate_up 19,
  down 18.5 at 227 GB/s against 7.2 floor, sum 3.4), HC 1429 (17.6 per call, read floor ~7.7: the
  2 MB down / up GEMVs reach 55-65 % of bandwidth), all-reduce 940, proj_in.gdn 812 (near floor),
  lm_head 442 (at floor), proj_out 409, MoE shared 291, GDN 275, attention 273, proj_in.attn 257,
  router 202, combine 146, route 138, PLE 115 (99 of it the BF16 key|value projection), in_ab 79.
  Kernel time 7471 us against a 7660 us step: the gaps between ~1170 kernels cost ~190 us in
  total, which is why removing kernels never paid. What is left is inside the kernels: MoE down,
  the small HC GEMVs, the BF16 PLE projection.
  2026-12-17 PLE stalls fixed: decode steps still froze for 10-14 s now and then (about once per
  5-8 k steps, more often after large memory releases; vmstat showed compaction and swap-out just
  before). The 20 GB table no longer lives in host USM (bound into both GPU VMs): the host pack
  stays a read-only, mlocked file mapping, step() hashes and gathers the 16 rows per token on the
  host (ple_gather_host, bit-identical to the device gather, 4.3 us per step) and uploads the
  embedding with the tokens in one copy. No stall since; RAM use drops by 20 GB. Without the mlock
  an 80 GB memory churn evicts table pages and steps wait on the disk (10-30 ms), so the container
  needs `--ulimit memlock=-1:-1` (scripts/run.sh passes it; the engine warns otherwise).
- P4 speculation. MTP with device-side adaptive draft count. Gate G3: beat the plugin's MTP2 123/114/172
  (en/zh/code) by >= 15%.
  2026-12-17 gate passed: 166.0 / 151.5 / 237.9 tok/s (+35 / +33 / +38 %; plain decode 130.2) on the
  lang_bench prompts, 300 greedy tokens, `b70-run --spec-bench 300`.
  - MTP layer: fc_embedding(norm(embed(t))) + fc_hidden(norm(stream)) per branch, one attention
    decoder layer with its own caches, its final mixer, the shared lm_head. First-draft acceptance
    teacher-forced (`--mtp-check`): en 0.52, zh 0.43, code 0.93 (the plugin logged 0.51-0.63 mixed).
  - Verify step = one graph: rows [last token | drafts]; GDN writes per-row snapshots, the PLE conv
    state is kept; a device kernel finds the accepted prefix and rolls GDN / PLE back (KV, indexer
    keys and pooled blocks are positional); then the MTP layer on every row (the main model's own
    token per row) and the first draft of the accepted row. Further drafts: one-row MTP graphs.
    Checked: no drafts = bit-identical to plain decode; every draft forced wrong = coherent text
    (spec output parts from plain decode after a few tokens because M > 1 kernels round
    differently; the chunked GDN kernel at M = 1 makes the same choice).
  - gdn_decode now takes T <= 8 with snapshots: 14.1 vs 37.7 us per layer at T = 2 (verify step
    M = 2: 9.12 -> 8.39 ms). MoE verify cost is linear in distinct experts (~30 us per extra row per
    layer at 410-430 GB/s); tile sizes for M > 1 are already the best of five tried.
  - Draft count: the first draft always; a further draft step runs while the product of the MTP
    probabilities is >= 0.95 and keeps its draft while >= 0.4 (a draft step costs ~0.86 ms with
    the host round trip, 442 us of it the full-vocab lm_head). Fixed 1 draft: 168.0 / 151.5 / 199.2.
  - Open: a cheaper draft head (vocabulary subset; token ids do not order by frequency across
    languages: zh tokens sit at 64K-151K), the draft loop on the device (no host round trip per
    draft), sampling (temperature > 0) with speculation, one unexplained all-reduce timeout in
    ~20 runs (rank 1 waiting at site 2 on its peer, not reproduced).
- P5 serving. OpenAI-compatible server (stream, chat template, reasoning and tool parsers), prefill path with
  int8/int4 DPAS. Gate G4: replaces the qwen4-35b-a3b-fp8 llama-swap entry.
  2026-12-17 server (`b70-serve`, src/server): HTTP/1.1 on POSIX sockets, one sequence at a time; chat
  and text completions, SSE streaming, reasoning split at </think>, Qwen4 XML tool calls (port of the
  checkpoint's qwen4_detector.py, 60/60 cases identical whole and streamed), stop strings, client
  disconnects end the generation. The chat template gained tools, assistant tool calls and tool results
  reordered by call id (86/86 conversations identical to the Python encoder). The sampling seed moved
  into the per-step input block, so the graphs are keyed by (M, mode, temperature, top-k, top-p) only
  (64 kept, least recently used dropped). Speculation runs one cycle at a time (spec_start /
  spec_cycle) so tokens stream as each cycle settles.
  Measured through the server (1000 tokens, 32K context): greedy with MTP en/zh/code 156.9 / 167.0 /
  229.1 tok/s including prefill; sampled (temperature 1, top-k 20) 128 tok/s. Prefill of a 12.2K-token
  prompt took 29 s (~420 tok/s, chunks of 8 rows through the decode kernels). VRAM at 32K context: 19.8
  GB per card.
  Speculative sampling (same day): with a draft d the verify row keeps d with probability p(d) under
  the request's temperature / top-k / top-p and otherwise draws p without d (exact for a point-mass
  draft); the acceptance kernel is unchanged since a row equals its draft only on acceptance.
  test_lm_sample checks the frequencies (draft kept at rate p(d), tokens distributed as p, flat and
  peaked rows). `b70-run --spec-bench 300 --spec-temp 1`: en/zh/code 157.9 / 145.4 / 239.6 tok/s
  (plain sampling 128); through the server with default sampling, 1000 tokens: 155.0 / 170.1 / 224.7.
  Prefix reuse (same day): the server runs each prompt but its last token, snapshots the recurrent state
  (save_prefix: GDN and conv states of the 30 GDN layers, the PLE window and context, ~31 MB per card),
  then runs the last token. A prompt that starts with the snapshot's tokens restores it and runs only
  the rest; KV, indexer keys and pooled blocks are positional, so nothing else moves. Second turn over a
  2.9K-token system prompt: 0.98 s instead of 7.76 s, greedy reply byte-identical. One snapshot: any
  other prompt in between starts over (several sequence slots would need KV regions of their own).
  Prefill (same day): `prefill()` runs passes of up to 2 x 1024 rows as two micro-batches that take
  turns per layer (mixer A, mixer B, MoE A, MoE B). Projections on the DPAS GEMM (split-K when the
  output tiles alone leave threads idle), the routed experts grouped by expert (moe_prefill, block-FP8
  gate_up / down on DPAS), GDN in 64-token chunks (WY form: an intra-chunk kernel, a state scan, the
  gated norm), attention on DPAS over the whole micro-batch with the QSA selections batched (one score
  and radix-select pass per 128 rows), the PLE batched (key | value as one GEMM). The all-reduces run
  on the copy engines (D2H into host USM, H2D into the peer, ordered by cross-device events; MoE
  partials as bf16) while the other micro-batch computes, and sum in a fixed order (the same bits as
  the kernel all-reduce). 4033-token chat prompt: 6197 tok/s, 14.4x the 8-row steps; plain text of
  600 / 1200 / 2048 / 4000 / 8000 tokens: ~5.1K / 6.0K / 6.7K / 6.3K / 5.9K tok/s. Final-layer stream
  against the step path rel_rms 2.33e-1 (two step shapes differ by 2.14e-1 from each other), same
  next token; oracle L39 0.141 / 0.136 / 0.153 (step path 0.157 / 0.152 / 0.169). Peer-to-peer
  copies are no faster than host USM on these boards (9 GB/s per card both ways at once, against
  11.4 D2H and 14.4 H2D). Left in prefill: the MoE at ~1.29 ms per 1024 rows against ~0.69 ms of
  weight reads (its fp32 slot outputs cost a 64 MB round trip), the FP8 GEMMs' pre-pass of x, the
  HC up projection and mix as two passes.
  256K context (2026-12-19, `b70-serve --capacity 262144`): 23.6 GB per card. Passphrase retrieval
  from llama.cpp source code (greedy, reasoning effort low) passes at 32K (depth 0.5), 140K (0.25, 0.75)
  and 256K tokens (0.1, 0.5, 0.9). Prefill 5103 / 3870 / 3285 tok/s at 32K / 140K / 256K (78 s for
  256K tokens); decode after a 256K prompt 184 tok/s (1000 tokens, MTP). Prompts over the capacity get
  HTTP 400.
  Image input (2026-12-19): OpenAI image_url / image parts (data: URLs; PNG, JPEG, GIF, BMP) through
  src/vision (CPU preprocessing, bit-identical to Qwen2VLImageProcessorFast except JPEG decoding) and
  the 27-block vision tower on each card (src/model/qwen4_vision; 18 / 82 / 603 ms for 1024 / 4096 /
  16384 patches, merged output at the bf16 floor against HF, 2e-2 rel_rms), M-RoPE rotary rows per
  slot and image features over the prefill embeddings. Against the HF text model on an image prompt
  (`b70-run --image-check`): 2 of 32 teacher-forced steps differ, both at near ties; the free-running
  sentences agree. Through b70-serve: a 280-token image runs in 58 ms encode + 0.10 s prefill; prefix
  reuse keys on image hashes (a later turn reuses the image, another image does not). Text speed
  unchanged (spec-bench 165.9 / 151.3 / 240.1). Open: WebP, http(s) image URLs, video.

## Oracle

ref/oracle: layer-streaming run of the HF modules on one card (weights dequantized per layer), dumping
per-layer activations, indexer selections, router choices and logits to ref/dumps (local only).

## Rules

- Development runs with production stopped (llama-swap and ComfyUI down since 2026-12-16).
- Every GPU spin is bounded well under 1 s (xe job timeout is 5 s; a timeout resets the queue).
- Never commit weights, dumps, local paths or keys. SPDX header on every source file.
