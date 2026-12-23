# Architecture

This document describes how CrocInfer is put together: the process and card model, the runtime, the
weight packs, the kernel layer, the per-step SYCL graphs, the two model runners, the server, and what
it takes to add a model. File names are relative to the repository root. The model math itself is
specified elsewhere: [NANO_ARCH.md](NANO_ARCH.md) for NemoChonk Nano, [../ref/oracle/README.md](../ref/oracle/README.md)
for Qwen4-35B-A3B; the pack format is in [PACK.md](PACK.md).

## Process and card model

One process drives both B70s. `rt::Cluster` (src/runtime/cluster.h) takes the first two Level Zero
GPUs that `ONEAPI_DEVICE_SELECTOR` leaves visible, builds **one SYCL context over both**, and one
in-order queue per card. Card r is tensor-parallel rank r. There is no oneCCL, no MPI and no second
process: both queues are fed from one host thread, and the cards meet only through host USM that both
can read and write.

Each model is split across the two cards by hand (tensor parallelism of degree 2). The split follows
the model's own structure so that every dependency inside a mixer or an FFN stays on one rank and the
ranks only exchange the summed outputs of row-parallel projections:

| | Qwen4-35B-A3B | NemoChonk Nano |
|---|---|---|
| attention | 8 of 16 query heads per rank, KV head r (q head h reads KV head h / 8) | 8 of 16 query heads per rank; the single KV head and the DSA indexer replicated |
| linear-attention mixer | Gated DeltaNet: key heads 8r..8r+7, value heads 16r..16r+15 | Gated DeltaProduct: 12 of 24 heads |
| output projections | row split (input rows of the rank's heads); partials all-reduced | the same |
| routed experts | every expert on both ranks, half of each expert's intermediate dimension | every expert on both ranks, half of each expert's hidden (4096 -> 2 x 2048) |
| shared expert / dense FFN | intermediate halves | hidden halves |
| router, norms, residual mixing | replicated | replicated (router, latent down-projection, wide-residual logits) |
| lm_head | vocabulary halves (124160 rows each) | vocabulary halves (131072 rows each) |
| host memory | the 20.5 GB PLE n-gram table | the token embedding table |

Replicated work is computed on both ranks with deterministic kernels, so both ranks reach the same
values (the same routing, the same sparse-attention selections, the same sampled token) without
exchanging them. After every step the host checks that both ranks picked the same tokens.

The split rules for Qwen4 are in [PACK.md](PACK.md); those for Nano are in the header comment of
src/tools/nano_pack_plan.h.

## Runtime (src/runtime)

**`rt::Weights`** loads one pack file. A device pack is uploaded into the card's device memory in
allocations of at most 512 MB, tensors in file order and never split (GEMVs that replayed on
L2-resident weights ran 2-4x slower out of one 19 GB allocation, presumably from address-translation
reach). Its bytes are read from the file with parallel preads (`io::parallel_read`: 32 threads, 8 MiB
pieces, 256 MiB at a time) into pinned staging buffers that the card copies from while the next one is
read. Copying out of the file mapping instead faulted pages in a few at a time: out of the page cache
that read about 320 MB/s from the development box's NVMe drive, 189 s for Nano's two device packs,
against 53 s now (the same drive gives 1.5-2.0 GB/s to O_DIRECT reads). The host pack is not copied: it
is read into the page cache the same way, then stays a read-only file mapping, faulted in at load and
`mlock`ed, and host code gathers the rows each step needs (so the container needs
`--ulimit memlock=-1:-1`). It is deliberately not host USM: an allocation that size is bound into both
cards' GPU address spaces, and when the kernel migrated or reclaimed any of its pages the driver
rebound the whole range before the next submission, which stalled decode steps for seconds.

**`rt::AllReduce`** sums fp32 (or bf16) partials of up to 8 rows across the two cards during decode.
Each rank stores its partial into a host-USM slot, publishes per-work-group flags with system-scope
fences, spins on the peer's flags and sums both partials in a fixed order (rank 0's first), so both
ranks get the same bits. The boards have no PCIe atomics to the CPU, hence plain stores, fences and
flags. Each 1024-element chunk is one work-group with its own flag. For decode-sized calls (up to
64K elements) a chunk is exchanged by 64 work-items of 16 elements each: every work-item that stored
to host memory issues a system release fence, and those fences serialise, so 256 work-items of 4
elements took 12.2 us for 3840 floats where 64 take 8.2 us (decode +5 % on both models). Larger
calls keep 256 work-items, which move bulk data faster. The slot store goes through an XOR with a
zero the compiler cannot see: a plain copy can be turned into a memmove whose lowering scatters
4-byte stores when the source address is below the destination (device memory lies below host
memory), and partial-line writes to host memory cost about 40 us per 4 KiB page. Fusing Nano's
decode all-reduces into the residual kernel (the last work-group of a row to finish does the row's
residual) was tried: bit-identical, faster in an eager loop, no faster in graph replay, so it was
dropped. Properties that matter for graphs:

- every call site in a step has its own slot (`site`), and the step number comes from a per-rank
  device counter that `end_step()` increments on the device, so kernel arguments never change between
  steps and a recorded graph can be replayed as is;
- `barrier()` is a rendezvous on the same flags; the ranks synchronise only this way, never through
  cross-queue events, so neither card's graph waits on the other's events;
- every spin is bounded (about 0.1-0.5 s, far below the `xe` driver's 5 s job timeout); a timeout
  records an error that `check()` turns into an exception on the host.

**`rt::CopyExchange`** all-reduces the large partials of prefill on a second in-order queue per card
that carries only copies, so the transfer overlaps compute. When the cards can reach each other
(`ext_oneapi_can_access_peer`), `send()` copies the rank's partial straight into the peer's receive
buffer. Otherwise `send()` copies it into host USM (D2H) and `post()` copies the peer's slot into this
card (H2D) behind a cross-device event. `reduce()` sums both on the compute queue in the same fixed
order as `AllReduce`. Each B70 has a single copy engine, which runs both directions one after the
other, so the peer-to-peer path does half the copies. A single peer-to-peer copy is no faster than a
host copy (14.2 GB/s against 14.2-14.4); with both cards sending at once it reaches 8.5 GB/s each way.
`CROCINFER_CX_P2P=0` forces the host path.

## Weight packs

`crocinfer-pack` (src/tools/pack.cpp) converts the official checkpoint once into three files: one per card,
holding the replicated tensors and that card's half of every split tensor, and one host file. It picks
the model from the directory (`config.json`: Qwen4; `params.json` + `tekken.json`: Nano), takes the
per-tensor rules from a pack plan (src/tools/pack_plan.cpp, src/tools/nano_pack_plan.cpp), refuses to
write if any source tensor (except the vision tower) is left unconsumed, and stores every tensor in the
layout and dtype its kernel reads (KN projections, stacked experts, block or per-column scales). Every
tensor is 4 KiB aligned and CRC-32C checked; the metadata carries the source `config.json` or
`params.json`, so the runtime needs no other file for the dimensions. The format is in
[PACK.md](PACK.md).

Loading does no format conversion of the pack data. The runners do build a few derived device tensors
at load time: Qwen4 concatenates projections that read the same input into one weight (for example
`in_proj_qkv | in_proj_z` of a Gated DeltaNet layer, the router next to `shared_expert_gate`), and Nano
by default quantises the BF16 GDP input projection to MXFP8 and keeps an MXFP8 copy of `lm_head` for
the MTP drafts (`NanoOptions::fp8_in_proj`, `fp8_draft_head`).

## Kernel layer (include/crocinfer, src/kernels)

Every hot op is a kernel of its own: GEMVs for small M (FP8 with block or per-column scales, BF16 on
DPAS, MXFP8), DPAS GEMMs for prefill, MoE for decode and grouped by expert for prefill (block-FP8 and
MXFP4), Gated DeltaNet and Gated DeltaProduct in decode and chunked form, attention, the QSA and DSA
indexers with on-device top-k, the hyper-connection and wide-residual glue, PLE, RMSNorm, and the
split-vocabulary sampler. Each header in include/crocinfer states its math and its contract:

- **Raw device pointers, shapes and a `sycl::queue`.** No framework types, and no allocation inside a
  kernel call. Scratch memory and workspaces come from the caller, sized by `*_workspace_bytes()` /
  `*_scratch_*()` functions for the largest shape; counters are zeroed once after allocation and every
  call leaves them at zero again, so calls in sequence on an in-order queue can share them.
- **Deterministic.** Reductions run in a fixed order: split-K partials are summed in slice order by
  the last-arriving work-group or by a second kernel, and top-k selections break ties toward the lower
  index. The same inputs give the same bits on every run and on both cards, which is what lets
  replicated work stay replicated.
- **Graph-safe.** A call only submits kernels: no wait, no host synchronisation, no host-side reading
  of results. Values that change from step to step (positions, sequence lengths, the sampler's step
  and seed) are read from device memory, and launch geometry is fixed (sized for the capacity), so a
  recorded graph stays valid while the sequence grows.

Every kernel has a test against a CPU reference in tests/ (`test_*`); most also time the kernel.
`libcrocinfer_gemv` (src/capi/gemv_c.cpp) exposes the FP8 GEMV through a C ABI for use from another runtime.
include/crocinfer/persistent.h is an experimental persistent-kernel runtime; the model runners do not use it.

## One SYCL graph per step

A decode or verify step of M = 1..8 rows is recorded once per card as a SYCL graph and then replayed.
Per step the host writes one small input block into host USM (tokens, positions, the step counter and
the seed; for Qwen4 also the PLE embedding rows it gathered, for Nano the token-embedding rows), copies
it to each card, replays both graphs, and reads back the sampled tokens.

For a replay to be correct, everything that varies must be device-side:

- tokens and positions come from the input block; attention, the indexers and the KV appends read the
  positions on the device;
- the sampler reads its step and seed from device words (`LmSampleParams::step_dev` / `seed_dev`), so
  one graph serves every seed;
- the all-reduce step counter advances on the device (`AllReduce::end_step()`);
- the two cards meet only through host-USM flags (all-reduce sites and the sampling barrier), never
  through events of the other queue;
- in a speculative verify step, accepting drafts and rolling state back are device kernels (Qwen4).

The graphs are keyed by what the recording fixes: for Qwen4 (M, step mode, temperature, top-k, top-p),
at most 64 kept and the least recently used dropped; for Nano (M, verify, number of draft rows,
temperature, top-p, top-k, min-p) and separate keys for MTP steps, at most 128 kept. Steps with check
hooks, probes or profiling run eagerly. On Qwen4 decode, graphs alone were measured at about 1% (the
step is kernel-bound, not launch-bound).

## Model runners (src/model)

Each model has a hand-written forward pass on both cards: `model::Qwen4` (src/model/qwen4.cpp) and
`model::Nano` (src/model/nano.cpp). Both expose the same shape of interface:

- `reset()`, `position()`;
- `step(tokens, M, ...)`: M = 1..8 consecutive tokens of the one sequence, next token of every row;
- `prefill(tokens, n, next)`: a prompt in chunks of hundreds of rows, no logits; `next` is the token
  after the last one (the MTP layer pairs each row with its following token);
- `save_prefix()` / `restore_prefix()`: one prefix snapshot;
- `set_mtp()`, `spec_start()`, `spec_cycle()`: speculative decoding with the model's MTP layer.

### Qwen4-35B-A3B

40 layers on a hyper-connection residual of 4 streams (8192 wide): 30 Gated DeltaNet layers and 10
full-attention layers (every fourth) with a QSA token indexer; every layer has a 256-expert top-8 MoE
with a shared expert; layer 1 also has the PLE n-gram embedding. Per layer and rank in a decode step:

```
[layer 1] PLE (host-gathered n-gram rows, uploaded with the tokens)
attn hyper-connection mix (replicated)
GDN: GEMVs for qkv | z and a | b -> gdn_decode (conv, delta rule, gated norm) -> out_proj partial
  or attention: one GEMV for q+gate | k | v | indexer qk -> QSA select -> attention -> o_proj partial
all-reduce (fp32 partials -> bf16), combine fused with the next norm
mlp hyper-connection mix, router + shared expert, routed experts (moe_decode) -> bf16 partial
all-reduce, combine fused with the next layer's norm
final mixer -> lm_head (vocabulary half) -> candidates -> rendezvous -> sample
```

**Prefill** runs passes of up to 2 x `prefill_chunk` rows (default 1024) as two micro-batches that take
turns per layer (mixer A, mixer B, MoE A, MoE B), so one micro-batch computes while the other's partial
crosses on the copy queues. Projections run on the DPAS GEMM, the routed experts grouped by expert
(`moe_prefill`), the GDN in 64-token chunks, attention over the whole micro-batch with batched QSA
selection, and the PLE batched. `CROCINFER_PF_COPY=0` falls back to kernel all-reduces on the compute queues.

### NemoChonk-Nano-95B-A7B

40 blocks on 3 wide-residual streams: 32 Gated DeltaProduct mixers and 8 sparse-MQA mixers with a DSA
indexer (top 2048 positions); 28 blocks have a latent MoE (512 MXFP4 experts, top 10), 4 a dense FFN
and 8 no FFN. The MoE is a "shortcut" MoE: its router and routed experts read the streams before the
block's mixer. The runner uses that to put the routed experts before the mixer's exchange, so a block
needs at most two all-reduces:

```
phase A: residual reads (mixer input; shortcut input for MoE blocks)
         MoE: router + latent down-projection, top-10, this rank's half of the experts -> latent partial
         mixer: GDP (12 heads) or sparse MQA (8 query heads) -> wo partial
         one all-reduce of [mixer partial | latent partial]
phase B: write the mixer output, read the FFN input
         MoE: norm of the latent sum -> this rank's half of up_proj, + shared expert (MXFP8)
         or dense FFN (MXFP8, clamped ReLU^2)
         all-reduce
phase C: write the FFN output, fused with the next block's reads (or the final readout)
readout -> lm_head (vocabulary half) -> candidates -> rendezvous -> sample
```

**Prefill** runs passes of up to 3 x `prefill_chunk` rows (default 1024) through all 40 blocks: BF16
projections on the DPAS GEMM, MXFP8 projections dequantised (exactly) to a BF16 buffer for the same
GEMM, the chunked GDP kernel, the MXFP4 experts grouped by expert on DPAS, and sparse-MQA scoring in
passes of 128 rows. Each block runs in three phases: A (reads, routed experts, mixer), B (mixer write,
FFN) and C (FFN write fused with the next block's reads). The phases end and start at the two
all-reduces. A pass runs as up to three micro-batches that take turns per phase (A of each, then B of
each; C of each opens the next block), so that the others compute while one's partial crosses on
`rt::CopyExchange`. A pass longer than `prefill_chunk` splits on the chunk grid (`prefill_chunk` rows
at a time, then the rest), so a long prompt gives the same bits as without micro-batches. A shorter
pass splits in halves once each half has 256 rows. A pass that stays whole uses kernel all-reduces.
Measured on an 8K prompt: one micro-batch 2843 tok/s, two 3914, three 4427; with all transfers
removed (wrong results, a bound) 5002. The third micro-batch costs about 175 MB per card. Switches:
`CROCINFER_PF_COPY=0` (kernel all-reduces throughout), `CROCINFER_PF_MBS=1..3` (default 3),
`CROCINFER_PF_SPLIT_SHORT=0`, `CROCINFER_PF_MIN_SPLIT`. With MTP on, the MTP layer then runs
teacher-forced over each micro-batch to fill its own caches.

### Speculative decoding and roll-back

Both models carry their own MTP layer, with KV and indexer caches of its own. A verify step runs
[last token | drafts] as one step of M = 1 + k rows; the longest prefix of drafts the model agrees with
is kept, plus the model's own next token. Attention KV, indexer keys and pooled blocks are positional
(row t = position t), so rejected rows are simply overwritten later. Only the recurrent states need
roll-back: during a verify step the GDN / GDP kernels also write the state after every row, and the
state after the last accepted row is copied back.

- **Qwen4**: acceptance and roll-back are device kernels inside the verify graph (GDN recurrent and conv
  states, and the PLE conv window), followed by the MTP layer on every row, which yields the first
  draft for the next cycle. Further drafts are one-row MTP steps (their own graph); the host reads
  each draft's probability and keeps drafting while the product of the MTP probabilities is at least
  0.95, and keeps a draft while it is at least 0.4 (at most 7 drafts, `--max-draft`).
- **Nano**: a fixed number of drafts per cycle (`--drafts`, 0..3, default 2; the checkpoint's MTP
  depth is 3, one layer applied repeatedly). Depths 2 and up run one-row MTP steps from the previous
  depth's output hidden; all drafts come from the MXFP8 copy of `lm_head`. The host compares the verify step's tokens with
  the drafts, copies the GDP states of the accepted row back, then rewrites the MTP cache rows of the
  accepted positions teacher-forced with the target's hidden states, which also gives the next first
  draft. Single-row MXFP8 projections use the same XMX kernel as multi-row ones, so a row's sums have
  the same bits in a plain step and in a verify step: greedy output with speculation is bit-identical
  to plain decoding.

With sampling, each verify row keeps its draft d with probability p(d) under the request's sampling
distribution and otherwise samples that distribution without d (exact speculative sampling for a
point-mass draft), so the output is distributed as plain sampling.

### Prefix snapshot

`save_prefix()` copies the recurrent state at the current position into device memory: for Qwen4 the
GDN recurrent and conv states of the 30 GDN layers plus the PLE conv window and token context (about
31 MB per card), for Nano the GDP recurrent and conv states (about 14 MB per card) and the last final
hidden. Because the caches are positional, restoring the snapshot is all it takes to continue from that
position. There is one snapshot per slot.

### Slots and batched decoding (Nano)

`NanoOptions::slots` (1..8) holds several sequences at once. Every slot has its own MQA, indexer and
MTP caches (`capacity` positions each), GDP recurrent and conv states, prefix snapshot, and the
host-side position, MTP and sampler state; the per-sequence pointers of the ranks are bound to the
selected slot (`select()`), so `prefill`, `step`, the snapshot and speculative decoding work on it as
on a single sequence. The decode SYCL graphs are keyed by slot as well, since they hold its pointers.

`step_batch(slots, tokens, B, out, sp)` runs one decode row of each of B different slots: the
projections, the routed experts, the shared experts and the lm_head take all B rows (the weights are
read once), while the GDP and sparse-MQA cores run per row on that row's slot, its state, cache and
position. The rows' sampling settings are in the input block (`LmRowParams`), and a row's random
draw depends on its slot's seed and step only, so a request gives the same tokens batched or alone
(`crocinfer-run --batch-check`). A step of 4 rows takes 13.8 ms against 9.15 ms for one (290 tok/s in
all at short contexts), 8 rows 19.8 ms (404 tok/s). Batched rows write no MTP rows; a slot that
drafts again afterwards first takes a step of its own (`spec_start` needs the final hidden of its
last step, which the ranks' `fin` buffer holds only for the slot that ran last).

### Images

src/vision decodes and preprocesses images on the CPU (`data:` URLs; PNG, JPEG, GIF, BMP).

- **Qwen4.** The vision tower (src/model/qwen4_vision.cpp) runs on both cards, each into its own
  feature buffer. The features replace the image-pad embeddings during prefill, and
  `set_image_layout()` writes the M-RoPE positions of the image slots.
- **Nano.** The Pixtral-style encoder (src/model/nano_vision.cpp, 30 blocks of width 2048, 3.3 GB of
  BF16) is not packed: at 500K context the cards have no room for it. Its weights stay in pinned host
  memory, transposed at startup from the checkpoint; the server reads them (parallel preads,
  `NanoVisionWeights::read`) on a thread of its own while the language model loads, which leaves
  about 1.5 s of its own on the load. Per image they are copied to card 0 matrix by
  matrix through four 25 MB slots on a second queue (the copy engine), overlapping the previous
  matrices' GEMMs. The activations (up to 325 MB for a 1540 x 1540 image) borrow card 0's MQA and MoE
  prefill workspaces, which are idle between requests (`Nano::rank0_scratch()`; the MQA one is zeroed
  again afterwards). The features land in host memory and `Nano::set_embed_spans()` makes every
  embedding upload (prefill rows, decode steps, MTP rows for the token after theirs) take them for the
  [IMG] positions. Encoding takes about 0.25 s for a typical image (the weight copy is the floor) and
  1.5 s for the largest. The math is in [NANO_ARCH.md](NANO_ARCH.md#15-vision-encoder).

## Server (src/server)

`crocinfer-serve` (src/server/serve.cpp) is an OpenAI-compatible HTTP/1.1 server: one thread per
connection, one request per connection, complete responses or server-sent events over chunked
encoding. It binds `127.0.0.1` by default; an optional API key guards the `/v1` routes, and `/metrics`
reports Prometheus counters.

One engine thread runs the model for every request through an `Engine` interface: `reset`,
`position`, `prefill`, `step`, the slots (`slots`, `select`, `step_batch`), plus capabilities a runner
may report: prefix snapshots, speculative decoding (`spec_begin`, `spec_start`, `spec_cycle`) and
image input. `Qwen4Engine` (one slot) and `NanoEngine` (`--parallel` slots) adapt the two runners. A
request thread renders and tokenizes, queues a job and passes the tokens that come back to its output
parsers; the engine thread (`Server::work`) goes round:

1. Admit queued jobs into free slots: the slot whose snapshot the prompt extends the furthest (its
   tokens and images), else the least recently used. Restore that snapshot or `reset()`, and encode
   the images that still have to run (one prompt with images at a time: they share one feature
   buffer).
2. Run the oldest unfinished prompt (all but its last token): all of it when no request decodes,
   else a slice of `--prefill-slice` tokens (1024) between decode steps, so that streams keep going
   (a 30K prompt then runs at about 3200 tok/s instead of 4400, and the others pause up to 0.3 s).
   At its end save the slot's snapshot and step the last prompt token, which samples the first token.
3. One decode step of every decoding request: `step_batch` for two or more, `step` for one. A
   request alone (nothing else running or admissible) decodes in speculative cycles instead (or one
   token per step with `--spec 0`).

A request ends at end of turn, `max_tokens`, the capacity or a client disconnect, which frees its
slot at the next round.

Generated tokens go through output parsers that follow vLLM's: for Qwen4 the reasoning split at
`</think>` and the XML tool-call parser ported from the checkpoint's `qwen4_detector.py`
(src/server/text_stream.h, tool_parser.h); for Nano the `[THINK]` / `[TOOL_CALLS]` parser of vLLM's
Mistral parsers (src/server/mistral_parser.h). Stop strings are held back until they can no longer
match. The parsers are checked against the reference implementations by tests/*_check.py.

The Anthropic Messages and OpenAI Responses endpoints (src/server/api_adapters.h) are not separate
pipelines. The request is translated into a chat completions body that asks for a stream with usage
in every chunk, the chat handler runs it, and its `Response` is a `Relay` that feeds each streamed
chunk to a writer: Anthropic's content blocks and events, or the Responses items and events, sent on
as they come or assembled into one reply. Rendering, prefix reuse, reasoning and tool-call parsing
are therefore shared, and tests/test_api_adapters.cpp checks the translation and both writers on the
CPU.

## Adding a model

There is no generic graph executor: a model is a hand-written forward pass. What a new model costs:

1. **A pack plan** that names, splits and lays out every source tensor for the kernels that will read
   it (src/tools/pack_plan.cpp and nano_pack_plan.cpp are the examples; about 400-600 lines each), and
   the model detection in src/tools/pack.cpp.
2. **Kernels** for every op the existing ones do not cover, each with a CPU-reference test. For Nano
   this was most of the work: GDP (decode and chunked), sparse MQA with the DSA indexer, the MXFP4
   latent MoE (decode and prefill), the MXFP8 GEMV and the wide-residual glue, about 7,000 lines with
   their pack plan, check tool, chat renderer and output parser.
3. **A runner** in src/model (qwen4.cpp is about 1,800 lines, nano.cpp about 1,100): weight binding,
   caches, states and scratch for the chosen capacity; a `step()` for M <= 8 that records into a graph
   (everything step-dependent read on the device, both ranks meeting only at all-reduce sites); a
   chunked `prefill()`; snapshots; and, if the model has draft layers, the speculative loop with its
   roll-back.
4. **A reference** to check against layer by layer: a CPU exporter in ref/ that dumps activations,
   and a check tool (`crocinfer-run --oracle`, `crocinfer-nano-check`).
5. **Serving**: tokenizer and chat rendering in src/tokenizer, an `Engine` adapter, and the reasoning
   and tool-call parsers for the model's output format.

The split must also fit the model into 2 x 32 GB with room for its caches at the wanted context.

## Design limits

- **Few sequences.** Nano decodes up to 8 requests at once (`--parallel`), each in a slot with
  caches for `--capacity` positions allocated at load (no paging: the slots split the cards' room);
  Qwen4 one. Further requests queue. One prefix snapshot per slot. A step runs at most 8 rows
  (Qwen4 at most 7 drafts, Nano 3), and batched requests decode without drafts.
- **Two B70s, or one for Qwen4.** Nano runs with world size 2 only (`rt::kWorld`, its split rules,
  the exchanges). Qwen4 also runs on one card from `--world 1` packs (MXFP4 experts to fit): its
  per-card dimensions follow the world, and one card has no all-reduce. The packs decide the count.
- **AOT for bmg-g31.** Kernels are compiled ahead of time for `bmg-g31` (CMakeLists.txt,
  `CROCINFER_AOT_DEVICES`). `-DCROCINFER_AOT_DEVICES=bmg-g31,bmg-g21` adds Battlemage G21 (Arc Pro B60,
  Arc B580) binaries; that build runs on the B70 but has never run on a G21 card, and the kernels are
  tuned for the B70. Other GPUs are not supported.
- **Hand-written per-model forward passes.** Only Qwen4-35B-A3B-FP8 and NemoChonk-Nano-95B-A7B are
  supported, each from its official checkpoint through its own pack plan, kernels and runner.
- **Context:** up to 262144 tokens for Qwen4 and 1048576 + 1024 for Nano (`--capacity`, a multiple of
  64); the caches are allocated for the capacity at load. Nano's caches take about 7 KB per token on
  each card (8 sparse MQA blocks at 660 B, the MTP block at 1156 B, scores scratch), so two B70s
  hold about 512K of it next to the weights: one request of 513024 tokens, or for example 4 of
  128000.
- **API:** no `logprobs`, no `n > 1`, no structured output; images only as `data:` URLs.
