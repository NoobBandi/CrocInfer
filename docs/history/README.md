# Development history

These files are development logs, kept for the reasoning and the measurements behind the current
design. Each was written while the work went on: numbers are what was measured at the time, on the
code of the time, and later changes may have moved them (the current figures are in the top-level
README). They also describe plans, kernels that were tried and dropped, and open items that may since
have been done. For how the engine works now, read [../ARCHITECTURE.md](../ARCHITECTURE.md).

- [ROADMAP.md](ROADMAP.md): the Qwen4-35B-A3B port, phases P1 (correctness) to P5 (server, prefill,
  256K context, images), with the gates, ablations and profiles of each step.
- [NANO_PLAN.md](NANO_PLAN.md): the plan for the NemoChonk Nano port (P6): checkpoint facts, per-card
  budget, decode cost floor, order of work.
- [moe-verify-dedup.md](moe-verify-dedup.md): design and measurements of the expert-deduplicated MoE
  kernel for speculative verify batches (`moe_decode_dedup`; the Qwen4 runner calls `moe_decode`).
