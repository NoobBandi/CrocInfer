# Mid-forward draft pruning: offline simulator

Decides whether "mid-forward draft pruning" is worth writing kernels for.

**The idea.** A graph-captured engine has to verify a fixed number of draft
tokens. A persistent kernel with device-side scheduling can stop computing the
tail draft positions in the middle of the verify pass. At MoE layer L the real
routing of every verified row is known. If the experts that a tail position
still needs in layers L..39 cost more than the value it is expected to add,
the kernel drops that position, and every position after it, from layer L on.

This is lossless. Attention is causal, so earlier rows are unaffected. Dropped
drafts are simply not verified, and acceptance stops at the last kept one.

The literature prunes or selects drafts before the forward pass: EcoSpec,
EVICT, SpecFit, MoE-Spec. Two signals are new here:

1. **Revealed cost.** Decode is memory-bound, so a verify step costs about
   one weight read per *distinct* expert. Once the routing is known, it shows
   how many new experts a tail row actually adds.
2. **Revealed acceptance.** Routing features at intermediate layers may
   predict that a draft will be rejected. The features tested are router
   entropy, top-1 probability, top-k mass and top-1 weight of rows j-1 and j,
   the expert overlap between those two rows, and the number of new experts
   row j adds.

## Data

The data comes from `qwen4_xpu/spec_trace.py` in the qwen4-xpu plugin. Set
`QWEN4_XPU_SPEC_TRACE` to enable it. `trace_run.py` runs DFlash2 with 7 drafts
(M=8), eager, in one of three language groups: en, zh or code.

For every verify step, rank 0 writes:

- the draft chain
- the selector's top-16 candidates, their scores and the unary logits
- the global top-k expert ids and weights of every row at all 40 MoE layers
- three router-logit summaries per row
- the number of accepted drafts

The drafter is causal, so the first k drafts of a 7-draft chain are exactly
the k-draft chain. Any k <= 7 can therefore be simulated by truncation.

## Policies

| Policy | What it does |
|---|---|
| fixed k = 0..7 | k = 0 means the drafter does not run at all |
| oracle | Knows the acceptance. Picks the best k per step, and k = 0 skips the drafter. Optimises the run-level ratio (Dinkelbach). This is the upper bound. |
| pre_conf | The literature baseline. Prunes once before the forward pass, using a logistic model of draft confidence (selector prob, unary prob, margin, position) and the historical distinct-expert cost. |
| mid_conf | Same confidence model, but re-decided every 4 MoE layers with the distinct-expert counts revealed so far. Tests signal 1 only. |
| mid_route_hist | Acceptance from a per-layer logistic model of confidence plus routing features, using historical cost. Tests signal 2 only. |
| mid_route | Both signals. |

All the pruning policies use the expected-value rule. At decision layer L they
keep the j <= j_cur that maximises

    E[tokens | j] - r * E[time from layer L on | j]

where E[tokens | j] = 1 + sum_{i<=j} prod_{m<=i} q_m. Choosing r this way
maximises tokens/s (Dinkelbach).

Learned policies are evaluated leave-one-prompt-out:

- the models are fitted on the other prompts,
- r is tuned there (fixed point times an aggressiveness grid),
- the policy is then run on the held-out prompt.

## Cost model (`config.py`)

    step = t_fixed + sum_l moe_us(D_l, M_l) + sum_l verify_extra(M_l)/40
         + draft_ms + acc_ms * accepted + decision_us * decisions

Here D_l is the number of distinct experts of the rows still active at layer l.

### vllm

This profile is today's engine. It cannot prune mid-forward, so it serves for
calibration and as a what-if.

- **No speculation:** 89 tok/s, i.e. 11.24 ms per step (lang_bench, graphs).
- **MoE per layer:**

  | Rows | Kernel | Cost | Source |
  |---|---|---|---|
  | M = 1 | — | 38 µs | unitrace rank 0: 1.55 ms over 40 layers |
  | M <= 4 | per-row Triton | 22.3 + 15.7·M µs | moe_bench8: M=2 52 µs, M=4 85 µs |
  | M > 4 | grouped GEMM | 79 + 1.65·D µs | 124-133 µs at 26-32 distinct experts |

- **Fitted terms:** `draft_ms`, `acc_ms` and `verify_extra(M)` are
  least-squares fitted to the measured DFlash2 step times (AL / tok/s) for
  k = 2, 3 and 7 and en/zh/code (logs-dflash{2,3,7}.txt). The fit is draft
  1.14 ms, 0.49 ms per accepted draft, and verify extra 0.26 ms per row up to
  M = 4, rising to 3.77 ms at M = 8. All 9 points are reproduced within 0.5%.
  `report.py` also replays the real traces at k = 0/2/3/7 against the
  measured tok/s and AL. The production k = 3 numbers (116/94/200) are shown
  for reference.

### engine_g2 and engine_floor

These model the planned engine.

- **MoE:** the measured SYCL decode kernel, 3 + 3.85·D + 0.05·slots µs per
  layer (33.8 µs at M = 1).
- **Extra rows:** 60 µs per extra verified row (`--per-row-us`). This is
  mostly the GDN state per draft position for rollback: about 31 MB per row
  per card.
- **Drafter:** 0.8 ms; 0.02 ms per accepted draft; 1 µs per decision layer.
- **engine_g2:** the dense part is set so that no-spec decode is 130 tok/s
  (plan gate G2).
- **engine_floor:** the dense part is at the weight-read floor:

  | Term | Value | Source |
  |---|---|---|
  | Dense weights | 1.32 GB per card in FP8 | safetensors header scan; HC mixes replicated |
  | Bandwidth | 585 GB/s | measured |
  | All-reduces | 82 × 7.1 µs | host-USM probe |
  | Misc | 0.3 ms | estimate |

  That gives about 222 tok/s with no speculation.

## Run

The simulator needs numpy (pytest for the tests). `run.sh` uses the host
python if it has numpy. Otherwise it runs a CPU-only container from
`IMAGE`, with no GPU devices and `--network none`.

```
cp -r <qwen4-xpu>/prof/spec-trace traces/      # traces/ and *.npz are git-ignored
./run.sh report.py --traces traces/spec-trace  # tables per language and profile
./run.sh report.py --synthetic                 # demo on a random trace with a planted signal
./run.sh -m pytest -q test_sim.py              # synthetic checks (all-accept, all-reject, bounds, ...)
```

`report.py` options:

| Option | Effect |
|---|---|
| `--layers every4` or `--layers 0,8,16` | Decision layers |
| `--per-row-us` | Engine cost of an extra row |
| `--decision-us` | Cost of one decision check |
| `--profiles vllm,engine_g2,engine_floor` | Which profiles to report |

## Reading the result

- **Pruning gain:** look at `mid_route` over `best fixed` and over
  `pre_conf`, in the engine profiles.
- **Predictor:** the held-out AUC table shows whether routing predicts
  rejection beyond draft confidence.
- **Which signal matters:** `mid_conf` against `mid_route_hist` separates the
  two signals.
- **Headroom:** the gap to `oracle` is what a perfect acceptance predictor
  would still add.
