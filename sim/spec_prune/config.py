# SPDX-License-Identifier: Apache-2.0
"""Cost profiles for the draft pruning simulator, with their sources.

All times are per verify step on rank 0 of TP=2 (both cards run the same
schedule). A step with schedule j_l (drafts still computed at MoE layer l,
M_l = j_l + 1 rows) costs

    t_fixed                                   non-MoE work at M=1
  + sum_l moe_us(D_l, M_l) / 1000             D_l = distinct experts of rows 0..j_l
  + sum_l verify_extra_ms[M_l] / n_layers     non-MoE cost of the extra rows
  + draft_ms              (if the drafter ran)
  + acc_ms * accepted     (per accepted draft: drafter context K/V, state commit)
  + decision_us * decisions / 1000

Measured numbers come from the qwen4-xpu plugin runs of 2026-12-04/05
(lang_bench.py logs, unitrace, moe_bench8.py) and the phase 0 notes in
bench/baselines/RESULTS.md.
"""

from dataclasses import dataclass, field

import numpy as np

N_LAYERS = 40
TOPK = 8
MAX_DRAFTS = 7

# ---------------------------------------------------------------------------
# Measured end-to-end numbers (vLLM, TP=2, XPU graphs FULL_DECODE_ONLY, greedy,
# 300 tokens, lang_bench prompts en_story / zh_story / code_rbtree).
# (k, lang) -> (tok/s, acceptance length AL = tokens per step)
MEASURED = {
    (0, "en"): (89.0, 1.0), (0, "zh"): (89.0, 1.0), (0, "code"): (89.0, 1.0),  # logs-moe.txt
    (2, "en"): (117.6, 1.71), (2, "zh"): (102.4, 1.47), (2, "code"): (173.5, 2.59),  # logs-dflash2.txt
    (3, "en"): (115.9, 1.79), (3, "zh"): (96.7, 1.47), (3, "code"): (194.4, 3.14),  # logs-dflash3.txt
    (7, "en"): (96.8, 1.95), (7, "zh"): (71.8, 1.42), (7, "code"): (197.7, 4.24),  # logs-dflash7.txt
}
# Production entry (vLLM v0.33 image, DFlash2 x3, through the API, 2026-12-04).
PRODUCTION_K3 = {"en": 116.0, "zh": 94.0, "code": 200.0}
# Distinct routed experts per MoE layer at M=8 verify (QWEN4_XPU_DFLASH_DEBUG
# counter): zh ~26, code ~32, mixed run 32-33 (logs-moe-overlap.txt). en is
# not measured separately; 29 is assumed. Only used for the calibration fit
# before real traces exist.
DISTINCT_M8 = {"en": 29.0, "zh": 26.0, "code": 32.0}

# ---------------------------------------------------------------------------
# vLLM today: MoE per layer and card.
#   M=1: unitrace rank 0, MoE ~1.55 ms / 40 layers = ~38 us (8 experts).
#   M<=4 runs the per-row Triton kernel (qwen4_xpu/moe_decode.py, no expert
#   dedup): moe_bench8.py M=2 52 us, M=4 85 us -> 22.3 + 15.7 * M.
#   M>4 falls back to the cutlass grouped GEMM (XpuFusedMoe, dedups experts):
#   124-133 us at the realistic 26-32 distinct experts, floor ~85 us
#   -> 79 + 1.65 * D.
VLLM_MOE_ROW = (22.3, 15.7)
VLLM_MOE_GROUPED = (79.0, 1.65)
VLLM_MOE_ROW_MAX_M = 4
VLLM_STEP_M1_MS = 1000.0 / 89.0  # 11.24 ms, no speculation


def vllm_moe_us(D, M):
    D = np.asarray(D, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    row = VLLM_MOE_ROW[0] + VLLM_MOE_ROW[1] * M
    grouped = VLLM_MOE_GROUPED[0] + VLLM_MOE_GROUPED[1] * D
    return np.where(M <= VLLM_MOE_ROW_MAX_M, row, grouped)


def fit_vllm_residuals(distinct=DISTINCT_M8, measured=MEASURED):
    """Fit the non-MoE spec costs of vLLM from the measured step times.

    step(k, lang) - t(M=1) - [MoE(M) - MoE(1)] = R(M) + acc_ms * (AL - 1),
    least squares over k in {2, 3, 7} x {en, zh, code} for acc_ms, R(3), R(4),
    R(8). R(M) = draft_ms + verify_extra(M); the split assumes verify_extra
    grows linearly over M = 2..4 (R(4) - R(3) per row). Returns
    (draft_ms, acc_ms, verify_extra[0..8], rows) where rows lists the fit.
    """
    ks = (2, 3, 7)
    langs = ("en", "zh", "code")
    A, b, keys = [], [], []
    moe1 = N_LAYERS * vllm_moe_us(TOPK, 1) / 1000
    for k in ks:
        for lang in langs:
            tps, al = measured[(k, lang)]
            step = al / tps * 1000
            M = k + 1
            moe = N_LAYERS * vllm_moe_us(distinct[lang] if M > VLLM_MOE_ROW_MAX_M else 0, M) / 1000
            row = [al - 1.0] + [1.0 if M == m else 0.0 for m in (3, 4, 8)]
            A.append(row)
            b.append(step - VLLM_STEP_M1_MS - (moe - moe1))
            keys.append((k, lang, step))
    x, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
    acc_ms, r3, r4, r8 = x
    slope = r4 - r3
    draft_ms = r3 - 2 * slope
    vx = np.zeros(MAX_DRAFTS + 2)
    for M in range(2, 5):
        vx[M] = slope * (M - 1)
    vx[8] = r8 - draft_ms
    for M in range(5, 8):
        vx[M] = vx[4] + (vx[8] - vx[4]) * (M - 4) / 4
    fit = np.array(A) @ x
    rows = [(k, lang, step, step - bb + ff) for (k, lang, step), bb, ff in zip(keys, b, fit)]
    return float(draft_ms), float(acc_ms), vx, rows


# ---------------------------------------------------------------------------
@dataclass
class Profile:
    name: str
    t_fixed_ms: float  # non-MoE time of a step at M=1
    moe_kind: str  # "vllm" or "linear"
    moe_fixed_us: float = 0.0  # linear: per layer
    moe_expert_us: float = 0.0  # linear: per distinct expert (weight read)
    moe_slot_us: float = 0.0  # linear: per (row, top-k slot)
    verify_extra_ms: np.ndarray = field(default_factory=lambda: np.zeros(MAX_DRAFTS + 2))
    draft_ms: float = 0.0
    acc_ms: float = 0.0
    decision_us: float = 1.0
    n_layers: int = N_LAYERS
    note: str = ""

    def moe_us(self, D, M):
        if self.moe_kind == "vllm":
            return vllm_moe_us(D, M)
        D = np.asarray(D, dtype=np.float64)
        M = np.asarray(M, dtype=np.float64)
        return self.moe_fixed_us + self.moe_expert_us * D + self.moe_slot_us * M * TOPK

    def step_ms_nospec(self):
        return self.t_fixed_ms + self.n_layers * float(self.moe_us(TOPK, 1)) / 1000


def vllm_profile():
    draft_ms, acc_ms, vx, _ = fit_vllm_residuals()
    t_fixed = VLLM_STEP_M1_MS - N_LAYERS * float(vllm_moe_us(TOPK, 1)) / 1000
    return Profile(
        "vllm", t_fixed, "vllm", verify_extra_ms=vx, draft_ms=draft_ms, acc_ms=acc_ms,
        decision_us=0.0,
        note="vLLM today (graphs, cannot prune mid-forward; for calibration and as a "
             "what-if): fitted to 89 tok/s no-spec and DFlash2 k=2/3/7 step times")


# Planned engine (persistent kernel, both cards in one process):
# Dense bytes per card if every dense projection is FP8 (safetensors header
# scan of the FP8 checkpoint: BF16 dense ~4.59 GB, of which the 4 HC mixes
# 0.67 GB are replicated per card; the rest is TP-split) -> ~1.32 GB per card.
DENSE_BYTES_PER_CARD = 1.32e9
HBM_GBPS = 585.0  # measured B70 read bandwidth (xe2-microbench)
ALLREDUCE_US = 7.1  # host-USM all-reduce probe, 2 KiB (probes/usm_allreduce)
ALLREDUCES_PER_STEP = 82  # unitrace: LL all-reduce calls per token
ENGINE_MISC_MS = 0.30  # attention/GDN compute, sampling, norms (estimate)
# SYCL decode MoE (src/kernels/moe_decode.cpp): 33.8 us at M=1 for 8 experts
# = gate_up 17.8 + down 13.2 + sum 2.9 -> ~3.85 us per expert (1.5 MiB per
# card: 2048x512 + 256x2048 FP8) + ~3 us per layer.
ENGINE_MOE = dict(moe_fixed_us=3.0, moe_expert_us=3.85, moe_slot_us=0.05)
# Extra non-MoE cost per verified row in the engine: GDN must keep one
# recurrent state per draft position for rollback (30 GDN layers x 16 heads
# per card x 128x128 fp32 = 31 MB -> 53 us at 585 GB/s) plus attention and
# HC work on the row. Estimate; vary it with --per-row-us.
ENGINE_PER_ROW_US = 60.0
# DFlash2 drafter: 5 layers, 790 MB BF16; TP-split ~395 MB per card -> 0.68 ms
# at 585 GB/s plus the selector walk. Per accepted draft: drafter context K/V
# for one more token and the state commit (small).
ENGINE_DRAFT_MS = 0.8
ENGINE_ACC_MS = 0.02
ENGINE_DECISION_US = 1.0  # device-side check at a decision layer
G2_TOKS = 130.0  # plan gate G2: >= 130 tok/s without speculation


def _engine(name, t_fixed, per_row_us, note):
    vx = np.array([0.0] + [per_row_us * (M - 1) / 1000 for M in range(1, MAX_DRAFTS + 2)])
    return Profile(name, t_fixed, "linear", verify_extra_ms=vx, draft_ms=ENGINE_DRAFT_MS,
                   acc_ms=ENGINE_ACC_MS, decision_us=ENGINE_DECISION_US, note=note, **ENGINE_MOE)


def engine_floor_profile(per_row_us=ENGINE_PER_ROW_US):
    t_fixed = (DENSE_BYTES_PER_CARD / (HBM_GBPS * 1e9) * 1000
               + ALLREDUCES_PER_STEP * ALLREDUCE_US / 1000 + ENGINE_MISC_MS)
    return _engine("engine_floor", t_fixed, per_row_us,
                   "planned engine at the dense weight-read floor + 7 us all-reduces")


def engine_g2_profile(per_row_us=ENGINE_PER_ROW_US):
    moe1 = N_LAYERS * (ENGINE_MOE["moe_fixed_us"] + ENGINE_MOE["moe_expert_us"] * TOPK
                       + ENGINE_MOE["moe_slot_us"] * TOPK) / 1000
    t_fixed = 1000.0 / G2_TOKS - moe1
    return _engine("engine_g2", t_fixed, per_row_us,
                   "planned engine at gate G2 (130 tok/s no-spec), SYCL MoE as measured")


def all_profiles(per_row_us=ENGINE_PER_ROW_US):
    return [vllm_profile(), engine_g2_profile(per_row_us), engine_floor_profile(per_row_us)]
