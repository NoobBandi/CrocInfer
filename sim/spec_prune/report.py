# SPDX-License-Identifier: Apache-2.0
"""Print the draft pruning comparison for recorded traces.

    python3 report.py --traces traces/spec-trace
    python3 report.py --synthetic          # demo on a random trace
"""

import argparse
import sys

import numpy as np

import config
import traces as T
from policies import Costs, Folds, cross_validated, oracle, prompt_folds
from predict import evaluate

GROUPS = ("en", "zh", "code")
LANG_BENCH = {"en": "en_story", "zh": "zh_story", "code": "code_rbtree"}


def tps(tok, tim, mask):
    return 1000.0 * tok[mask].sum() / tim[mask].sum() if mask.any() else float("nan")


def groups_of(tr):
    gs = [g for g in GROUPS if (tr.group == g).any()]
    gs += sorted(set(tr.group.tolist()) - set(gs))
    return gs


def summary(tr):
    print("== Trace summary (7-draft chain)")
    J = tr.J
    print(f"{'group':6s} {'prompts':>7s} {'steps':>6s} {'AL@7':>5s}  cond. acceptance q1..q{J}"
          f"{'':18s} distinct experts/layer at j=0,1,3,7 (random)")
    rand = [256 * (1 - (1 - 8 / 256) ** (8 * (j + 1))) for j in (0, 1, 3, 7)]
    for g in groups_of(tr):
        m = tr.group == g
        acc = tr.acc[m]
        q = []
        for j in range(1, J + 1):
            reach = acc >= j - 1
            q.append((acc[reach] >= j).mean() if reach.any() else float("nan"))
        D = tr.D[m].astype(float).mean(axis=(0, 1))
        print(f"{g:6s} {len(set(tr.prompt[m])):7d} {m.sum():6d} {1 + acc.mean():5.2f}  "
              + " ".join(f"{x:.2f}" for x in q)
              + "   " + " ".join(f"{D[j]:4.1f}" for j in (0, 1, 3, 7))
              + "  (" + " ".join(f"{x:.0f}" for x in rand) + ")")
    bad = (~tr.match).sum()
    if bad:
        print(f"WARNING: {bad} steps whose verify input did not match the recorded drafts")
    print()


def calibration(tr):
    print("== Calibration of the vLLM profile")
    draft_ms, acc_ms, vx, rows = config.fit_vllm_residuals()
    print(f"fit on measured step times: draft {draft_ms:.2f} ms, per accepted draft {acc_ms:.2f} ms, "
          f"verify extra M=2..8 " + " ".join(f"{v:.2f}" for v in vx[2:]) + " ms")
    print("  " + "  ".join(f"k{k} {lang} {step:.1f}/{pred:.1f}ms" for k, lang, step, pred in rows))
    prof = config.vllm_profile()
    print("trace-based fixed-k throughput on the lang_bench prompts vs measured (sim / measured tok/s, AL):")
    for g, ptag in LANG_BENCH.items():
        m = tr.prompt == ptag
        if not m.any():
            continue
        sub = tr.subset(m)
        c = Costs(sub, prof)
        tok, tim = c.fixed_tables()
        cells = []
        for k in (0, 2, 3, 7):
            sim = 1000 * tok[:, k].sum() / tim[:, k].sum()
            meas, al = config.MEASURED[(k, g)]
            cells.append(f"k{k} {sim:6.1f}/{meas:6.1f} AL {tok[:, k].mean():.2f}/{al:.2f}")
        cells.append(f"(prod k3 {config.PRODUCTION_K3[g]:.0f})")
        print(f"  {g:5s} " + "  ".join(cells))
    print()


def predictor_quality(folds):
    if prompt_folds(folds.tr) is None:
        return
    print("== Held-out acceptance prediction (leave one prompt out; AUC / log loss of q_j over reached drafts)")
    conf = evaluate(folds, "conf")[None]
    route = evaluate(folds, "route")
    print(f"  draft confidence only : AUC {conf[0]:.3f}  logloss {conf[1]:.3f}")
    for L in folds.layers:
        print(f"  + routing to layer {L:2d}: AUC {route[L][0]:.3f}  logloss {route[L][1]:.3f}")
    print()


def policy_table(tr, prof, folds):
    layers = folds.layers
    gs = groups_of(tr)
    masks = [tr.group == g for g in gs] + [np.ones(tr.S, bool)]
    cols = gs + ["pooled"]
    c = Costs(tr, prof)
    tok, tim = c.fixed_tables()
    print(f"== Profile {prof.name}: {prof.note}")
    print(f"   no-spec {1000 / prof.step_ms_nospec():.1f} tok/s; t_fixed {prof.t_fixed_ms:.2f} ms, draft {prof.draft_ms:.2f} ms, "
          f"per accepted {prof.acc_ms:.2f} ms, decision {prof.decision_us:.1f} us x {len(layers)} layers")
    print(f"{'policy':16s}" + "".join(f"{x:>9s}" for x in cols) + "   kept drafts (pooled)")
    res = {}
    for k in range(tr.J + 1):
        res[f"fixed k={k}"] = (tok[:, k], tim[:, k], np.minimum(k, tr.kmax))
    best_k = int(np.argmax(tok.sum(0) / tim.sum(0)))
    res["best fixed"] = res[f"fixed k={best_k}"]
    for kind in ("pre_conf", "mid_conf", "mid_route_hist", "mid_route"):
        res[kind] = cross_validated(kind, folds, c)
    res["oracle"] = oracle(c)
    for name, (t, m, kept) in res.items():
        label = f"best fixed (k={best_k})" if name == "best fixed" else name
        print(f"{label:16s}" + "".join(f"{tps(t, m, mk):9.1f}" for mk in masks) + f"   {np.mean(kept):.2f}")
    ref = res["best fixed"]
    for name in ("pre_conf", "mid_conf", "mid_route", "oracle"):
        t, m, _ = res[name]
        gains = [tps(t, m, mk) / tps(ref[0], ref[1], mk) - 1 for mk in masks]
        print(f"  gain of {name:10s} over best fixed: " + "  ".join(f"{g_:+.1%}" for g_ in gains))
    t, m, _ = res["mid_route"]
    t0, m0, _ = res["pre_conf"]
    print("  gain of mid_route over pre_conf : "
          + "  ".join(f"{tps(t, m, mk) / tps(t0, m0, mk) - 1:+.1%}" for mk in masks))
    print()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="traces")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--layers", default="every4", help="decision layers: every<N> or a comma list")
    ap.add_argument("--per-row-us", type=float, default=config.ENGINE_PER_ROW_US)
    ap.add_argument("--profiles", default="vllm,engine_g2,engine_floor")
    ap.add_argument("--decision-us", type=float, default=None)
    a = ap.parse_args(argv)
    if a.synthetic:
        tr = T.synthetic(S=900, groups=GROUPS, signal=0.5, overlap=0.6)
    else:
        tr = T.load(a.traces)
    L = tr.L
    layers = (list(range(0, L, int(a.layers[5:]))) if a.layers.startswith("every")
              else [int(x) for x in a.layers.split(",")])
    summary(tr)
    if not a.synthetic:
        calibration(tr)
    folds = Folds(tr, layers)
    predictor_quality(folds)
    for prof in config.all_profiles(a.per_row_us):
        if prof.name not in a.profiles.split(","):
            continue
        if a.decision_us is not None:
            prof.decision_us = a.decision_us
        policy_table(tr, prof, folds)


if __name__ == "__main__":
    sys.exit(main())
