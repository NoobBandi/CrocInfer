# SPDX-License-Identifier: Apache-2.0
"""Synthetic-trace checks where the right answer is known. Run: python3 -m pytest
(or python3 test_sim.py)."""

import numpy as np

import config
import traces as T
from policies import Costs, Folds, cross_validated, fixed, oracle, pruned
from predict import LogReg, auc, evaluate

PROFILES = config.all_profiles()


def thr(t, m):
    return t.sum() / m.sum()


def test_nospec_matches_measured():
    p = config.vllm_profile()
    assert abs(1000 / p.step_ms_nospec() - 89.0) < 1e-6
    assert abs(1000 / config.engine_g2_profile().step_ms_nospec() - config.G2_TOKS) < 1e-6


def test_vllm_fit_reproduces_measured_step_times():
    _, acc_ms, vx, rows = config.fit_vllm_residuals()
    for k, lang, step, pred in rows:
        assert abs(pred - step) / step < 0.03, (k, lang, step, pred)
    assert 0 < acc_ms < 1.5 and np.all(np.diff(vx[1:]) >= -1e-9)


def test_prefix_distinct():
    tr = T.synthetic(S=50)
    assert (tr.D[:, :, 0] <= 8).all() and (np.diff(tr.D, axis=2) >= 0).all()
    ids = np.zeros((1, 1, 3, 8), np.int16)
    ids[0, 0, 0] = np.arange(8)
    ids[0, 0, 1] = np.arange(4, 12)
    ids[0, 0, 2] = -1
    assert T.prefix_distinct(ids)[0, 0].tolist() == [8, 12, 12]


def test_truncation_tokens():
    tr = T.synthetic(S=200, seed=3)
    c = Costs(tr, PROFILES[0])
    tok, _ = c.fixed_tables()
    for k in range(8):
        assert np.array_equal(tok[:, k], np.minimum(tr.acc, k) + 1)


def test_all_accept_oracle_equals_fixed7():
    tr = T.synthetic(S=120, acc=7, seed=1)
    for p in PROFILES:
        c = Costs(tr, p)
        t7, m7, _ = fixed(c, 7)
        to, mo, k = oracle(c)
        assert (k == 7).all(), p.name
        assert np.isclose(thr(to, mo), thr(t7, m7))


def test_all_reject_oracle_equals_fixed0():
    tr = T.synthetic(S=120, acc=0, seed=2)
    for p in PROFILES:
        c = Costs(tr, p)
        t0, m0, _ = fixed(c, 0)
        to, mo, k = oracle(c)
        assert (k == 0).all(), p.name
        assert np.isclose(thr(to, mo), thr(t0, m0))


def test_oracle_bounds_everything():
    tr = T.synthetic(S=600, seed=4, groups=("a", "b"), signal=0.5)
    folds = Folds(tr, range(0, 40, 8))
    for p in PROFILES:
        c = Costs(tr, p)
        best = thr(*oracle(c)[:2])
        for k in range(8):
            assert thr(*fixed(c, k)[:2]) <= best + 1e-12
        for kind in ("pre_conf", "mid_conf", "mid_route"):
            t, m, _ = cross_validated(kind, folds, c)
            assert thr(t, m) <= best + 1e-12, (p.name, kind)


def test_pruning_extremes():
    tr = T.synthetic(S=200, seed=5)
    c = Costs(tr, PROFILES[1])
    q = np.full((tr.S, tr.J), 0.5)
    # r = 0: time is free, keep everything -> fixed 7 plus decision cost
    t, m, kept = pruned(c, lambda L: q, [0, 20], 0.0)
    t7, m7, _ = fixed(c, 7)
    assert (kept == 7).all() and np.array_equal(t, t7)
    assert np.allclose(m - m7, 2 * c.prof.decision_us / 1000)
    # r huge: drop all drafts at layer 0, but the drafter already ran
    t, m, kept = pruned(c, lambda L: q, [0], 1e9, charge_decisions=False)
    t0, m0, _ = fixed(c, 0)
    assert (kept == 0).all() and np.array_equal(t, t0)
    assert np.allclose(m - m0, c.prof.draft_ms)


def test_mid_forward_drop_saves_only_later_layers():
    tr = T.synthetic(S=10, acc=0, seed=6)
    c = Costs(tr, PROFILES[2])
    q = np.zeros((tr.S, tr.J))
    _, m_late, _ = pruned(c, lambda L: q, [30], 1e9, charge_decisions=False)
    _, m_early, _ = pruned(c, lambda L: q, [0], 1e9, charge_decisions=False)
    _, m7, _ = fixed(c, 7)
    assert (m_early < m_late).all() and (m_late < m7).all()
    jl = np.zeros((tr.S, tr.L), np.int64)
    jl[:, :30] = 7
    assert np.allclose(m_late, c.schedule_time(jl, np.zeros(tr.S), True))


def test_logreg_and_auc():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 2))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2 * x[:, 0])))).astype(float)
    m = LogReg(l2=0.1).fit(x, y)
    assert abs(m.w[1] / 1.0 - 2 * x[:, 0].std()) < 0.3 and abs(m.w[2]) < 0.15
    assert abs(auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) - 1) < 1e-12
    assert abs(auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-12


def test_planted_routing_signal_is_found():
    tr = T.synthetic(S=800, seed=7, groups=("a", "b"), signal=1.0)
    folds = Folds(tr, [8])
    conf = evaluate(folds, "conf")[None][0]
    route = evaluate(folds, "route")[8][0]
    assert route > conf + 0.05, (conf, route)


def test_no_signal_routing_does_not_help_much():
    tr = T.synthetic(S=800, seed=8, groups=("a", "b"), signal=0.0)
    folds = Folds(tr, [8])
    conf = evaluate(folds, "conf")[None][0]
    route = evaluate(folds, "route")[8][0]
    assert route < conf + 0.03, (conf, route)


if __name__ == "__main__":
    import sys

    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
