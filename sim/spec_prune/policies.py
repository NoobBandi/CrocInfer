# SPDX-License-Identifier: Apache-2.0
"""Verify policies and their per-step cost.

Every policy returns (tokens[S], time_ms[S], kept[S]) where kept is the number
of drafts verified at the end of the forward pass.
"""

import numpy as np

from predict import AcceptModel, RouteFeatures


class Costs:
    """Per-step cost tables of one trace under one profile."""

    def __init__(self, tr, prof):
        self.tr, self.prof = tr, prof
        R = tr.ids.shape[2]
        M = np.arange(1, R + 1)[None, None, :]
        self.moe = prof.moe_us(tr.D, M) / 1000.0  # [S, L, R] ms, rows 0..j active
        self.vx_layer = prof.verify_extra_ms[1:R + 1] / prof.n_layers  # [R] ms per layer

    def subset(self, mask):
        c = object.__new__(Costs)
        c.tr, c.prof, c.vx_layer, c.moe = self.tr.subset(mask), self.prof, self.vx_layer, self.moe[mask]
        return c

    def schedule_time(self, jl, accepted, drafted=True, decisions=0):
        """jl [S, L]: drafts active at each layer (non-increasing)."""
        p = self.prof
        moe = np.take_along_axis(self.moe, jl[..., None], axis=2)[..., 0].sum(1)
        vx = self.vx_layer[jl].sum(1)
        return (p.t_fixed_ms + moe + vx + (p.draft_ms if drafted else 0.0)
                + p.acc_ms * accepted + p.decision_us * decisions / 1000.0)

    def fixed_tables(self):
        """tokens, time for every fixed k (k=0: no drafter at all): [S, J+1]."""
        tr, p = self.tr, self.prof
        S, L = tr.S, tr.L
        J = tr.J
        tok = np.zeros((S, J + 1))
        tim = np.zeros((S, J + 1))
        for k in range(J + 1):
            kk = np.minimum(k, tr.kmax)
            acc = np.minimum(tr.acc, kk)
            jl = np.broadcast_to(kk[:, None], (S, L))
            tok[:, k] = acc + 1
            tim[:, k] = self.schedule_time(jl, acc, drafted=k > 0)
        return tok, tim


def fixed(costs, k):
    tok, tim = costs.fixed_tables()
    return tok[:, k], tim[:, k], np.minimum(k, costs.tr.kmax)


def oracle(costs, iters=50):
    """Per-step best k knowing acceptance (k=0 skips the drafter): Dinkelbach
    on the run-level ratio sum(tokens) / sum(time)."""
    tok, tim = costs.fixed_tables()
    valid = np.arange(tok.shape[1])[None, :] <= costs.tr.kmax[:, None]
    r = tok[:, 0].sum() / tim[:, 0].sum()
    for _ in range(iters):
        obj = np.where(valid, tok - r * tim, -np.inf)
        k = obj.argmax(1)
        t = np.take_along_axis(tok, k[:, None], 1)[:, 0]
        m = np.take_along_axis(tim, k[:, None], 1)[:, 0]
        r_new = t.sum() / m.sum()
        if abs(r_new - r) < 1e-12:
            break
        r = r_new
    return t, m, k


def _expected_tokens(q, kmax):
    """[S, J+1]: 1 + sum_{i<=j} prod_{m<=i} q_m, for keeping j drafts."""
    S, J = q.shape
    q = np.where(np.arange(1, J + 1)[None, :] <= kmax[:, None], q, 0.0)
    alive = np.cumprod(q, axis=1)
    return np.concatenate([np.ones((S, 1)), 1 + np.cumsum(alive, axis=1)], axis=1)


def pruned(costs, q_at, layers, r, d_hist=None, charge_decisions=True):
    """Expected-value pruning of the draft tail.

    At each decision layer L (router of layer L already ran) keep the j <= j_cur
    maximising E[tokens | j] - r * E[time from layer L on | j]. q_at(L) gives
    the conditional acceptance [S, J]. Future MoE cost uses the distinct-expert
    count revealed so far (mean over layers <= L) or, with d_hist [R] (pre-
    forward pruning), a historical mean that ignores this step's routing.
    """
    tr, p = costs.tr, costs.prof
    S, L, R = tr.D.shape
    J = R - 1
    j_cur = tr.kmax.copy()
    jl = np.repeat(j_cur[:, None], L, axis=1)
    Mrow = np.arange(1, R + 1)[None, :]
    Dcum = np.cumsum(tr.D.astype(np.float64), axis=1) / np.arange(1, L + 1)[None, :, None]
    jj = np.arange(R)[None, :]
    for Lc in layers:
        q = q_at(Lc)
        etok = _expected_tokens(q, tr.kmax)
        n_after = L - Lc - 1
        if d_hist is None:
            now = costs.moe[:, Lc]
            future = n_after * p.moe_us(Dcum[:, Lc], Mrow) / 1000.0
        else:
            est = p.moe_us(np.broadcast_to(d_hist[None, :], (S, R)), Mrow) / 1000.0
            now, future = est, n_after * est
        rem = now + future + costs.vx_layer[None, :] * (L - Lc) + p.acc_ms * (etok - 1)
        obj = np.where(jj <= j_cur[:, None], etok - r * rem, -np.inf)
        j_cur = obj.argmax(1)
        jl[:, Lc:] = j_cur[:, None]
    acc = np.minimum(tr.acc, j_cur)
    decisions = len(layers) if charge_decisions else 0
    return acc + 1, costs.schedule_time(jl, acc, True, decisions), j_cur


# ---------------------------------------------------------------------------
# Policies that learn: fit on the training prompts, tune r there, run on the
# held-out prompt (leave one prompt out).
def _tune(run, base_r, alphas=(0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0), iters=4):
    """Pick r for run(r) -> (tok, time, kept) by fixed point x alpha grid on train."""
    best = None
    for a in alphas:
        r = base_r
        for _ in range(iters):
            tok, tim, _ = run(a * r)
            r = tok.sum() / tim.sum()
        if best is None or r > best[0]:
            best = (r, a * r)
    return best[1]


def prompt_folds(tr):
    """Leave-one-prompt-out test masks; None if there is only one prompt."""
    prompts = sorted(set(tr.prompt.tolist()))
    if len(prompts) < 2:
        return None
    return [tr.prompt == p for p in prompts]


class Folds:
    """Acceptance models fitted once per fold (profile independent), with their
    q tables on the train and test steps."""

    def __init__(self, tr, layers, rf=None):
        self.tr, self.layers = tr, list(layers)
        rf = rf or RouteFeatures(tr)
        tests = prompt_folds(tr) or [np.ones(tr.S, bool)]
        self.folds = []
        for test in tests:
            train = ~test if (~test).any() else test  # one prompt: fit and test on it
            f = {"train": train, "test": test}
            for part in ("train", "test"):
                f[part + "_tr"] = tr.subset(f[part])
                f[part + "_rf"] = rf.subset(f[part])
            conf = AcceptModel("conf").fit(f["train_tr"])
            route = AcceptModel("route", self.layers).fit(f["train_tr"], f["train_rf"])
            for part in ("train", "test"):
                t, r_ = f[part + "_tr"], f[part + "_rf"]
                f["q_conf_" + part] = conf.q(t)
                f["q_route_" + part] = {L: route.q(t, L, r_) for L in self.layers}
            f["d_hist"] = f["train_tr"].D.astype(np.float64).mean(axis=(0, 1))
            self.folds.append(f)


def _run_kind(kind, costs, q_conf, q_route, layers, d_hist, r):
    if kind == "pre_conf":
        return pruned(costs, lambda L: q_conf, [0], r, d_hist=d_hist, charge_decisions=False)
    if kind == "mid_conf":
        return pruned(costs, lambda L: q_conf, layers, r)
    if kind == "mid_route_hist":
        return pruned(costs, q_route.__getitem__, layers, r, d_hist=d_hist)
    if kind == "mid_route":
        return pruned(costs, q_route.__getitem__, layers, r)
    raise ValueError(kind)


def cross_validated(kind, folds, costs):
    """kind: pre_conf (literature: confidence, before the forward), mid_conf
    (confidence + routing-revealed cost), mid_route_hist (routing-learned
    acceptance, historical cost), mid_route (both). Returns full [S] arrays."""
    S = folds.tr.S
    tok, tim, kept = np.zeros(S), np.zeros(S), np.zeros(S, np.int64)
    for f in folds.folds:
        ctr = costs.subset(f["train"])
        run = lambda r, c=ctr: _run_kind(kind, c, f["q_conf_train"], f["q_route_train"],
                                         folds.layers, f["d_hist"], r)
        tk, tm = ctr.fixed_tables()
        r = _tune(run, (tk.sum(0) / tm.sum(0)).max())
        t, m, k = _run_kind(kind, costs.subset(f["test"]), f["q_conf_test"], f["q_route_test"],
                            folds.layers, f["d_hist"], r)
        tok[f["test"]], tim[f["test"]], kept[f["test"]] = t, m, k
    return tok, tim, kept
