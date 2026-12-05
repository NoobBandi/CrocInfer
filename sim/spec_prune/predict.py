# SPDX-License-Identifier: Apache-2.0
"""Acceptance predictors: per-draft conditional acceptance q_j = P(draft j
accepted | drafts < j accepted), from draft confidence alone or from draft
confidence plus routing revealed up to a MoE layer."""

import numpy as np


class LogReg:
    """L2-regularised logistic regression fitted by Newton/IRLS (numpy only)."""

    def __init__(self, l2=1.0, iters=30):
        self.l2, self.iters = l2, iters

    def fit(self, X, y):
        X = np.asarray(X, np.float64)
        y = np.asarray(y, np.float64)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        w = np.zeros(Z.shape[1])
        reg = np.full(Z.shape[1], self.l2)
        reg[0] = 1e-6
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            g = Z.T @ (p - y) + reg * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg)
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        self.w = w
        return self

    def predict(self, X):
        X = np.asarray(X, np.float64)
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        return 1 / (1 + np.exp(-np.clip(Z @ self.w, -30, 30)))


def auc(y, p):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks over ties
    ps = p[order]
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = y.sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------------------------------------------------------------------------
def conf_features(tr):
    """[S, J, F]: position one-hot, log selector prob, log unary prob, margin,
    log prob x position."""
    S, J = tr.conf.shape
    pos = np.broadcast_to(np.eye(J)[None], (S, J, J))
    lc = np.log(np.clip(tr.conf, 1e-6, 1))[..., None]
    lu = np.log(np.clip(tr.uprob, 1e-6, 1))[..., None]
    jj = (np.arange(1, J + 1) / J)[None, :, None]
    return np.concatenate([pos, lc, lu, tr.margin[..., None], lc * jj], axis=-1)


class RouteFeatures:
    """Routing features of draft j at MoE layer L, from layers <= L only.

    For rows a = j-1 (predicts draft j) and b = j (consumes draft j): router
    entropy, top-1 prob, top-k mass and top-1 renormalised weight, at layer L
    and averaged over layers <= L; the expert overlap of rows a and b; the
    number of experts row b adds to rows < b (novelty); entropy difference.
    """

    def __init__(self, tr):
        S, L, R, K = tr.ids.shape
        J = R - 1
        f = np.concatenate([tr.feats, tr.w.max(-1, keepdims=True)], axis=-1)  # [S, L, R, 4]
        a = f[:, :, :J]
        b = f[:, :, 1:]
        ov = np.zeros((S, L, J), np.float32)
        for j in range(J):
            x, y = tr.ids[:, :, j + 1], tr.ids[:, :, j]
            ov[:, :, j] = (x[..., :, None] == y[..., None, :]).any(-1).sum(-1) / K
        nov = (np.diff(tr.D.astype(np.float32), axis=2)) / K  # [S, L, J]
        per_layer = np.concatenate([a, b, ov[..., None], nov[..., None], (b[..., :1] - a[..., :1])], axis=-1)
        self.per_layer = per_layer  # [S, L, J, F]
        self.cum_mean = np.cumsum(per_layer, axis=1) / np.arange(1, L + 1)[None, :, None, None]

    def subset(self, mask):
        r = object.__new__(RouteFeatures)
        r.per_layer, r.cum_mean = self.per_layer[mask], self.cum_mean[mask]
        return r

    def at(self, L):
        return np.concatenate([self.per_layer[:, L], self.cum_mean[:, L]], axis=-1)


def _training_rows(tr, X):
    """Flatten [S, J, F] to the rows where draft j was reached (acc >= j-1)."""
    S, J, _ = X.shape
    j = np.arange(1, J + 1)[None, :]
    reach = (tr.acc[:, None] >= j - 1) & (j <= tr.kmax[:, None])
    y = (tr.acc[:, None] >= j)
    return X[reach], y[reach].astype(np.float64), reach


class AcceptModel:
    """Conditional acceptance model. kind='conf' or 'route' (conf + routing at layer L)."""

    def __init__(self, kind, layers=None, l2=1.0):
        self.kind, self.layers, self.l2 = kind, list(layers or []), l2

    def _X(self, tr, L=None, rf=None):
        Xc = conf_features(tr)
        if self.kind == "conf":
            return Xc
        rf = rf or RouteFeatures(tr)
        return np.concatenate([Xc, rf.at(L)], axis=-1)

    def fit(self, tr, rf=None):
        if self.kind == "conf":
            X, y, _ = _training_rows(tr, self._X(tr))
            self.models = {None: LogReg(self.l2).fit(X, y)}
        else:
            rf = rf or RouteFeatures(tr)
            self.models = {}
            for L in self.layers:
                X, y, _ = _training_rows(tr, self._X(tr, L, rf))
                self.models[L] = LogReg(self.l2).fit(X, y)
        return self

    def q(self, tr, L=None, rf=None):
        """[S, J] conditional acceptance probabilities usable at layer L."""
        key = None if self.kind == "conf" else L
        X = self._X(tr, L, rf)
        S, J, F = X.shape
        return self.models[key].predict(X.reshape(-1, F)).reshape(S, J)


def evaluate(folds, kind):
    """Held-out AUC and log loss per layer from a policies.Folds object.
    kind 'conf' -> {None: (auc, logloss)}; 'route' -> {L: (auc, logloss)}."""
    tr = folds.tr
    layers = [None] if kind == "conf" else folds.layers
    preds = {L: np.full((tr.S, tr.J), np.nan) for L in layers}
    for f in folds.folds:
        for L in layers:
            preds[L][f["test"]] = f["q_conf_test"] if kind == "conf" else f["q_route_test"][L]
    out = {}
    for L in layers:
        X = preds[L][..., None]
        p, y, _ = _training_rows(tr, X)
        out[L] = (auc(y, p[:, 0]), logloss(y, p[:, 0]))
    return out
