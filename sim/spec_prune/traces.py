# SPDX-License-Identifier: Apache-2.0
"""Load verify-step traces (qwen4_xpu/spec_trace.py shards) or make synthetic ones.

Row convention: verify row 0 is the last accepted token, row j (1..7) is draft
j. Draft j is accepted iff the target's prediction at row j-1 equals it;
keeping drafts 1..j means computing rows 0..j and yields min(acc, j) + 1
tokens.
"""

import glob
import os
from dataclasses import dataclass

import numpy as np

SKIP_TAGS = ("warmup", "end", "untagged")


@dataclass
class Trace:
    acc: np.ndarray  # [S] accepted drafts of the 7-draft chain
    kmax: np.ndarray  # [S] drafts verified (normally 7)
    group: np.ndarray  # [S] language group (en / zh / code)
    prompt: np.ndarray  # [S] prompt tag
    ids: np.ndarray  # [S, L, R, topk] global expert ids, -1 = row absent
    w: np.ndarray  # [S, L, R, topk] router top-k weights
    feats: np.ndarray  # [S, L, R, 3] router entropy, top-1 prob, top-k mass
    conf: np.ndarray  # [S, J] selector softmax prob of the drafted token
    uprob: np.ndarray  # [S, J] drafter unary softmax prob (over the K candidates)
    margin: np.ndarray  # [S, J] selector top-1 minus top-2 prob
    match: np.ndarray  # [S] verify input equals the recorded drafts
    D: np.ndarray = None  # [S, L, R] distinct experts of rows 0..j (filled by finish())

    @property
    def S(self):
        return len(self.acc)

    @property
    def L(self):
        return self.ids.shape[1]

    @property
    def J(self):
        return self.conf.shape[1]

    def subset(self, mask):
        kw = {k: getattr(self, k)[mask] for k in self.__dataclass_fields__ if getattr(self, k) is not None}
        return Trace(**kw)

    def finish(self):
        self.D = prefix_distinct(self.ids)
        return self


def prefix_distinct(ids, n_experts=256):
    """D[s, l, j] = number of distinct experts over rows 0..j."""
    S, L, R, K = ids.shape
    mask = np.zeros((S, L, n_experts + 1), dtype=bool)
    D = np.zeros((S, L, R), dtype=np.int16)
    for r in range(R):
        x = ids[:, :, r, :].astype(np.int64)
        x = np.where((x < 0) | (x >= n_experts), n_experts, x)
        np.put_along_axis(mask, x, True, axis=2)
        D[:, :, r] = mask[:, :, :n_experts].sum(-1)
    return D


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def draft_confidence(sel, unary, cand, drafts):
    """Selector prob, unary prob and selector margin of each drafted token."""
    ps = _softmax(sel.astype(np.float64))
    pu = _softmax(unary.astype(np.float64))
    hit = cand == drafts[..., None]
    idx = np.where(hit.any(-1), hit.argmax(-1), ps.argmax(-1))
    conf = np.take_along_axis(ps, idx[..., None], -1)[..., 0]
    up = np.take_along_axis(pu, idx[..., None], -1)[..., 0]
    top2 = np.sort(ps, -1)[..., -2:]
    return conf, up, top2[..., 1] - top2[..., 0]


def load(trace_dir):
    files = sorted(glob.glob(os.path.join(trace_dir, "r0_*.npz")))
    if not files:
        raise FileNotFoundError(f"no r0_*.npz shards in {trace_dir}")
    parts = []
    for fn in files:
        z = np.load(fn)
        tag = str(z["tag"])
        if tag in SKIP_TAGS or ":" not in tag:
            continue
        group, prompt = tag.split(":", 1)
        S = len(z["accepted"])
        conf, up, margin = draft_confidence(z["sel_scores"], z["unary"], z["cand"], z["drafts"])
        parts.append(dict(
            acc=z["accepted"].astype(np.int64), kmax=z["ndraft"].astype(np.int64),
            group=np.array([group] * S), prompt=np.array([prompt] * S),
            ids=z["topk_ids"].astype(np.int16), w=z["topk_w"].astype(np.float32),
            feats=z["router_feats"].astype(np.float32), conf=conf, uprob=up, margin=margin,
            match=z["match"].astype(bool)))
    if not parts:
        raise ValueError(f"{trace_dir}: only warmup/untagged shards")
    tr = Trace(**{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    return tr.finish()


def synthetic(S=400, acc=None, L=40, J=7, topk=8, overlap=0.5, seed=0, groups=("syn",),
              prompts_per_group=3, signal=0.0):
    """Random trace. acc: int, array, or None (geometric from draft confidence).

    overlap: probability that a row's expert repeats one of row 0's experts.
    signal > 0 plants a routing signal: rejected drafts get higher router
    entropy and lower overlap with the previous row in every layer.
    """
    rng = np.random.default_rng(seed)
    R = J + 1
    conf = rng.beta(2, 2, size=(S, J))
    if acc is None:
        alive = np.cumprod(rng.random((S, J)) < conf, axis=1)
        acc_a = alive.sum(1)
    else:
        acc_a = np.broadcast_to(np.asarray(acc), (S,)).astype(np.int64).copy()
    ids = np.zeros((S, L, R, topk), dtype=np.int16)
    base = rng.integers(0, 256, size=(S, L, topk))
    for r in range(R):
        fresh = rng.integers(0, 256, size=(S, L, topk))
        rejected_row = (r >= acc_a + 1)[:, None, None]  # row r holds a rejected draft
        p_rep = overlap - (signal * 0.4 if signal else 0.0) * rejected_row
        rep = rng.random((S, L, topk)) < p_rep
        ids[:, :, r] = np.where(rep, base, fresh)
    feats = rng.random((S, L, R, 3)).astype(np.float32)
    if signal:
        bad = (np.arange(R)[None, :] >= acc_a[:, None] + 1)[:, None, :]
        feats[..., 0] += signal * bad
    n_prompts = len(groups) * prompts_per_group
    prompt_of = np.arange(S) * n_prompts // S
    tr = Trace(acc=acc_a, kmax=np.full(S, J), group=np.array([groups[p // prompts_per_group] for p in prompt_of]),
               prompt=np.array([f"p{p}" for p in prompt_of]), ids=ids,
               w=rng.dirichlet(np.ones(topk), size=(S, L, R)).astype(np.float32), feats=feats,
               conf=conf, uprob=conf, margin=conf, match=np.ones(S, bool))
    return tr.finish()
