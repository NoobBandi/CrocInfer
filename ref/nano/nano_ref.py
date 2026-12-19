# SPDX-License-Identifier: Apache-2.0
"""CPU fp32 reference of NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano): the text model and
its 3-deep MTP head, written from Mistral's vLLM implementation (mistral_large5/nvidia/*).

The architecture and every formula used here are in docs/NANO_ARCH.md; this file follows it
op by op. Normally started through ref/nano/run.sh (docker, CPU only).

Design:
  * Weights are read lazily with pread (no mmap, so the page cache does not count toward the
    RSS) on first use and kept as bf16-exact tensors: BF16 weights as stored, MXFP8 weights
    (those with a `qscale_weight`) quantized to e4m3 with their stored UE8M0 scale and
    dequantized again (what vLLM serves), MXFP4 routed experts dequantized per expert on
    demand into a small LRU. All math is fp32 (each bf16 matrix is upcast chunk by chunk).
  * Prefill and decode are different code paths on purpose: the GDP mixer runs the chunked
    (WY / UT-transform) form for prompts and the token recurrence for decode, sparse MQA runs
    a dense masked softmax for prompts and an index gather for decode, the conv runs on the
    whole window or on its 3-row state. Their agreement is one of the checks.
  * All per-request state is explicit (`State`): GDP conv + recurrent states, MQA K/V and
    indexer key caches, the position. `--mode check` compares prefill, chunked prefill and pure
    step-by-step decode over the same tokens.
  * Optional emulation of the fp8 parts of the official CUDA serving path (--emulate-fp8):
    dynamic MXFP8 activations of the MXFP8 linears and of the experts, the FP8 sparse-MQA KV
    cache and the FP8 indexer. Off by default.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import struct
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

EOS_ID = 2
THINK_ID, END_THINK_ID = 34, 35
PROMPTS = {
    "en": "Explain why the sky is blue in three sentences.",
    "zh": "請用三句話解釋天空為什麼是藍色的。",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively.",
}
SYSTEM = "You are a helpful assistant."


def _long_prompt():
    """A needle-in-a-haystack prompt of ~3.7K tokens, so the indexer's top-2048 really drops
    positions (needle near the start, question at the end)."""
    filler = ("The archive room held shelves of ledgers about grain prices, river levels and "
              "the weather of each season, copied by hand and rarely read. ")
    parts = [filler * 3, "Note for later: the passcode for the blue cabinet is 7419. "]
    parts += [f"Ledger {i}: " + filler * 2 for i in range(60)]
    parts.append("What is the passcode for the blue cabinet? Answer with the number only.")
    return "".join(parts)


PROMPTS["long"] = _long_prompt()

# --------------------------------------------------------------------------------------------
# Config


class Block:
    """One decoder block: a mixer sublayer plus at most one FFN sublayer of the pattern."""

    def __init__(self, idx, mixer, ffn, subs, has_indexer):
        self.idx = idx
        self.mixer = mixer  # "gdp" | "attn"
        self.ffn = ffn  # "none" | "dense" | "moe"
        self.subs = subs  # checkpoint sublayer indices (layers.<i>.*) of this block
        self.has_indexer = has_indexer

    def __repr__(self):
        return f"B{self.idx:02d}({self.mixer},{self.ffn},subs={self.subs})"


class Cfg:
    def __init__(self, p):
        self.D = p["dim"]
        self.eps = p["norm_eps"]
        self.vocab = p["vocab_size"]
        self.n_heads = p["n_heads"]
        self.head_dim = p["head_dim"]
        assert p["n_kv_heads"] == 1 and p["nope"] == "nope" and not p["tied_embeddings"]
        self.ffn_hidden = p["hidden_dim"]
        self.clamp = float(p["squared_relu_tanh_clamp_scale"])
        assert p["ffn_type"] == "squared_relu"
        g = p["gdp"]
        self.g_heads, self.g_dk, self.g_dv = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"]
        self.g_conv, self.g_hh = g["conv_kernel_size"], g["num_householder"]
        assert g["n_v_heads"] == g["n_qk_heads"] and g["output_gate"] == "mamba2"
        assert g["decay"]["activation"] == "softplus" and g["decay"]["lower_bound"] is None
        m = p["moe"]
        self.n_experts, self.topk = m["num_experts"], m["num_experts_per_tok"]
        self.routed_scale = float(m["routed_scale"])
        self.exp_hidden, self.latent = m["expert_hidden_dim"], m["expert_latent_dim"]
        assert m["renorm_strategy"] == "NORMALIZED_SIGMOID" and m["router_bias_space"] == "score"
        assert m["use_load_balancing_bias"] and m["shortcut_moe_pos1"] and m["expert_latent_rms_norm"]
        assert m["num_shared_experts"] == 1 and m["num_expert_groups"] == 1
        d = p["dsa"]
        self.idx_topk, self.idx_heads, self.idx_dim, self.idx_eps = d["topk"], d["n_heads"], d["head_dim"], d["norm_eps"]
        assert d["rope_head_dim"] == 0 and not d["ssmax_scaling"]
        wr = p["residual"]["wide_residual"]
        self.n_streams = wr["num_residuals"]
        self.max_forget = float(wr["retention"]["max_forget"])
        mt = p["mtp"]
        assert mt["n_layers"] == 1 and mt["is_moe"] and mt["shortcut_moe"] and mt["norm_strategy"] == "megatron"
        assert mt["target_activation_layers"] == "-1" and mt["dspark"] is None
        self.mtp_depth = mt["depth"]
        self.pattern = p["hybrid_layer_pattern"]
        assert len(self.pattern) == p["n_layers"]
        sharing = d["sharing"].split(",")
        assert len(sharing) == len(self.pattern)
        blocks = []
        for i, ch in enumerate(self.pattern):
            if ch in "M*":
                blocks.append(Block(len(blocks), "gdp" if ch == "M" else "attn", "none", [i],
                                    ch == "*" and sharing[i] == "full"))
            else:
                b = blocks[-1]
                assert b.ffn == "none", "an FFN must follow a mixer"
                b.ffn = {"-": "dense", "E": "moe"}[ch]
                b.subs.append(i)
        for b in blocks:
            if b.mixer == "attn":
                assert b.has_indexer, "every sparse MQA block of Nano owns its indexer"
        self.blocks = blocks


# --------------------------------------------------------------------------------------------
# Checkpoint (pread, no mmap)

_ST_DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F16": torch.float16,
          "I64": torch.int64, "I32": torch.int32}


class Checkpoint:
    def __init__(self, d):
        weight_map = json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"]
        self.entries = {}
        self.bytes_read = 0
        for fname in sorted(set(weight_map.values())):
            fd = os.open(os.path.join(d, fname), os.O_RDONLY)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, n, 8))
            hdr.pop("__metadata__", None)
            for k, v in hdr.items():
                s, e = v["data_offsets"]
                self.entries[k] = (fd, v["dtype"], v["shape"], 8 + n + s, e - s)

    def has(self, name):
        return name in self.entries

    def get(self, name):
        fd, dt, shape, off, nb = self.entries[name]
        buf = bytearray(nb)
        mv = memoryview(buf)
        got = 0
        while got < nb:
            r = os.preadv(fd, [mv[got:got + (1 << 30)]], off + got)
            assert r > 0, f"short read of {name}"
            got += r
        self.bytes_read += nb
        return torch.frombuffer(buf, dtype=_ST_DT[dt]).view(shape)


# --------------------------------------------------------------------------------------------
# Number formats

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
_B = torch.arange(256)
MXFP4_PAIR_LUT = torch.stack([E2M1[_B & 15], E2M1[_B >> 4]], 1).contiguous()  # byte -> (even, odd)


def dequant_mxfp4(packed, scale):
    """packed u8 [N, K/2] (element 2i in the low nibble), scale u8 E8M0 [N, K/32] -> f32 [N, K]."""
    n, kh = packed.shape
    vals = torch.index_select(MXFP4_PAIR_LUT, 0, packed.reshape(-1).to(torch.int32))
    vals = vals.view(n, scale.shape[1], 32)
    vals.mul_(torch.exp2(scale.float() - 127.0)[..., None])
    return vals.view(n, 2 * kh)


def qdq_mxfp8_weight(w, qscale):
    """vLLM's quantize_weight_to_mxfp8 then dequantize: e4m3(w / s) * s, s = qscale (pow2,
    one per 1 x 32 block). Returns bf16 (exact: e4m3 x 2^k fits in bf16)."""
    m, n = qscale.shape
    bm, bn = w.shape[0] // m, w.shape[1] // n
    s = qscale.float().view(m, 1, n, 1)
    q = (w.view(m, bm, n, bn).float() / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * s).view(w.shape).to(torch.bfloat16)


def _f32_bits(x):
    return x.contiguous().view(torch.int32)


def qdq_mxfp8_act(x):
    """Dynamic MXFP8 activation quantization as in wide_residual._rms_norm_store: per 32
    elements of the last dim, e8m0 = exponent(amax / 448) rounded up, e4m3 RNE, dequantized."""
    shp = x.shape
    y = x.reshape(*shp[:-1], shp[-1] // 32, 32).float()
    bits = _f32_bits(y.abs().amax(-1) * (1.0 / 448.0))
    exp = (bits >> 23) & 0xFF
    man = bits & 0x7FFFFF
    up = (man != 0) & ((exp != 0) | (man > 0x400000))
    e8 = torch.clamp(exp + up.to(torch.int32), max=254)
    inv = torch.where(e8 == 0, torch.zeros((), dtype=torch.float32), ((254 - e8) << 23).view(torch.float32))
    q = (y * inv[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    sc = torch.where(e8 == 0, torch.zeros((), dtype=torch.float32), (e8 << 23).view(torch.float32))
    return (q * sc[..., None]).view(shp)


def qdq_fp8_pow2_groups(x, group):
    """FP8 KV / indexer quantization (sparse_mqa_fp8_cache, indexer._ue8m0_scale_from_amax):
    per `group` elements, scale = amax / 448 rounded up to a power of two, e4m3 RNE."""
    shp = x.shape
    y = x.reshape(*shp[:-1], shp[-1] // group, group).float()
    sc = y.abs().amax(-1) / 448.0
    sc = ((_f32_bits(sc) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    inv = torch.where(sc == 0, torch.zeros_like(sc), 1.0 / sc)
    q = (y * inv[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * sc[..., None]).view(shp)


# --------------------------------------------------------------------------------------------
# Weights


class Store:
    """Lazy weight access. Matrices are kept bf16-exact (see module docstring); vectors fp32."""

    def __init__(self, ck, weights_mode, cache, expert_cache_gb):
        self.ck = ck
        self.mode = weights_mode  # "fp8" (qscale'd weights through MXFP8, as served) | "bf16"
        self.cache_on = cache
        self.cache = {}
        self.exp_cache = OrderedDict()
        self.exp_budget = int(expert_cache_gb * (1 << 30))
        self.exp_bytes = 0
        self.stats = {"expert_loads": 0, "expert_hits": 0}

    def has(self, name):
        return self.ck.has(name)

    def is_mxfp8(self, name):
        return self.ck.has(name.removesuffix("weight") + "qscale_weight")

    def mat(self, name):
        t = self.cache.get(name)
        if t is not None:
            return t
        w = self.ck.get(name)
        assert w.dtype == torch.bfloat16 and w.dim() == 2, (name, w.dtype)
        qs = name.removesuffix("weight") + "qscale_weight"
        if self.mode == "fp8" and self.ck.has(qs):
            w = qdq_mxfp8_weight(w, self.ck.get(qs))
        if self.cache_on:
            self.cache[name] = w
        return w

    def vec(self, name):
        t = self.cache.get(name)
        if t is None:
            t = self.ck.get(name).float()
            self.cache[name] = t
        return t

    def expert(self, prefix, e):
        """Routed expert e of `prefix` ('layers.5.' / 'mtp_layers.0.'): (W1 [4096, 768], W2 [768, 4096]) bf16-exact."""
        key = (prefix, e)
        hit = self.exp_cache.get(key)
        if hit is not None:
            self.exp_cache.move_to_end(key)
            self.stats["expert_hits"] += 1
            return hit
        p = f"{prefix}experts.{e}."
        w1 = dequant_mxfp4(self.ck.get(p + "w1.weight"), self.ck.get(p + "w1.weight_scale")).to(torch.bfloat16)
        w2 = dequant_mxfp4(self.ck.get(p + "w2.weight"), self.ck.get(p + "w2.weight_scale")).to(torch.bfloat16)
        self.stats["expert_loads"] += 1
        if self.exp_budget:
            self.exp_cache[key] = (w1, w2)
            self.exp_bytes += 2 * (w1.numel() + w2.numel())
            while self.exp_bytes > self.exp_budget:
                _, (a, b) = self.exp_cache.popitem(last=False)
                self.exp_bytes -= 2 * (a.numel() + b.numel())
        return w1, w2


_MM_CHUNK_ELEMS = 1 << 22  # 16 MB of fp32 weight per upcast chunk


def mm(x, w):
    """x f32 [T, K] @ w(bf16 [N, K]).T in fp32, upcasting w chunk by chunk."""
    n = w.shape[0]
    rows = max(256, _MM_CHUNK_ELEMS // w.shape[1])
    if rows >= n:
        return x @ w.float().t()
    out = torch.empty(x.shape[0], n, dtype=torch.float32)
    for a in range(0, n, rows):
        out[:, a:a + rows] = x @ w[a:a + rows].float().t()
    return out


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def layernorm(x, w, b, eps):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def l2norm(x):
    """FLA's in-kernel q/k normalisation: x / sqrt(sum(x^2) + 1e-6)."""
    return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


def select_topk(scores, k):
    """Indices of the k largest scores along the last dim; equal scores go to the lower
    position (stable sort), so prefill and decode pick the same set. vLLM leaves ties to
    torch.topk / its CUDA top-k kernel; see docs/NANO_ARCH.md."""
    return torch.sort(scores, dim=-1, descending=True, stable=True).indices[..., :k]


def clamped_relu2(x, clamp):
    return torch.relu(clamp * torch.tanh(x / clamp)).square()


# --------------------------------------------------------------------------------------------
# Gated DeltaProduct kernels (state S: [heads, dv, dk], vLLM's layout)


def gdp_recurrent(q, k, v, g, beta, S):
    """Token recurrence. q [T,H,dk] (normalised and scaled), k [T,H,n,dk] (normalised),
    v [T,H,n,dv], g [T,H] log decay, beta [T,H,n]. S is updated in place; returns o [T,H,dv]."""
    T, n = k.shape[0], k.shape[2]
    out = torch.empty(T, v.shape[1], v.shape[3], dtype=v.dtype)
    for t in range(T):
        S.mul_(torch.exp(g[t])[:, None, None])
        for j in range(n):
            kj = k[t, :, j]
            u = beta[t, :, j, None] * (v[t, :, j] - torch.einsum("hvk,hk->hv", S, kj))
            S.add_(u[:, :, None] * kj[:, None, :])
        out[t] = torch.einsum("hvk,hk->hv", S, q[t])
    return out


def gdp_chunked(q, k, v, g, beta, S, chunk=64):
    """The same recurrence in chunked (UT transform) form over the expanded step sequence:
    token t is steps 3t, 3t+1, 3t+2; the decay sits on the first step, q on the last.
    Within a chunk (G = inclusive cumsum of step log decays):
        U = (I + diag(b) L)^-1 diag(b) (V - diag(e^G) K S0^T),  L_ij = e^(G_i-G_j) k_i.k_j (i>j)
        O = diag(e^G) Q S0^T + (M o Q K^T) U,                     M_ij = e^(G_i-G_j) (i>=j)
        S = e^(G_last) S0 + U^T diag(e^(G_last - G)) K
    S is updated in place; returns o [T,H,dv]."""
    T, H, n, dk = k.shape
    dv = v.shape[-1]
    N = T * n
    K = k.permute(1, 0, 2, 3).reshape(H, N, dk)
    V = v.permute(1, 0, 2, 3).reshape(H, N, dv)
    B = beta.permute(1, 0, 2).reshape(H, N)
    Gs = torch.zeros(H, T, n, dtype=g.dtype)
    Gs[:, :, 0] = g.t()
    Gs = Gs.reshape(H, N)
    Q = torch.zeros(H, T, n, dk, dtype=q.dtype)
    Q[:, :, -1] = q.permute(1, 0, 2)
    Q = Q.reshape(H, N, dk)
    O = torch.empty(H, N, dv, dtype=v.dtype)
    eye = torch.eye(chunk, dtype=v.dtype)
    for a in range(0, N, chunk):
        b_ = min(a + chunk, N)
        c = b_ - a
        Kc, Vc, Bc, Qc = K[:, a:b_], V[:, a:b_], B[:, a:b_], Q[:, a:b_]
        G = torch.cumsum(Gs[:, a:b_], dim=1)
        diff = G[:, :, None] - G[:, None, :]
        incl = torch.ones(c, c, dtype=torch.bool).tril()
        decay_incl = torch.where(incl, torch.exp(torch.where(incl, diff, 0.0)), 0.0)
        strict = torch.ones(c, c, dtype=torch.bool).tril(-1)
        Lm = torch.where(strict, decay_incl * (Kc @ Kc.transpose(1, 2)), 0.0)
        A = eye[:c, :c] + Bc[:, :, None] * Lm
        eG = torch.exp(G)
        rhs = Bc[:, :, None] * (Vc - eG[:, :, None] * (Kc @ S.transpose(1, 2)))
        U = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
        O[:, a:b_] = eG[:, :, None] * (Qc @ S.transpose(1, 2)) + (decay_incl * (Qc @ Kc.transpose(1, 2))) @ U
        gl = G[:, -1]
        S.mul_(torch.exp(gl)[:, None, None])
        S.add_((U * torch.exp(gl[:, None] - G)[:, :, None]).transpose(1, 2) @ Kc)
    return O.view(H, T, n, dv)[:, :, -1].permute(1, 0, 2).contiguous()


# --------------------------------------------------------------------------------------------
# State


class BlockState:
    def __init__(self, cfg, kind):
        if kind == "gdp":
            C = cfg.g_heads * cfg.g_dk * (1 + cfg.g_hh) + cfg.g_heads * cfg.g_dv * cfg.g_hh
            self.conv = torch.zeros(cfg.g_conv - 1, C)  # last 3 pre-conv inputs, oldest first
            self.ssm = torch.zeros(cfg.g_heads, cfg.g_dv, cfg.g_dk)
        else:
            self.k = torch.zeros(0, cfg.head_dim)
            self.v = torch.zeros(0, cfg.head_dim)
            self.ik = torch.zeros(0, cfg.idx_dim)

    def clone(self):
        o = BlockState.__new__(BlockState)
        o.__dict__ = {k: v.clone() for k, v in self.__dict__.items()}
        return o


class State:
    def __init__(self, cfg, kinds):
        self.pos = 0
        self.blocks = [BlockState(cfg, k) for k in kinds]

    def clone(self):
        o = State.__new__(State)
        o.pos = self.pos
        o.blocks = [b.clone() for b in self.blocks]
        return o

    def truncate(self, n):
        """Keep the first n positions of the KV caches (MTP speculative rows)."""
        o = State.__new__(State)
        o.pos = n
        o.blocks = []
        for b in self.blocks:
            c = BlockState.__new__(BlockState)
            c.__dict__ = {k: v[:n] for k, v in b.__dict__.items()}
            o.blocks.append(c)
        return o


class Recorder:
    """Collects named tensors of one forward for the dump (rows = token rows of the forward)."""

    def __init__(self, rows=None):
        self.rows = rows
        self.data = {}

    def put(self, name, t, per_token=True):
        t = t.detach()
        if per_token and self.rows is not None:
            t = t[self.rows]
        self.data[name] = t.clone()


class _NoRec:
    def put(self, *a, **k):
        pass


NOREC = _NoRec()


# --------------------------------------------------------------------------------------------
# Model


class Numerics:
    def __init__(self, emulate_fp8=False, gdp_impl="auto", attn_impl="auto", topk_override=None):
        self.act8 = emulate_fp8  # dynamic MXFP8 activations for MXFP8 linears and experts
        self.kv8 = emulate_fp8  # FP8 sparse-MQA KV cache (main model only; MTP is bf16)
        self.idx8 = emulate_fp8  # FP8 indexer q / k
        self.gdp_impl = gdp_impl  # auto (chunked for T > 1) | chunked | recurrent
        self.attn_impl = attn_impl  # auto (dense mask for T > 1) | dense | gather
        self.topk_override = topk_override


class Nano:
    def __init__(self, cfg, store, num):
        self.cfg = cfg
        self.st = store
        self.num = num
        self._embed = None
        self.timers = {}

    # ---- helpers
    def lin(self, x, name):
        if self.num.act8 and self.st.is_mxfp8(name):
            x = qdq_mxfp8_act(x)
        return mm(x, self.st.mat(name))

    def embed(self, ids):
        if self._embed is None:
            self._embed = self.st.ck.get("tok_embeddings.weight")
        return self._embed[torch.as_tensor(ids, dtype=torch.long)].float()

    def lm_head(self, h):
        return mm(h, self.st.mat("output.weight"))

    def new_state(self):
        return State(self.cfg, [b.mixer for b in self.cfg.blocks])

    def bname(self, blk, sub):
        for s in blk.subs:
            n = f"layers.{s}.{sub}"
            if self.st.has(n):
                return n
        raise KeyError(f"{blk}: no {sub}")

    def read(self, S, blk, logit_sub, norm_sub):
        f = torch.sigmoid(self.st.vec(self.bname(blk, logit_sub)))
        mix = torch.einsum("s,tsd->td", f, S)
        return rmsnorm(mix, self.st.vec(self.bname(blk, norm_sub)), self.cfg.eps)

    def write(self, S, blk, conn, upd):
        wr = 2.0 * torch.sigmoid(self.st.vec(self.bname(blk, f"{conn}.writer.write_logit")))
        ret = 1.0 - self.cfg.max_forget * torch.sigmoid(-self.st.vec(self.bname(blk, f"{conn}.writer.discount.retention_logit")))
        return S * ret[None, :, None] + upd[:, None, :] * wr[None, :, None]

    # ---- mixers
    def gdp(self, blk, x, bs, rec, tag, detail):
        c = self.cfg
        T = x.shape[0]
        H, dk, dv, n = c.g_heads, c.g_dk, c.g_dv, c.g_hh
        a = "attention."
        qkv = torch.cat([self.lin(x, self.bname(blk, a + w + ".weight")) for w in ("wq", "wk", "wv")], 1)
        gate = self.lin(x, self.bname(blk, a + "wo_gate.weight"))
        dec = self.lin(x, self.bname(blk, a + "w_decay.weight"))
        bl = self.lin(x, self.bname(blk, a + "w_beta.weight"))
        cw = torch.cat([self.st.vec(self.bname(blk, a + f"{w}_conv1d.weight")) for w in "qkv"], 0)  # [C, 4]
        if detail:
            rec.put(f"{tag}.gdp.qkv", qkv)
            rec.put(f"{tag}.gdp.conv_state_in", bs.conv, per_token=False)
            rec.put(f"{tag}.gdp.state_in", bs.ssm, per_token=False)
        xin = torch.cat([bs.conv, qkv], 0)  # [3 + T, C]
        if T == 1:
            conv = (xin * cw.t()).sum(0, keepdim=True)
        else:
            conv = torch.einsum("tcj,cj->tc", xin.unfold(0, c.g_conv, 1), cw)
        bs.conv = xin[-(c.g_conv - 1):].clone()
        conv = F.silu(conv)
        q, k, v = conv.split([H * dk, H * n * dk, H * n * dv], 1)
        q = l2norm(q.reshape(T, H, dk)) * dk ** -0.5
        k = l2norm(k.reshape(T, H, n, dk))
        v = v.reshape(T, H, n, dv)
        A_log = self.st.vec(self.bname(blk, a + "decay.A_log"))
        dt_bias = self.st.vec(self.bname(blk, a + "decay.dt_bias"))
        g = -torch.exp(A_log) * F.softplus(dec + dt_bias)
        beta = torch.sigmoid(bl).view(T, H, n)
        impl = self.num.gdp_impl
        if impl == "auto":
            impl = "chunked" if T > 1 else "recurrent"
        core = (gdp_chunked if impl == "chunked" else gdp_recurrent)(q, k, v, g, beta, bs.ssm)
        y = core * F.silu(gate.view(T, H, dv))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + c.eps)
        y = y.reshape(T, H * dv) * self.st.vec(self.bname(blk, a + "o_norm.weight"))
        out = self.lin(y, self.bname(blk, a + "wo.weight"))
        if detail:
            rec.put(f"{tag}.gdp.conv_out", conv)
            rec.put(f"{tag}.gdp.gate", gate)
            rec.put(f"{tag}.gdp.g", g)
            rec.put(f"{tag}.gdp.beta", beta)
            rec.put(f"{tag}.gdp.core_out", core)
            rec.put(f"{tag}.gdp.state", bs.ssm, per_token=False)
            rec.put(f"{tag}.gdp.conv_state", bs.conv, per_token=False)
        rec.put(f"{tag}.gdp.norm_out", y)
        return out

    def sparse_mqa(self, pre, x, bs, rec, tag, kv8):
        """pre: weight name prefix of the layer ('layers.5.' or 'mtp_layers.0.')."""
        c = self.cfg
        T = x.shape[0]
        p0 = bs.k.shape[0]
        a = pre + "attention."
        q = self.lin(x, a + "wq.weight").view(T, c.n_heads, c.head_dim)
        k = self.lin(x, a + "wk.weight")
        v = self.lin(x, a + "wv.weight")
        if kv8:
            k, v = qdq_fp8_pow2_groups(k, 128), qdq_fp8_pow2_groups(v, 128)
        bs.k = torch.cat([bs.k, k], 0)
        bs.v = torch.cat([bs.v, v], 0)
        # DSA lightning indexer
        ix = a + "indexer."
        qi = layernorm(x, self.st.vec(ix + "q_input_norm.weight"), self.st.vec(ix + "q_input_norm.bias"), c.idx_eps)
        qi = self.lin(qi, ix + "wq_b.weight").view(T, c.idx_heads, c.idx_dim)
        ki = layernorm(self.lin(x, ix + "wk.weight"), self.st.vec(ix + "k_norm.weight"), self.st.vec(ix + "k_norm.bias"), c.idx_eps)
        wts = self.lin(x, ix + "weights_proj.weight") * (c.idx_dim ** -0.5 * c.idx_heads ** -0.5)
        if self.num.idx8:
            qi, ki = qdq_fp8_pow2_groups(qi, 128), qdq_fp8_pow2_groups(ki, 128)
        bs.ik = torch.cat([bs.ik, ki], 0)
        P = bs.k.shape[0]
        pos = torch.arange(p0, p0 + T)
        topk = self.num.topk_override or c.idx_topk
        impl = self.num.attn_impl
        if impl == "auto":
            impl = "dense" if T > 1 else "gather"
        scale = c.head_dim ** -0.5
        if impl == "dense":
            sc = (torch.einsum("thd,sd->ths", qi, bs.ik).relu() * wts[:, :, None]).sum(1)  # [T, P]
            vis = torch.arange(P)[None, :] <= pos[:, None]
            sc = sc.masked_fill(~vis, float("-inf"))
            kk = min(topk, P)
            top = select_topk(sc, kk)
            sel = torch.zeros(T, P, dtype=torch.bool)
            sel.scatter_(1, top, torch.isfinite(sc.gather(1, top)))
            logits = torch.einsum("thd,sd->ths", q, bs.k) * scale
            logits = logits.masked_fill(~sel[:, None, :], float("-inf"))
            att = torch.softmax(logits, -1) @ bs.v  # [T, H, 256]
            sel_rows = [torch.nonzero(sel[t]).flatten() for t in range(T)]
        else:
            att = torch.empty(T, c.n_heads, c.head_dim)
            sel_rows, sc_rows = [], []
            for t in range(T):
                n_vis = int(pos[t]) + 1
                s = (torch.einsum("hd,sd->hs", qi[t], bs.ik[:n_vis]).relu() * wts[t][:, None]).sum(0)
                idx = select_topk(s, min(topk, n_vis)).sort().values
                lg = (q[t] @ bs.k[idx].t()) * scale
                att[t] = torch.softmax(lg, -1) @ bs.v[idx]
                sel_rows.append(idx)
                sc_rows.append(F.pad(s, (0, P - n_vis), value=float("-inf")))
            sc = torch.stack(sc_rows)
        out = self.lin(att.reshape(T, c.n_heads * c.head_dim), a + "wo.weight")
        if rec is not NOREC:
            kmax = min(topk, P)
            selt = torch.full((T, kmax), -1, dtype=torch.int32)
            for t, r in enumerate(sel_rows):
                selt[t, :len(r)] = r.sort().values.to(torch.int32)
            rec.put(f"{tag}.attn.q", q)
            rec.put(f"{tag}.attn.k", k)
            rec.put(f"{tag}.attn.v", v)
            rec.put(f"{tag}.indexer.q", qi)
            rec.put(f"{tag}.indexer.k", ki)
            rec.put(f"{tag}.indexer.weights", wts)
            rec.put(f"{tag}.indexer.scores", sc)
            rec.put(f"{tag}.indexer.topk", selt)
            rec.put(f"{tag}.attn.out", att.reshape(T, -1))
        return out

    # ---- FFNs
    def ffn_dense(self, pre, x):
        h = self.lin(x, pre + "w1.weight")
        return self.lin(clamped_relu2(h, self.cfg.clamp), pre + "w2.weight")

    def moe(self, pre, x_ffn, x_sc, rec, tag):
        """pre: 'layers.<i>.' / 'mtp_layers.0.' (all MoE tensors live under one prefix)."""
        c = self.cfg
        T = x_sc.shape[0]
        logits = x_sc @ self.st.mat(pre + "gate.weight").float().t()  # fp32 router
        scores = torch.sigmoid(logits)
        keys = scores + self.st.vec(pre + "router_biases")
        ids = torch.topk(keys, c.topk, dim=-1).indices
        w = scores.gather(1, ids)
        w = w / w.sum(-1, keepdim=True) * c.routed_scale
        lat = self.lin(x_sc, pre + "routed_expert_down_proj.weight")
        lat_in = qdq_mxfp8_act(lat) if self.num.act8 else lat
        acc = torch.zeros(T, c.latent)
        for e in torch.unique(ids).tolist():
            rows, slot = torch.nonzero(ids == e, as_tuple=True)
            w1, w2 = self.st.expert(pre, e)
            h = clamped_relu2(mm(lat_in[rows], w1), c.clamp)
            if self.num.act8:
                h = qdq_mxfp8_act(h)
            acc.index_add_(0, rows, mm(h, w2) * w[rows, slot, None])
        routed = self.lin(rmsnorm(acc, self.st.vec(pre + "routed_expert_norm.weight"), c.eps),
                          pre + "routed_expert_up_proj.weight")
        shared = self.ffn_dense(pre + "shared_experts.", x_ffn)
        if rec is not NOREC:
            rec.put(f"{tag}.router.logits", logits)
            rec.put(f"{tag}.router.topk_ids", ids.to(torch.int32))
            rec.put(f"{tag}.router.topk_weights", w)
            rec.put(f"{tag}.moe.latent_in", lat)
            rec.put(f"{tag}.moe.routed_latent", acc)
            rec.put(f"{tag}.moe.routed_out", routed)
            rec.put(f"{tag}.moe.shared_out", shared)
        return routed + shared, ids

    # ---- trunk
    def forward(self, ids, st, rec=NOREC, all_logits=False, detail=(0, 4)):
        """Runs len(ids) tokens at positions st.pos.. and advances st.
        Returns (logits [T or 1, V], final hidden [T, D], router ids per MoE block)."""
        c = self.cfg
        T = len(ids)
        t0 = time.time()
        S = self.embed(ids)[:, None, :].repeat(1, c.n_streams, 1)  # [T, 3, D]
        rec.put("embed", S[:, 0])
        routes = {}
        for blk in c.blocks:
            tag = f"B{blk.idx:02d}"
            bs = st.blocks[blk.idx]
            x = self.read(S, blk, "attention_connection.reader.read_logit", "attention_norm.weight")
            if blk.ffn == "moe":
                x_sc = self.read(S, blk, "shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight")
            if blk.mixer == "gdp":
                y = self.gdp(blk, x, bs, rec, tag, rec is not NOREC and blk.idx in detail)
            else:
                pre = self.bname(blk, "attention.wq.weight").removesuffix("attention.wq.weight")
                y = self.sparse_mqa(pre, x, bs, rec, tag, self.num.kv8)
            rec.put(f"{tag}.mixer_in", x)
            rec.put(f"{tag}.mixer_out", y)
            S = self.write(S, blk, "attention_connection", y)
            if blk.ffn != "none":
                rec.put(f"{tag}.streams_mid", S)
                xf = self.read(S, blk, "ffn_connection.reader.read_logit", "ffn_norm.weight")
                if blk.ffn == "dense":
                    u = self.ffn_dense(self.bname(blk, "ffn.ffn.w1.weight").removesuffix("w1.weight"), xf)
                else:
                    pre = self.bname(blk, "gate.weight").removesuffix("gate.weight")
                    rec.put(f"{tag}.shortcut_in", x_sc)
                    u, r = self.moe(pre, xf, x_sc, rec, tag)
                    routes[blk.idx] = r
                rec.put(f"{tag}.ffn_in", xf)
                rec.put(f"{tag}.ffn_out", u)
                S = self.write(S, blk, "ffn_connection", u)
            rec.put(f"{tag}.streams_out", S)
        f = torch.sigmoid(self.st.vec("wide_residual_readout.read_logit"))
        h = rmsnorm(torch.einsum("s,tsd->td", f, S), self.st.vec("norm.weight"), c.eps)
        rec.put("final.hidden", h)
        logits = self.lm_head(h if all_logits else h[-1:])
        st.pos += T
        self.timers.setdefault("forward_s", []).append((T, round(time.time() - t0, 3)))
        return logits, h, routes

    # ---- MTP head
    def new_mtp_state(self):
        return State(self.cfg, ["attn"])

    def mtp(self, ids, hidden, st, rec=NOREC, tag="MTP"):
        """One MTP application for len(ids) consecutive positions st.pos..: input token ids
        (the token after each position) and the hidden state feeding them. Returns
        (normed output hidden [T, D], logits [T, V], router ids)."""
        c = self.cfg
        pre = "mtp_layers.0."
        e = rmsnorm(self.embed(ids), self.st.vec("mtp_norm_e.weight"), c.eps)
        hh = rmsnorm(hidden, self.st.vec("mtp_norm_h.weight"), c.eps)
        x = self.lin(torch.cat([e, hh], 1), "mtp_linear.weight")
        a_in = rmsnorm(x, self.st.vec(pre + "attention_norm.weight"), c.eps)
        att = self.sparse_mqa(pre, a_in, st.blocks[0], rec, tag, kv8=False)
        r = x + att
        f_in = rmsnorm(r, self.st.vec(pre + "ffn_norm.weight"), c.eps)
        sc = rmsnorm(x, self.st.vec(pre + "shortcut_moe_pre_norm.weight"), c.eps)
        u, ids_r = self.moe(pre, f_in, sc, rec, tag)
        out = rmsnorm(u + r, self.st.vec("mtp_norm.weight"), c.eps)
        st.pos += len(ids)
        rec.put(f"{tag}.x", x)
        rec.put(f"{tag}.hidden_out", out)
        return out, self.lm_head(out), ids_r


# --------------------------------------------------------------------------------------------
# Tokenizer


class Tok:
    def __init__(self, model_dir):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.mt = MistralTokenizer.from_file(os.path.join(model_dir, "tekken.json"))
        self.raw = self.mt.instruct_tokenizer.tokenizer
        self.keep = SpecialTokenPolicy.KEEP

    def chat(self, system, user, effort):
        from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        req = ChatCompletionRequest(messages=[SystemMessage(content=system), UserMessage(content=user)],
                                    reasoning_effort=effort)
        r = self.mt.encode_chat_completion(req)
        enc = lambda s: self.raw.encode(s, bos=False, eos=False)
        settings = json.dumps({"reasoning_effort": effort})
        segments = [
            {"text": "<s>", "special": True, "ids": [1]},
            {"text": "[SYSTEM_PROMPT]", "special": True, "ids": [17]},
            {"text": system, "special": False, "ids": enc(system)},
            {"text": "[/SYSTEM_PROMPT]", "special": True, "ids": [18]},
            {"text": "[MODEL_SETTINGS]", "special": True, "ids": [36]},
            {"text": settings, "special": False, "ids": enc(settings)},
            {"text": "[/MODEL_SETTINGS]", "special": True, "ids": [37]},
            {"text": "[INST]", "special": True, "ids": [3]},
            {"text": user, "special": False, "ids": enc(user)},
            {"text": "[/INST]", "special": True, "ids": [4]},
        ]
        assert sum((s["ids"] for s in segments), []) == list(r.tokens), "template segments disagree with mistral_common"
        assert "".join(s["text"] for s in segments) == r.text
        return list(r.tokens), r.text, segments

    def decode(self, ids):
        return self.raw.decode(list(ids), special_token_policy=self.keep)


# --------------------------------------------------------------------------------------------
# Dumps


def to_numpy(t):
    t = t.detach().contiguous()
    if t.dtype == torch.float32:
        return t.numpy(), "f32"
    if t.dtype in (torch.int32, torch.int64):
        return t.numpy(), {torch.int32: "i32", torch.int64: "i64"}[t.dtype]
    raise TypeError(t.dtype)


def write_tensors(d, rel, data):
    os.makedirs(d, exist_ok=True)
    out = {}
    for name in sorted(data):
        arr, tag = to_numpy(data[name])
        np.save(os.path.join(d, name + ".npy"), arr)
        out[name] = {"file": f"{rel}/{name}.npy", "dtype": tag, "shape": list(arr.shape)}
    return out


def top_low_id(logits_row, k):
    """Top-k by value, ties to the lower id (stable sort on -value)."""
    lf = logits_row.numpy()
    order = np.argsort(-lf, kind="stable")[:k]
    return order.astype(np.int64), lf[order].astype(np.float32)


TENSOR_DOCS = {
    "embed": "[L,3072] f32 token embedding (every stream starts as this)",
    "Bxx.streams_mid": "[L,3,3072] f32 the 3 residual streams after the mixer write (blocks with an FFN)",
    "Bxx.streams_out": "[L,3,3072] f32 the 3 residual streams leaving the block",
    "Bxx.mixer_in": "[L,3072] f32 RMSNorm(attention_norm) of the attention_connection read = mixer input",
    "Bxx.mixer_out": "[L,3072] f32 mixer output (GDP wo / MQA wo) = attention_connection write update",
    "Bxx.ffn_in": "[L,3072] f32 RMSNorm(ffn_norm) of the ffn_connection read (dense FFN / shared expert input)",
    "Bxx.ffn_out": "[L,3072] f32 FFN update written by ffn_connection (MoE: routed + shared)",
    "Bxx.shortcut_in": "[L,3072] f32 MoE blocks: RMSNorm(shortcut_moe_pre_norm) of the shortcut read of the block-input streams",
    "Bxx.router.logits": "[L,512] f32 router logits gate(shortcut_in)",
    "Bxx.router.topk_ids": "[L,10] i32 selected experts, descending sigmoid(logit)+bias",
    "Bxx.router.topk_weights": "[L,10] f32 sigmoid(logit) of the selected, renormalised to sum 1, times 3.16",
    "Bxx.moe.latent_in": "[L,768] f32 routed_expert_down_proj(shortcut_in)",
    "Bxx.moe.routed_latent": "[L,768] f32 weighted sum of the 10 experts (before routed_expert_norm)",
    "Bxx.moe.routed_out": "[L,3072] f32 routed_expert_up_proj(RMSNorm(routed_latent))",
    "Bxx.moe.shared_out": "[L,3072] f32 shared expert of ffn_in",
    "Bxx.gdp.norm_out": "[L,1536] f32 gated RMSNorm output = wo input (every GDP block)",
    "Bxx.gdp.qkv": "[L,16896] f32 (detail blocks) wq|wk|wv before the conv (q 0-3071, k 3072-12287 as [24,3,128], v 12288-16895 as [24,3,64])",
    "Bxx.gdp.conv_state_in": "[3,16896] f32 (detail) conv state before the forward: the 3 previous pre-conv rows, oldest first",
    "Bxx.gdp.conv_state": "[3,16896] f32 (detail) conv state after the forward",
    "Bxx.gdp.conv_out": "[L,16896] f32 (detail) silu(causal depthwise conv k=4)",
    "Bxx.gdp.gate": "[L,1536] f32 (detail) wo_gate output",
    "Bxx.gdp.g": "[L,24] f32 (detail) log decay -exp(A_log) * softplus(w_decay x + dt_bias)",
    "Bxx.gdp.beta": "[L,24,3] f32 (detail) sigmoid(w_beta x) per head and Householder step",
    "Bxx.gdp.core_out": "[L,24,64] f32 (detail) delta-rule output",
    "Bxx.gdp.state_in": "[24,64,128] f32 (detail) recurrent state before the forward, [head, v, k]",
    "Bxx.gdp.state": "[24,64,128] f32 (detail) recurrent state after the forward",
    "Bxx.attn.q": "[L,16,256] f32 MQA queries (NoPE)",
    "Bxx.attn.k": "[L,256] f32 new K rows (cached)",
    "Bxx.attn.v": "[L,256] f32 new V rows (cached)",
    "Bxx.indexer.q": "[L,4,128] f32 indexer queries wq_b(LayerNorm(mixer_in))",
    "Bxx.indexer.k": "[L,128] f32 new indexer keys LayerNorm(wk(mixer_in)) (cached)",
    "Bxx.indexer.weights": "[L,4] f32 weights_proj(mixer_in) / sqrt(128 * 4)",
    "Bxx.indexer.scores": "[L,P] f32 sum_h weights_h * relu(q_h . k_s) over all P cached rows; -inf where s > position",
    "Bxx.indexer.topk": "[L,min(2048,P)] i32 selected positions, ascending, -1 padded",
    "Bxx.attn.out": "[L,4096] f32 softmax-weighted V per head (wo input)",
    "final.hidden": "[L,3072] f32 RMSNorm(norm) of the readout = lm_head input (and MTP hidden input)",
    "logits": "[262144] f32 logits of the last row of the forward",
    "top20_ids/top20_logits": "[20] i64 / f32 top-20 of logits (ties: lower id first)",
    "MTP.*": "MTP head forwards (mtp/ directory): MTP.x = mtp_linear output, MTP.attn.* / MTP.indexer.* / MTP.router.* / MTP.moe.* as above, MTP.hidden_out = mtp_norm output",
}


# --------------------------------------------------------------------------------------------
# Runs


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)


def generate(model, tok, name, user, args, log):
    ids, text, segments = tok.chat(SYSTEM, user, args.effort)
    L = len(ids)
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    log(f"[{name}] {L} prompt tokens")
    dump_steps = set(args.dump_steps)
    st = model.new_state()
    gen, top_ids, top_vals, hiddens, steps, timings = [], [], [], [], {}, {}

    def step(tokens, sname, active):
        rows = None
        if len(tokens) > args.max_full_prefill:
            rows = torch.tensor([0] + list(range(len(tokens) - 8, len(tokens))))
        rec = Recorder(rows) if active else NOREC
        start = st.pos
        t = time.time()
        with torch.no_grad():
            logits, h, _ = model.forward(tokens, st, rec)
        timings[sname] = round(time.time() - t, 2)
        ti, tv = top_low_id(logits[-1], 20)
        top_ids.append(ti)
        top_vals.append(tv)
        hiddens.append(h)
        nxt = int(ti[0])
        if active:
            rec.data["logits"] = logits[-1].clone()
            rec.data["top20_ids"] = torch.from_numpy(ti)
            rec.data["top20_logits"] = torch.from_numpy(tv)
            pos = list(range(start, start + len(tokens)))
            steps[sname] = {
                "positions": pos if rows is None else [pos[i] for i in rows.tolist()],
                "input_ids": [int(x) for x in tokens] if rows is None else [int(tokens[i]) for i in rows.tolist()],
                "num_tokens_in_forward": len(tokens),
                "kv_len_after": st.pos,
                "next_token": nxt,
                "tensors": write_tensors(os.path.join(out_dir, sname), sname, rec.data),
            }
        return nxt

    gen.append(step(ids, "prefill", True))
    log(f"[{name}] prefill {timings['prefill']} s, first token {gen[0]} {tok.decode([gen[0]])!r}, rss {rss_gb():.1f} GB")
    for s in range(1, args.gen):
        gen.append(step([gen[-1]], f"decode{s}", s in dump_steps))
        if s % 16 == 0:
            log(f"[{name}] step {s} ({timings[f'decode{s}']} s/token, rss {rss_gb():.1f} GB): {tok.decode(gen)!r}")
    first_eos = next((i for i, t in enumerate(gen) if t == EOS_ID), None)
    seq = ids + gen  # all tokens; target hidden h_i (i < len(seq) - 1) produced x_{i+1}
    hid = torch.cat(hiddens, 0)  # [L + gen - 1, D]: rows for positions 0 .. L+gen-2
    assert hid.shape[0] == len(seq) - 1

    # ---- MTP: teacher-forced depth-1 pass over every position, then depths 2 and 3
    t = time.time()
    mst = model.new_mtp_state()
    mrec = Recorder(torch.tensor([L - 1])) if args.dump_mtp else NOREC
    with torch.no_grad():
        m_h, m_logits, _ = model.mtp(seq[1:], hid, mst, mrec, "MTP")
    d1_all = torch.argmax(m_logits, -1)  # draft for x_{i+2} at position i
    n_pos = len(seq) - 1
    drafts = torch.full((n_pos, args.mtp_depth), -1, dtype=torch.int32)
    drafts[:, 0] = d1_all.to(torch.int32)
    draft_top = []
    mtp_dumps = {}
    first_draft_pos = L - 1
    with torch.no_grad():
        for i in range(first_draft_pos, n_pos):
            spec = mst.truncate(i + 1)
            h_prev, tok_prev = m_h[i:i + 1], int(d1_all[i])
            for depth in range(2, args.mtp_depth + 1):
                drec = Recorder() if (args.dump_mtp and i == first_draft_pos) else NOREC
                h_prev, lg, _ = model.mtp([tok_prev], h_prev, spec, drec, f"MTP")
                tok_prev = int(top_low_id(lg[0], 1)[0][0])
                drafts[i, depth - 1] = tok_prev
                if drec is not NOREC:
                    drec.data["top20_ids"] = torch.from_numpy(top_low_id(lg[0], 20)[0])
                    mtp_dumps[f"depth{depth}_pos{i}"] = drec.data
    timings["mtp_s"] = round(time.time() - t, 2)
    # acceptance: draft k at position i predicts x_{i+1+k}
    acc = mtp_acceptance(seq, drafts, first_draft_pos, L + (first_eos if first_eos is not None else len(gen)), args.mtp_depth)
    log(f"[{name}] MTP {timings['mtp_s']} s: {acc}")

    os.makedirs(os.path.join(out_dir, "mtp"), exist_ok=True)
    mtp_manifest = {"rule": "drafts[i, k-1] = depth-k MTP draft at position i, a prediction of token x_{i+1+k}; "
                            "depth 1 input = (embed(x_{i+1}), target final.hidden at i), depth k>1 input = "
                            "(embed(draft k-1), MTP hidden_out of depth k-1); positions < L-1 hold only depth 1",
                    "first_draft_position": first_draft_pos, "acceptance": acc}
    if args.dump_mtp:
        mtp_manifest["teacher_forced_pass"] = {"rows": [L - 1], "tensors": write_tensors(os.path.join(out_dir, "mtp", "teacher"), "mtp/teacher", mrec.data)}
        for k, d in mtp_dumps.items():
            mtp_manifest[k] = write_tensors(os.path.join(out_dir, "mtp", k), f"mtp/{k}", d)
    np.save(os.path.join(out_dir, "mtp", "drafts.npy"), drafts.numpy())
    with open(os.path.join(out_dir, "mtp", "manifest.json"), "w") as fh:
        json.dump(mtp_manifest, fh, indent=1)

    np.save(os.path.join(out_dir, "input_ids.npy"), np.array(ids, dtype=np.int32))
    np.save(os.path.join(out_dir, "generated_ids.npy"), np.array(gen, dtype=np.int32))
    np.save(os.path.join(out_dir, "greedy_top20_ids.npy"), np.stack(top_ids))
    np.save(os.path.join(out_dir, "greedy_top20_logits.npy"), np.stack(top_vals))
    with open(os.path.join(out_dir, "prompt.txt"), "w") as fh:
        fh.write(text)
    margins = np.stack(top_vals)[:, 0] - np.stack(top_vals)[:, 1]
    text_all = tok.decode(gen)
    with open(os.path.join(out_dir, "generated.txt"), "w") as fh:
        fh.write(text_all)
    manifest = {
        "prompt_name": name,
        "system": SYSTEM,
        "user_text": user,
        "reasoning_effort": args.effort,
        "rendered_prompt": text,
        "segments": segments,
        "input_ids": ids,
        "num_prompt_tokens": L,
        "generated_ids": gen,
        "generated_text": text_all,
        "generated_text_until_eos": tok.decode(gen[:first_eos]) if first_eos is not None else text_all,
        "first_eos_index": first_eos,
        "greedy": {
            "rule": "gen[0] = argmax(prefill logits); decode step s feeds gen[s-1] at position L+s-1; fp32 logits, ties -> lowest id; EOS (2) does not stop the loop",
            "min_top1_top2_margin": float(margins.min()),
            "steps_with_margin_below_0.05": [int(i) for i in np.nonzero(margins < 0.05)[0]],
        },
        "mtp": acc,
        "steps": steps,
        "timings_s": timings,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    log(f"[{name}] done: {manifest['generated_text_until_eos']!r}")
    return manifest


def mtp_acceptance(seq, drafts, first, end, depth):
    """Per-depth agreement of the drafts with the greedy tokens, over draft positions whose
    targets exist and lie before `end` (the first EOS)."""
    res = {"positions": 0}
    raw = [0] * depth
    cond_num, cond_den = [0] * depth, [0] * depth
    n_ok = 0
    for i in range(first, len(seq) - 1):
        if i + 1 + depth > min(end, len(seq) - 1):
            break
        n_ok += 1
        chain = True
        for k in range(depth):
            hit = int(drafts[i, k]) == seq[i + 1 + k + 1]
            raw[k] += hit
            if chain:
                cond_den[k] += 1
                cond_num[k] += hit
            chain = chain and hit
    res["positions"] = n_ok
    res["raw_match_per_depth"] = [round(r / max(n_ok, 1), 4) for r in raw]
    res["conditional_acceptance_per_depth"] = [round(a / max(b, 1), 4) for a, b in zip(cond_num, cond_den)]
    # simulated spec decode: from position i, accept drafts until the first miss, then jump
    i, steps, emitted = first, 0, 0
    while i + 1 + depth <= min(end, len(seq) - 1):
        a = 0
        while a < depth and int(drafts[i, a]) == seq[i + 2 + a]:
            a += 1
        steps += 1
        emitted += a + 1
        i += a + 1
    res["simulated_tokens_per_verify_step"] = round(emitted / max(steps, 1), 3)
    return res


def check_tag(args):
    return (f"check_{args.check_prompt}" + (f"_topk{args.topk}" if args.topk else "")
            + ("_emulfp8" if args.emulate_fp8 else "") + ("_bf16w" if args.weights == "bf16" else ""))


def check_paths(model, tok, args, log):
    """Prefill vs chunked prefill vs step-by-step decode over the same tokens."""
    ids, _, _ = tok.chat(SYSTEM, PROMPTS[args.check_prompt], args.effort)
    gen_file = os.path.join(args.out, args.check_prompt, "generated_ids.npy")
    extra = np.load(gen_file).tolist()[:args.check_extra] if os.path.exists(gen_file) else []
    seq = ids + extra
    n = len(seq)
    res = {"tokens": n, "prompt_tokens": len(ids)}

    def run(chunks):
        """Forward the sequence as the given consecutive pieces (a piece of 1 is a decode
        step) from an empty state; returns the logits of the last --check-logit-rows
        positions, the final hiddens of all positions and the state."""
        st = model.new_state()
        hs = []
        for a, b in zip(chunks[:-1], chunks[1:]):
            hs.append(model.forward(seq[a:b], st)[1])
        h = torch.cat(hs)
        return model.lm_head(h[-args.check_logit_rows:]), h, st

    def cmp(a, b):
        d = (a - b).abs()
        return {"max_abs": float(d.max()), "max_rel_to_absmax": float(d.max() / b.abs().max()),
                "argmax_agree": int((a.argmax(-1) == b.argmax(-1)).sum()), "of": int(a.shape[0])}

    def cmp_logits(a, b):
        """All compared rows, and separately the assistant rows (from the last prompt
        position on): the model does not model the user's text, whose next-token
        distributions are nearly flat (entropy ~5 nats) and far more sensitive."""
        first = n - a.shape[0]
        k = max(0, L - 1 - first)
        la, lb = torch.log_softmax(a.double(), -1), torch.log_softmax(b.double(), -1)
        kl = (la.exp() * (la - lb)).sum(-1)
        return {"all_rows": cmp(a, b), "assistant_rows": cmp(a[k:], b[k:]),
                "assistant_rows_kl_max": float(kl[k:].max()), "all_rows_kl_mean": float(kl.mean())}

    def state_diff(sa, sb):
        return {"gdp_state_max_abs": max(float((sa.blocks[b.idx].ssm - sb.blocks[b.idx].ssm).abs().max())
                                         for b in model.cfg.blocks if b.mixer == "gdp"),
                "gdp_state_absmax": max(float(sa.blocks[b.idx].ssm.abs().max()) for b in model.cfg.blocks if b.mixer == "gdp"),
                "kv_max_abs": max(float((sa.blocks[b.idx].k - sb.blocks[b.idx].k).abs().max())
                                  for b in model.cfg.blocks if b.mixer == "attn")}

    L = len(ids)
    variants = {} if args.check_variants == "none" else {"chunked_prefill": [0, n // 3, n // 3 + 7, n],
                "prefill_then_decode": [0, L] + list(range(L + 1, n + 1))}
    if args.check_step_decode and args.check_variants == "all":
        variants["step_decode"] = list(range(n + 1))
    with torch.no_grad():
        t = time.time()
        lA, hA, stA = run([0, n])
        res["prefill_s"] = round(time.time() - t, 1)
        log(f"[check] one-shot prefill of {n} tokens: {res['prefill_s']} s")
        np.save(os.path.join(args.out, check_tag(args) + "_logits.npy"), lA.numpy())
        for name, chunks in variants.items():
            t = time.time()
            l_, h_, st_ = run(chunks)
            res[name] = {"pieces": len(chunks) - 1, "s": round(time.time() - t, 1), "logits": cmp_logits(l_, lA),
                         "hidden": cmp(h_, hA), "final_state": state_diff(st_, stA)}
            log(f"[check] {name}: {res[name]}")
    log(f"[check] {json.dumps(res, indent=1)}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", default="/dumps/nano")
    ap.add_argument("--mode", default="generate", choices=["generate", "check"])
    ap.add_argument("--prompts", default="en,zh,code")
    ap.add_argument("--effort", default="low", choices=["low", "high", "max"])
    ap.add_argument("--gen", type=int, default=100)
    ap.add_argument("--dump-steps", type=lambda s: [int(x) for x in s.split(",") if x], default=[1, 2, 64])
    ap.add_argument("--max-full-prefill", type=int, default=128)
    ap.add_argument("--dump-mtp", type=int, default=1)
    ap.add_argument("--mtp-depth", type=int, default=3)
    ap.add_argument("--weights", default="fp8", choices=["fp8", "bf16"],
                    help="fp8: MXFP8-quantize weights that carry a qscale_weight (as served); bf16: raw")
    ap.add_argument("--emulate-fp8", action="store_true", help="also emulate MXFP8 activations, FP8 KV and FP8 indexer")
    ap.add_argument("--topk", type=int, default=None, help="override the indexer top-k (tests)")
    ap.add_argument("--gdp-impl", default="auto", choices=["auto", "chunked", "recurrent"])
    ap.add_argument("--attn-impl", default="auto", choices=["auto", "dense", "gather"])
    ap.add_argument("--no-cache", action="store_true", help="re-read every weight from the checkpoint at each use")
    ap.add_argument("--expert-cache-gb", type=float, default=6.0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--check-prompt", default="en")
    ap.add_argument("--check-extra", type=int, default=24, help="generated tokens appended in --mode check")
    ap.add_argument("--check-variants", default="all", choices=["all", "none"],
                    help="none: only the one-shot prefill logits (numerics comparisons)")
    ap.add_argument("--check-logit-rows", type=int, default=128, help="trailing positions whose logits are compared")
    ap.add_argument("--check-step-decode", type=int, default=1, help="also decode the whole sequence token by token")
    args = ap.parse_args()

    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    cfg = Cfg(json.load(open(os.path.join(args.model, "params.json"))))
    ck = Checkpoint(args.model)
    store = Store(ck, args.weights, not args.no_cache, args.expert_cache_gb)
    model = Nano(cfg, store, Numerics(args.emulate_fp8, args.gdp_impl, args.attn_impl, args.topk))
    tok = Tok(args.model)
    log(f"{len(cfg.blocks)} blocks: {''.join({'gdp': 'M', 'attn': '*'}[b.mixer] + {'none': '.', 'dense': '-', 'moe': 'E'}[b.ffn] for b in cfg.blocks)}")
    run_info = {"torch": torch.__version__, "threads": torch.get_num_threads(), "device": "cpu", "compute": "fp32",
                "weights": args.weights, "emulate_fp8": args.emulate_fp8, "effort": args.effort,
                "gdp_impl": args.gdp_impl, "attn_impl": args.attn_impl, "topk": args.topk or cfg.idx_topk}
    if args.mode == "check":
        res = check_paths(model, tok, args, log)
        res["run_info"] = run_info
        res["peak_rss_gb"] = round(rss_gb(), 2)
        res["wall_s"] = round(time.time() - t_start, 1)
        with open(os.path.join(args.out, check_tag(args) + ".json"), "w") as fh:
            json.dump(res, fh, indent=1)
        return
    summary = {}
    for name in args.prompts.split(","):
        man = generate(model, tok, name, PROMPTS[name], args, log)
        summary[name] = {k: man[k] for k in ("num_prompt_tokens", "first_eos_index", "generated_text_until_eos", "mtp", "timings_s")}
    run_info["wall_s"] = round(time.time() - t_start, 1)
    run_info["peak_rss_gb"] = round(rss_gb(), 2)
    run_info["checkpoint_bytes_read"] = ck.bytes_read
    run_info["expert_cache"] = store.stats
    with open(os.path.join(args.out, "index.json"), "w") as fh:
        json.dump({"run_info": run_info, "prompts": summary, "tensor_docs": TENSOR_DOCS}, fh, ensure_ascii=False, indent=1)
    log(f"all done, peak rss {rss_gb():.1f} GB")


if __name__ == "__main__":
    main()
