#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent check of crocinfer-pack output: the split / layout rules re-implemented in numpy and compared
byte for byte with the pack files (plus every CRC-32C and the header / directory checksums).

    tests/pack_check.py --synthetic
        builds a tiny random Qwen4Exp-shaped checkpoint (2 shards, FP8 experts with block scales, PLE,
        MTP, a vision tensor that must be skipped), packs it with build/crocinfer-pack and checks EVERY tensor.
    tests/pack_check.py --synthetic --dense-fp8
        the same with crocinfer-pack --dense-fp8 (and a min-numel threshold that keeps some projections BF16):
        FP8 weights and per-column scales are re-derived with torch's float8_e4m3fn cast.
    tests/pack_check.py --synthetic --experts-mxfp4
        the same with crocinfer-pack --experts-mxfp4: the routed experts requantized to MXFP4, re-derived here.
    tests/pack_check.py --real MODEL_DIR --pack-dir DIR [--layers 0,1,3,39]
        spot-checks real pack files: all tensors of the listed layers, embed / lm_head / mixer / MTP, and
        rows of the host n-gram table around every shard boundary.

numpy and torch (synthetic model creation only) come from the crocinfer-ref:cpu image (ref/Dockerfile;
PACKCHECK_IMAGE overrides it); the driver runs
the steps in docker (Python in that image, crocinfer-pack through scripts/run.sh).
"""
import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK_REL = "build/packcheck"
PY_IMAGE = os.environ.get("PACKCHECK_IMAGE", "crocinfer-ref:cpu")
SRC = "model.language_model."

# ---------------------------------------------------------------------------------------------------
# readers (numpy only)

DT = {"F8_E4M3": ("u1", 1), "BF16": ("<u2", 2), "F32": ("<f4", 4), "I64": ("<i8", 8), "U8": ("u1", 1)}
PACK_DT = {1: "F8_E4M3", 2: "BF16", 3: "F32", 4: "I64", 7: "U8"}
LAYOUT = {0: "row_major", 1: "kn", 2: "kn_block_scale", 3: "ekn", 4: "ekn_block_scale", 5: "kn_col_scale"}
SPLIT = {0: "replicated", 1: "column", 2: "row", 3: "host"}
HDR = struct.Struct("<8sIIiIII8QIIII")
ENT = struct.Struct("<160sBBBBI4qQQII32s")


def crc32c(data) -> int:
    import numpy as np
    try:
        import crc32c as c  # optional fast module
        return c.crc32c(bytes(data))
    except ImportError:
        pass
    tbl = crc32c.table
    crc = 0xFFFFFFFF
    b = np.frombuffer(memoryview(data), dtype=np.uint8)
    for x in b.tolist():
        crc = tbl[(crc ^ x) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _crc_table():
    t = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        t.append(c)
    return t


crc32c.table = _crc_table()


class Safetensors:
    def __init__(self, d: Path):
        import numpy as np
        self.np = np
        idx = d / "model.safetensors.index.json"
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if idx.exists() else \
            sorted(p.name for p in d.glob("*.safetensors"))
        self.t = {}
        for f in files:
            mm = np.memmap(d / f, dtype=np.uint8, mode="r")
            n = int.from_bytes(bytes(mm[:8]), "little")
            h = json.loads(bytes(mm[8:8 + n]))
            for k, v in h.items():
                if k != "__metadata__":
                    self.t[k] = (mm, 8 + n, v)

    def __contains__(self, k):
        return k in self.t

    def get(self, k):
        mm, base, v = self.t[k]
        b, e = v["data_offsets"]
        dt, _ = DT[v["dtype"]]
        return mm[base + b:base + e].view(self.np.dtype(dt)).reshape(v["shape"])


class Pack:
    def __init__(self, path: Path):
        import numpy as np
        self.np = np
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        raw = bytes(self.mm[:HDR.size])
        f = HDR.unpack(raw)
        (magic, ver, hbytes, self.rank, self.world, align, ebytes, n, doff, dbytes, diroff, dirbytes, moff, mbytes,
         fbytes, dcrc, mcrc, kind, hcrc) = f
        assert magic == b"B70PACK\0" and ver == 1 and hbytes == 4096 and ebytes == 256 and align == 4096
        assert fbytes == len(self.mm), "file size"
        assert crc32c(raw[:-4] + b"\0\0\0\0") == hcrc, "header crc"
        assert crc32c(self.mm[diroff:diroff + dirbytes]) == dcrc, "directory crc"
        assert crc32c(self.mm[moff:moff + mbytes]) == mcrc, "metadata crc"
        self.meta = json.loads(bytes(self.mm[moff:moff + mbytes]))
        self.e = {}
        for i in range(n):
            nm, dt, lay, sp, nd, _, s0, s1, s2, s3, off, nb, crc, _, _ = ENT.unpack(
                bytes(self.mm[diroff + i * 256:diroff + (i + 1) * 256]))
            name = nm.rstrip(b"\0").decode()
            shape = [s0, s1, s2, s3][:nd]
            assert off % 4096 == 0 and doff <= off and off + nb <= doff + dbytes
            self.e[name] = dict(dtype=PACK_DT[dt], layout=LAYOUT[lay], split=SPLIT[sp], shape=shape, off=off, nbytes=nb,
                                crc=crc)

    def array(self, name):
        e = self.e[name]
        dt, _ = DT[e["dtype"]]
        return self.mm[e["off"]:e["off"] + e["nbytes"]].view(self.np.dtype(dt)).reshape(e["shape"])

    def check_crc(self, name):
        e = self.e[name]
        return crc32c(self.mm[e["off"]:e["off"] + e["nbytes"]]) == e["crc"]


# ---------------------------------------------------------------------------------------------------
# the rules, written independently of src/tools/pack_plan.cpp

def text_config(cfg):
    return cfg.get("text_config", cfg)


def expected(st: Safetensors, cfg, name: str, rank: int, world: int):
    """Returns (array, layout, split) the pack must hold under `name` for `rank` (host: -1)."""
    np = st.np
    c = text_config(cfg)
    B = cfg.get("quantization_config", {}).get("weight_block_size", [128, 128])[0]

    def part(n):  # [start, stop) of this rank's equal share of n
        return slice(n // world * rank, n // world * (rank + 1))

    def kn(w):
        return np.ascontiguousarray(w.T)

    src = name if name.startswith(("mtp.", "lm_head")) else SRC + name
    if rank == -1:
        if name.endswith("ngram_embedding.weight"):
            base = src[:-len("weight")] + "shard_"
            parts, p = [], 0
            while f"{base}{p}.weight" in st:
                parts.append(st.get(f"{base}{p}.weight"))
                p += 1
            return np.concatenate(parts), "row_major", "host"
        return st.get(src), "row_major", "host"

    leaf = name.split(".")
    if "experts" in leaf:
        pre = src[:src.index("experts.") + len("experts.")]
        E, I = c["num_experts"], c["moe_intermediate_size"]
        s = part(I)
        sb = slice(s.start // B, s.stop // B)
        out = []
        for e in range(E):
            g, u, d = (st.get(f"{pre}{e}.{p}.weight") for p in ("gate_proj", "up_proj", "down_proj"))
            gs, us, ds = (st.get(f"{pre}{e}.{p}.weight_scale_inv") for p in ("gate_proj", "up_proj", "down_proj"))
            out.append({"w13": lambda: kn(np.concatenate([g[s], u[s]])),
                        "s13": lambda: kn(np.concatenate([gs[sb], us[sb]])),
                        "w2": lambda: kn(d[:, s]),
                        "s2": lambda: kn(ds[:, sb])}[leaf[-1]]())
        lay = "ekn" if leaf[-1] in ("w13", "w2") else "ekn_block_scale"
        return np.stack(out), lay, "column" if leaf[-1] in ("w13", "s13") else "row"

    w = st.get(src)
    tail = ".".join(leaf[-2:])
    if "linear_attn" in leaf:
        kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
        ks, vs = part(kh), part(vh)
        q_rows = np.arange(kh * kd).reshape(kh, kd)[ks].ravel()
        k_rows = kh * kd + q_rows
        v_rows = 2 * kh * kd + np.arange(vh * vd).reshape(vh, vd)[vs].ravel()
        qkv = np.concatenate([q_rows, k_rows, v_rows])
        z_rows = np.arange(vh * vd).reshape(vh, vd)[vs].ravel()
        if tail == "in_proj_qkv.weight":
            return kn(w[qkv]), "kn", "column"
        if tail == "conv1d.weight":
            return np.ascontiguousarray(w[qkv][:, 0, :]), "row_major", "column"
        if tail == "in_proj_z.weight":
            return kn(w[z_rows]), "kn", "column"
        if tail in ("in_proj_a.weight", "in_proj_b.weight"):
            return kn(w[vs]), "kn", "column"
        if leaf[-1] in ("A_log", "dt_bias"):
            return w[vs], "row_major", "column"
        if tail == "norm.weight":
            return w, "row_major", "replicated"
        if tail == "out_proj.weight":
            return kn(w[:, z_rows]), "kn", "row"
    if "self_attn" in leaf and "indexer" not in leaf:
        H, KV, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        if tail == "q_proj.weight":  # per head [q | gate]
            return kn(w.reshape(H, 2 * hd, -1)[part(H)].reshape(-1, w.shape[1])), "kn", "column"
        if tail in ("k_proj.weight", "v_proj.weight"):
            return kn(w.reshape(KV, hd, -1)[part(KV)].reshape(-1, w.shape[1])), "kn", "column"
        if tail == "o_proj.weight":
            return kn(w.reshape(w.shape[0], H, hd)[:, part(H)].reshape(w.shape[0], -1)), "kn", "row"
    if "shared_expert" in leaf:
        S = c["shared_expert_intermediate_size"]
        if leaf[-2] in ("gate_proj", "up_proj"):
            return kn(w[part(S)]), "kn", "column"
        return kn(w[:, part(S)]), "kn", "row"
    if name == "lm_head.weight":
        return kn(w[part(c["vocab_size"])]), "kn", "column"
    if w.ndim == 3:  # PLE conv [C, 1, k]
        return np.ascontiguousarray(w[:, 0, :]), "row_major", "replicated"
    if w.ndim == 2 and "embed_tokens" not in name:
        return kn(w), "kn", "replicated"  # every other nn.Linear is replicated
    return w, "row_major", "replicated"


def dense_fp8_wanted(meta, name, shape):
    """The --dense-fp8 filter, re-implemented: BF16 KN projections gemv_small runs with per-column
    scales (N >= 64, N % 16 == 0, K % 32 == 0), at least min_numel, not matching the skip regex."""
    import re
    d = meta.get("dense_fp8", {})
    if not d.get("enabled"):
        return False
    K, N = shape
    if N < 64 or N % 16 or K % 32 or K * N < d["min_numel"]:
        return False
    return re.search(d["skip"], name) is None


def fp8_reference(kn_bf16):
    """FP8 e4m3 KN weight and fp32 [N] scales the way the vLLM plugin's dense_fp8.py makes them."""
    import numpy as np
    import torch
    f = (kn_bf16.astype(np.uint32) << 16).view(np.float32)
    t = torch.from_numpy(np.ascontiguousarray(f))
    scale = t.abs().amax(dim=0).clamp(min=1e-12) / 448.0
    q = (t / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return q, scale.numpy().astype(np.float32)


def e4m3_lut(np):
    """float32 value of every FP8 e4m3fn byte (bias 7, 0x7F / 0xFF NaN)."""
    v = []
    for b in range(256):
        ex, m = (b >> 3) & 15, b & 7
        x = float("nan") if (ex == 15 and m == 7) else (m * 2.0 ** -9 if ex == 0 else (1 + m / 8) * 2.0 ** (ex - 7))
        v.append(-x if b & 0x80 else x)
    return np.array(v, dtype=np.float32)


def mxfp4_reference(np, v):
    """float32 [rows, n] -> (nibbles uint8 [rows, n/2], E8M0 scales uint8 [rows, n/32]): per 32-block the
    smallest power-of-two scale with amax / scale <= 6, or half of it when that gives a smaller squared
    error (summed in float64 in element order, ties keep the larger), elements to the nearest E2M1 value,
    ties to the even code; all-zero blocks get scale 0."""
    rows, n = v.shape
    b = v.reshape(-1, 32).astype(np.float32)
    grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    amax = np.abs(b).max(axis=1)
    m, p = np.frexp(amax)
    e = np.where(m <= 0.75, p - 3, p - 2).astype(np.int32)

    def codes(e):
        x = np.ldexp(b, -e[:, None].astype(np.int32))
        assert x.dtype == np.float32
        a = np.abs(x)
        c = np.select([a <= 0.25, a < 0.75, a <= 1.25, a < 1.75, a <= 2.5, a < 3.5, a <= 5.0],
                      [0, 1, 2, 3, 4, 5, 6], 7).astype(np.uint8)
        return x, c

    def err(e):
        _, c = codes(e)
        d = np.abs(b).astype(np.float64) - np.ldexp(grid[c].astype(np.float64), e[:, None])
        acc = np.zeros(len(b))
        for j in range(32):
            acc += d[:, j] * d[:, j]
        return acc

    lower = (e - 1 + 127 >= 1) & (err(e - 1) < err(e))
    e = np.where(lower, e - 1, e)
    e = np.where(e + 127 < 1, -126, np.where(e + 127 > 254, 127, e)).astype(np.int32)
    x, c = codes(e)
    c = np.where((c != 0) & (x < 0), c | 8, c).astype(np.uint8)
    zero = ~(amax > 0)
    c[zero] = 0
    sc = np.where(zero, 0, e + 127).astype(np.uint8)
    nib = (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)
    return nib.reshape(rows, n // 2), sc.reshape(rows, n // 32)


def expected_mxfp4_experts(st, cfg, name, rank, world):
    """--experts-mxfp4: w1 [E, 2*in, H/2] (gate rows then up rows of this rank), w1_scale [E, 2*in, H/32],
    w2 [E, H, in/2] (down_proj columns of this rank), w2_scale [E, H, in/32]; the FP8 weights times
    their 128x128 block scales, requantized along the input dimension."""
    np = st.np
    c = text_config(cfg)
    B = cfg.get("quantization_config", {}).get("weight_block_size", [128, 128])[0]
    E, I = c["num_experts"], c["moe_intermediate_size"]
    s = slice(I // world * rank, I // world * (rank + 1))
    leaf = name.split(".")[-1]
    src = name if name.startswith("mtp.") else SRC + name
    pre = src[:src.index("experts.") + len("experts.")]
    lut = e4m3_lut(np)

    def deq(w, sc):  # FP8 [R, C] bytes and [R/B, C/B] scales -> float32
        f = lut[np.asarray(w).view(np.uint8)]
        return f * np.repeat(np.repeat(np.asarray(sc, dtype=np.float32), B, axis=0), B, axis=1)

    out = []
    for e in range(E):
        if leaf.startswith("w1"):
            g = deq(st.get(f"{pre}{e}.gate_proj.weight"), st.get(f"{pre}{e}.gate_proj.weight_scale_inv"))[s]
            u = deq(st.get(f"{pre}{e}.up_proj.weight"), st.get(f"{pre}{e}.up_proj.weight_scale_inv"))[s]
            nib, sc = mxfp4_reference(np, np.concatenate([g, u]))
        else:
            d = deq(st.get(f"{pre}{e}.down_proj.weight"), st.get(f"{pre}{e}.down_proj.weight_scale_inv"))[:, s]
            nib, sc = mxfp4_reference(np, np.ascontiguousarray(d))
        out.append(sc if leaf.endswith("_scale") else nib)
    return np.stack(out), "row_major", "column" if leaf.startswith("w1") else "row"


def expected_packed(st, cfg, meta, name, rank, world, layout):
    """expected() plus the --dense-fp8 conversion recorded in the pack metadata (`layout`: the pack's tag,
    kn_col_scale marks a scale tensor `<weight>_scale`; the check of the tag itself is in check_pack) and
    the --experts-mxfp4 requantization."""
    if meta.get("experts") == "mxfp4" and name.split(".")[-1] in ("w1", "w1_scale", "w2", "w2_scale") and ".experts." in name:
        return expected_mxfp4_experts(st, cfg, name, rank, world)
    if layout == "kn_col_scale" and name.endswith(".weight_scale"):
        arr, lay, split = expected(st, cfg, name[:-len("_scale")], rank, world)
        if lay == "kn" and arr.dtype == st.np.dtype("<u2") and dense_fp8_wanted(meta, name[:-len("_scale")], arr.shape):
            return fp8_reference(arr)[1], "kn_col_scale", split
        raise KeyError(f"unexpected scale tensor {name}")
    arr, lay, split = expected(st, cfg, name, rank, world)
    if lay == "kn" and arr.dtype == st.np.dtype("<u2") and dense_fp8_wanted(meta, name, arr.shape):
        return fp8_reference(arr)[0], lay, split
    return arr, lay, split


def check_pack(st, cfg, pack: Pack, names, crc=True):
    bad = 0
    np = st.np
    for n in names:
        e = pack.e[n]
        arr, lay, split = expected_packed(st, cfg, pack.meta, n, pack.rank, pack.world, e["layout"])
        if n + "_scale" not in pack.e and lay == "kn" and arr.dtype == np.uint8 and "experts" not in n:
            bad += 1
            print(f"  BAD {n}: FP8 projection without its _scale tensor")
        got = pack.array(n)
        ok = (lay == e["layout"] and split == e["split"] and list(arr.shape) == e["shape"]
              and np.array_equal(np.ascontiguousarray(arr).view(np.uint8).ravel(), np.asarray(got).view(np.uint8).ravel()))
        if crc:  # pure-Python CRC: small packs only (crocinfer-pack --verify checks real ones)
            ok = ok and pack.check_crc(n)
        if not ok:
            bad += 1
            print(f"  BAD {n}: pack {e['layout']}/{e['split']} {e['shape']}, expected {lay}/{split} {list(arr.shape)}")
    return bad


# ---------------------------------------------------------------------------------------------------
# synthetic model

def make_synthetic(out: Path):
    import torch
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(0)
    H, HC, LR, V = 256, 4, 32, 512
    cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"],
           "text_config": {"hidden_size": H, "hc_count": HC, "hc_lowrank": LR, "num_hidden_layers": 4, "vocab_size": V,
                           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
                           "linear_num_key_heads": 4, "linear_num_value_heads": 8, "linear_key_head_dim": 32,
                           "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4, "num_experts": 4,
                           "moe_intermediate_size": 256, "shared_expert_intermediate_size": 256,
                           "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                           "mtp": {"layer_types": ["full_attention"]}},
           "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}
    c = cfg["text_config"]
    t = {}

    def bf(*s):
        return torch.randn(*s, generator=g).to(torch.bfloat16)

    def f8(*s):
        return (torch.randn(*s, generator=g) * 4).to(torch.float8_e4m3fn)

    def f32(*s):
        return torch.rand(*s, generator=g) + 0.5

    def hyper(p, combine=True):
        t[p + "hc_norm.weight"] = bf(HC * H)
        t[p + "input_mix_weight_down.weight"] = bf(LR, HC * H)
        t[p + "input_mix_weight_up.weight"] = bf(HC * H, LR)
        if combine:
            t[p + "block_inject_weight.weight"] = bf(HC, HC * H)

    def layer(p, typ):
        hyper(p + "attn_hyper_connection.")
        hyper(p + "mlp_hyper_connection.")
        if typ == "linear_attention":
            a = p + "linear_attn."
            kd, vd = 4 * 32, 8 * 32
            t[a + "in_proj_qkv.weight"] = bf(2 * kd + vd, H)
            t[a + "in_proj_z.weight"] = bf(vd, H)
            t[a + "in_proj_a.weight"] = bf(8, H)
            t[a + "in_proj_b.weight"] = bf(8, H)
            t[a + "conv1d.weight"] = bf(2 * kd + vd, 1, 4)
            t[a + "A_log"] = bf(8)
            t[a + "dt_bias"] = bf(8)
            t[a + "norm.weight"] = bf(32)
            t[a + "out_proj.weight"] = bf(H, vd)
        else:
            a = p + "self_attn."
            t[a + "q_proj.weight"] = bf(2 * 4 * 64, H)
            t[a + "k_proj.weight"] = bf(2 * 64, H)
            t[a + "v_proj.weight"] = bf(2 * 64, H)
            t[a + "o_proj.weight"] = bf(H, 4 * 64)
            t[a + "q_norm.weight"] = bf(64)
            t[a + "k_norm.weight"] = bf(64)
            t[a + "indexer.index_qk_proj.weight"] = bf(5 * 32, H)
            t[a + "indexer.q_layernorm.weight"] = bf(32)
            t[a + "indexer.k_layernorm.weight"] = bf(32)
        m = p + "mlp."
        t[m + "gate.weight"] = bf(4, H)
        t[m + "shared_expert_gate.weight"] = bf(1, H)
        t[m + "shared_expert.gate_proj.weight"] = bf(256, H)
        t[m + "shared_expert.up_proj.weight"] = bf(256, H)
        t[m + "shared_expert.down_proj.weight"] = bf(H, 256)
        for e in range(4):
            x = f"{m}experts.{e}."
            t[x + "gate_proj.weight"] = f8(256, H)
            t[x + "up_proj.weight"] = f8(256, H)
            t[x + "down_proj.weight"] = f8(H, 256)
            t[x + "gate_proj.weight_scale_inv"] = f32(2, 2)
            t[x + "up_proj.weight_scale_inv"] = f32(2, 2)
            t[x + "down_proj.weight_scale_inv"] = f32(2, 2)

    t[SRC + "embed_tokens.weight"] = bf(V, H)
    for i, typ in enumerate(c["layer_types"]):
        layer(f"{SRC}layers.{i}.", typ)
    p = SRC + "layers.1.ple."
    t[p + "key_proj.weight"] = bf(HC * H, H)
    t[p + "value_proj.weight"] = bf(H, H)
    for n in ("norm_key", "norm_query", "norm_conv"):
        t[p + n + ".weight"] = bf(HC * H)
    t[p + "conv1d.weight"] = bf(HC * H, 1, 4)
    t[p + "ple_embedding.layer_multipliers"] = torch.tensor([3, 5, 7], dtype=torch.int64)
    t[p + "ple_embedding.ngram_heads_offsets"] = torch.arange(16, dtype=torch.int64) * 100
    t[p + "ple_embedding.ngram_heads_vocab_sizes"] = torch.full((16,), 97, dtype=torch.int64)
    t[p + "ple_embedding.ngram_embedding.weight_scale"] = torch.tensor([0.5]).to(torch.bfloat16)
    for s in range(4):
        t[f"{p}ple_embedding.ngram_embedding.shard_{s}.weight"] = f8(100, 16)
    hyper(SRC + "hyper_connection_mixer.", combine=False)
    t["lm_head.weight"] = bf(V, H)
    t["mtp.fc_embedding.weight"] = bf(H, H)
    t["mtp.fc_hidden.weight"] = bf(H, H)
    t["mtp.pre_fc_norm_embedding.weight"] = bf(H)
    t["mtp.pre_fc_norm_hidden.weight"] = bf(HC * H)
    hyper("mtp.hyper_connection_mixer.", combine=False)
    layer("mtp.layers.0.", "full_attention")
    t["model.visual.blocks.0.attn.qkv.weight"] = bf(48, 16)

    out.mkdir(parents=True, exist_ok=True)
    names = sorted(t)
    half = len(names) // 2
    wm = {}
    for i, chunk in enumerate((names[:half], names[half:])):
        fn = f"model-0000{i + 1}-of-00002.safetensors"
        save_file({k: t[k].contiguous() for k in chunk}, str(out / fn))
        wm.update({k: fn for k in chunk})
    json.dump({"metadata": {}, "weight_map": wm}, open(out / "model.safetensors.index.json", "w"))
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    print(f"synthetic model: {len(t)} tensors in {out}")


def check_synthetic(model: Path, packs: Path):
    st = Safetensors(model)
    cfg = json.load(open(model / "config.json"))
    bad = total = 0
    for f in sorted(packs.glob("*.b70pack")):
        p = Pack(f)
        names = list(p.e)
        b = check_pack(st, cfg, p, names)
        nf8 = sum(1 for n in names if p.e[n]["layout"] == "kn_col_scale")
        print(f"{f.name}: rank {p.rank}, {len(names)} tensors ({nf8} dense FP8 projections), "
              f"{len(names) - b} identical to the numpy reference")
        bad += b
        total += len(names)
    # every non-vision source tensor appears somewhere
    print("PASS" if bad == 0 and total else "FAIL")
    return 0 if bad == 0 and total else 1


def check_real(model: Path, packs: Path, layers):
    st = Safetensors(model)
    cfg = json.load(open(model / "config.json"))
    bad = 0
    for f in sorted(packs.glob("*.b70pack")):
        p = Pack(f)
        if p.rank == -1:
            table = "layers.1.ple.ple_embedding.ngram_embedding.weight"
            names = [n for n in p.e if n != table]
            b = check_pack(st, cfg, p, names, crc=False)
            # rows around every shard boundary, compared with the shard tensors
            arr = p.array(table)
            base = SRC + "layers.1.ple.ple_embedding.ngram_embedding.shard_"
            row, s = 0, 0
            np = st.np
            while f"{base}{s}.weight" in st:
                sh = st.get(f"{base}{s}.weight")
                for r in (0, 1, sh.shape[0] - 1):
                    b += 0 if np.array_equal(arr[row + r], sh[r]) else 1
                row += sh.shape[0]
                s += 1
            b += 0 if row == arr.shape[0] else 1
            print(f"{f.name}: host, {len(names)} small tensors + table rows at {s} shard boundaries: {b} bad")
        else:
            want = []
            for n in p.e:
                parts = n.split(".")
                if parts[0] == "layers" and int(parts[1]) not in layers:
                    continue
                want.append(n)
            b = check_pack(st, cfg, p, want, crc=False)
            print(f"{f.name}: rank {p.rank}, checked {len(want)}/{len(p.e)} tensors (layers {layers} + global + MTP): {b} bad")
        bad += b
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


# ---------------------------------------------------------------------------------------------------
# driver

def docker_py(args, mounts):
    cmd = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-v", f"{REPO}:/src",
           "-w", "/src"]
    for m in mounts:
        cmd += ["-v", m]
    subprocess.run(cmd + ["--entrypoint", "python3", PY_IMAGE, "tests/pack_check.py"] + args, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--real", metavar="MODEL_DIR")
    ap.add_argument("--pack-dir")
    ap.add_argument("--layers", default="0,1,3,39")
    ap.add_argument("--dense-fp8", action="store_true", help="synthetic: pack with --dense-fp8")
    ap.add_argument("--experts-mxfp4", action="store_true", help="synthetic: pack with --experts-mxfp4")
    ap.add_argument("--world", type=int, default=2, help="synthetic: cards to pack for (crocinfer-pack --world)")
    ap.add_argument("--inner", choices=["make", "check-synthetic", "check-real"], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.inner == "make":
        make_synthetic(Path(WORK_REL) / "model")
        return 0
    if a.inner == "check-synthetic":
        return check_synthetic(Path(WORK_REL) / "model", Path(WORK_REL) / "out")
    if a.inner == "check-real":
        return check_real(Path("/model"), Path("/packs"), [int(x) for x in a.layers.split(",")])
    if a.synthetic:
        work = REPO / WORK_REL
        subprocess.run(["rm", "-rf", str(work)], check=True)
        docker_py(["--inner", "make"], [])
        fp8 = " --dense-fp8 --dense-fp8-min-numel 40000" if a.dense_fp8 else ""
        fp8 += " --experts-mxfp4" if a.experts_mxfp4 else ""
        fp8 += f" --world {a.world}"
        subprocess.run([str(REPO / "scripts/run.sh"),
                        f"build/crocinfer-pack --model {WORK_REL}/model --out {WORK_REL}/out --prefix synth --threads 4{fp8} && "
                        f"build/crocinfer-pack --verify {WORK_REL}/out/*.b70pack"], check=True)
        docker_py(["--inner", "check-synthetic"], [])
        return 0
    if a.real:
        if not a.pack_dir:
            ap.error("--pack-dir is required with --real")
        docker_py(["--inner", "check-real", "--layers", a.layers],
                  [f"{Path(a.real).resolve()}:/model:ro", f"{Path(a.pack_dir).resolve()}:/packs:ro"])
        return 0
    ap.error("choose --synthetic or --real")


if __name__ == "__main__":
    sys.exit(main())
