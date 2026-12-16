# SPDX-License-Identifier: Apache-2.0
"""Export oracle test cases for the glue kernels (GDN core, MoE glue, lm_head) in the per-rank
layouts the kernels take at TP = 2. Inputs come from the oracle dumps (ref/oracle) and the
checkpoint; outputs are raw little-endian files read by tests/test_oracle.cpp.

Runs where torch + safetensors are available (the qwen4-vllm-xpu:dev image, CPU only):

  python3 export_cases.py --model <checkpoint dir> --dumps <ref/dumps> --out <dir> [--prompt en]

Writes (all under --out, nothing is committed: the directory belongs in build/):
  gdn_<step>/r<rank>/*.bin   layer 0 GDN core inputs, expected norm_out / state / conv state
  moe_<step>/r<rank>/*.bin   layer 0 MoE weights in kernel layout, inputs, expected outputs
  lm_<step>/r<rank>/*.bin    lm_head rows of the rank, final hidden, expected logits
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

P = "model.language_model.layers.0."
TP = 2


class Ckpt:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def get(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.d, f), "pt")
        return self.files[f].get_tensor(name)


def load_dump(dumps, prompt, step, name):
    a = np.load(os.path.join(dumps, prompt, step, name + ".npy"))
    return a


def to_bf16(a):
    """Dumped bf16 tensors are stored as float32 or uint16 views; return a torch bf16 tensor."""
    if a.dtype == np.uint16:
        return torch.from_numpy(a.astype(np.int32)).to(torch.int16).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(a)).to(torch.bfloat16)


def save(d, name, t):
    os.makedirs(d, exist_ok=True)
    if isinstance(t, torch.Tensor):
        t = t.contiguous()
        if t.dtype == torch.bfloat16:
            arr = t.view(torch.int16).numpy().view(np.uint16)
        elif t.dtype == torch.float8_e4m3fn:
            arr = t.view(torch.uint8).numpy()
        else:
            arr = t.numpy()
    else:
        arr = np.ascontiguousarray(t)
    arr.tofile(os.path.join(d, name + ".bin"))


def export_gdn(ck, dumps, prompt, step, out):
    x = to_bf16(load_dump(dumps, prompt, step, "L00.attn_hc.mixed_input"))
    T = x.shape[0]
    qkv = to_bf16(load_dump(dumps, prompt, step, "L00.gdn.qkv_proj"))
    z = to_bf16(load_dump(dumps, prompt, step, "L00.gdn.z")).reshape(T, -1)
    norm_out = to_bf16(load_dump(dumps, prompt, step, "L00.gdn.norm_out"))
    state_out = torch.from_numpy(load_dump(dumps, prompt, step, "L00.gdn.state")).float()
    decode = step != "prefill"
    if decode:
        cs_in = to_bf16(load_dump(dumps, prompt, step, "L00.gdn.conv_state_in"))  # [8192, 4]
        st_in = torch.from_numpy(load_dump(dumps, prompt, step, "L00.gdn.state_in")).float()
    else:
        cs_in = torch.zeros(8192, 4, dtype=torch.bfloat16)
        st_in = torch.zeros(32, 128, 128)
    wqkv = ck.get(P + "linear_attn.in_proj_qkv.weight")
    wa = ck.get(P + "linear_attn.in_proj_a.weight")
    wb = ck.get(P + "linear_attn.in_proj_b.weight")
    conv_w = ck.get(P + "linear_attn.conv1d.weight").reshape(8192, 4)
    A_log = ck.get(P + "linear_attn.A_log")
    dt_bias = ck.get(P + "linear_attn.dt_bias")
    norm_w = ck.get(P + "linear_attn.norm.weight")
    print("gdn dtypes", A_log.dtype, dt_bias.dtype, norm_w.dtype, conv_w.dtype)
    # Sanity: our recomputation of the projection matches the dump (same CPU bf16 GEMM).
    d = (F.linear(x, wqkv).float() - qkv.float()).abs().max().item()
    print(f"gdn {step}: T={T} qkv recompute max diff {d}")
    a = F.linear(x, wa)  # [T, 32] bf16
    b = F.linear(x, wb)
    beta_ref = to_bf16(load_dump(dumps, prompt, step, "L00.gdn.beta"))
    print("  beta recompute max diff", (torch.sigmoid(b).float() - beta_ref.float()).abs().max().item())
    hist = torch.cat([cs_in.transpose(0, 1).float(), qkv.float()], 0)  # [4 + T, 8192], oldest first
    for r in range(TP):
        rd = os.path.join(out, f"gdn_{step}", f"r{r}")
        ch = torch.cat([torch.arange(r * 1024, (r + 1) * 1024), torch.arange(2048 + r * 1024, 2048 + (r + 1) * 1024),
                        torch.arange(4096 + r * 2048, 4096 + (r + 1) * 2048)])
        hv = slice(r * 16, (r + 1) * 16)
        save(rd, "qkv", qkv[:, ch])
        save(rd, "z", z[:, r * 2048:(r + 1) * 2048])
        save(rd, "a", a[:, hv])
        save(rd, "b", b[:, hv])
        save(rd, "conv_w", conv_w[ch])
        save(rd, "A_log", A_log[hv].to(torch.bfloat16))
        save(rd, "dt_bias", dt_bias[hv].to(torch.bfloat16))
        save(rd, "norm_w", norm_w.to(torch.bfloat16))
        save(rd, "conv_state", cs_in[ch, 1:4].transpose(0, 1))      # [3][C]
        save(rd, "state", st_in[hv].transpose(1, 2))                 # [h][v][k]
        save(rd, "exp_out", norm_out[:, r * 2048:(r + 1) * 2048])
        save(rd, "exp_state", state_out[hv].transpose(1, 2))
        save(rd, "exp_conv_state", hist[-3:, ch].to(torch.bfloat16))
        with open(os.path.join(rd, "meta.txt"), "w") as f:
            f.write(f"{T}\n")


def export_moe(ck, dumps, prompt, step, out, max_tokens=8):
    x = to_bf16(load_dump(dumps, prompt, step, "L00.mlp_hc.mixed_input"))[:max_tokens]
    T = x.shape[0]
    names = ["router.logits", "router.topk_weights", "moe.shared_gate_logit", "moe.shared_out",
             "moe.routed_out", "moe.out"]
    exp = {n: to_bf16(load_dump(dumps, prompt, step, "L00." + n))[:T] for n in names}
    ids = load_dump(dumps, prompt, step, "L00.router.topk_ids")[:T].astype(np.int32)
    wr = ck.get(P + "mlp.gate.weight")
    print(f"moe {step}: T={T} router recompute max diff",
          (F.linear(x, wr).float() - exp["router.logits"].float()).abs().max().item())
    for r in range(TP):
        rd = os.path.join(out, f"moe_{step}", f"r{r}")
        save(rd, "x", x)
        save(rd, "exp_logits", exp["router.logits"])
        save(rd, "exp_ids", ids)
        save(rd, "exp_w", exp["router.topk_weights"])
        save(rd, "exp_sgate_logit", exp["moe.shared_gate_logit"])
        save(rd, "exp_shared", exp["moe.shared_out"])
        save(rd, "exp_routed", exp["moe.routed_out"])
        save(rd, "exp_out", exp["moe.out"])
        with open(os.path.join(rd, "meta.txt"), "w") as f:
            f.write(f"{T}\n")


def export_moe_weights(ck, out):
    """Layer 0 MoE weights of each rank in kernel layout (moe_w/r<rank>/)."""
    wr = ck.get(P + "mlp.gate.weight")
    sg = ck.get(P + "mlp.shared_expert.gate_proj.weight")
    su = ck.get(P + "mlp.shared_expert.up_proj.weight")
    sd = ck.get(P + "mlp.shared_expert.down_proj.weight")
    seg = ck.get(P + "mlp.shared_expert_gate.weight")
    E = 256
    ew = {}
    for e in range(E):
        for pn in ("gate", "up", "down"):
            ew[(e, pn)] = (ck.get(P + f"mlp.experts.{e}.{pn}_proj.weight"),
                           ck.get(P + f"mlp.experts.{e}.{pn}_proj.weight_scale_inv"))
    for r in range(TP):
        rd = os.path.join(out, "moe_w", f"r{r}")
        rows = slice(r * 256, (r + 1) * 256)
        save(rd, "wcat", torch.cat([wr, sg[rows], su[rows], seg], 0))   # [769, 2048]
        save(rd, "wdown", sd[:, rows])                                    # [2048, 256]
        w13 = torch.empty(E, 2048, 512, dtype=torch.uint8)
        s13 = torch.empty(E, 16, 4, dtype=torch.float32)
        w2 = torch.empty(E, 256, 2048, dtype=torch.uint8)
        s2 = torch.empty(E, 2, 16, dtype=torch.float32)
        for e in range(E):
            g, gs = ew[(e, "gate")]
            u, us = ew[(e, "up")]
            dn, ds = ew[(e, "down")]
            w13[e, :, :256] = g[rows].view(torch.uint8).t()
            w13[e, :, 256:] = u[rows].view(torch.uint8).t()
            s13[e, :, :2] = gs[r * 2:(r + 1) * 2].t()
            s13[e, :, 2:] = us[r * 2:(r + 1) * 2].t()
            w2[e] = dn[:, rows].view(torch.uint8).t()
            s2[e] = ds[:, r * 2:(r + 1) * 2].t()
        save(rd, "w13", w13)
        save(rd, "s13", s13)
        save(rd, "w2", w2)
        save(rd, "s2", s2)


def export_lm(ck, dumps, prompt, step, out):
    h = to_bf16(load_dump(dumps, prompt, step, "final.hidden"))[-1:]
    logits = load_dump(dumps, prompt, step, "logits").astype(np.float32)
    w = ck.get("lm_head.weight")
    n = w.shape[0] // TP
    for r in range(TP):
        rd = os.path.join(out, f"lm_{step}", f"r{r}")
        save(rd, "x", h)
        save(rd, "w", w[r * n:(r + 1) * n])
        save(rd, "exp_logits", logits[r * n:(r + 1) * n])
        with open(os.path.join(rd, "meta.txt"), "w") as f:
            f.write(f"1 {n}\n")
    top = load_dump(dumps, prompt, step, "top20_ids").astype(np.int32)
    save(os.path.join(out, f"lm_{step}"), "exp_top20", top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="en")
    ap.add_argument("--what", default="gdn,moe,lm")
    a = ap.parse_args()
    ck = Ckpt(a.model)
    what = a.what.split(",")
    for step in ("prefill", "decode1"):
        if "gdn" in what:
            export_gdn(ck, a.dumps, a.prompt, step, a.out)
        if "moe" in what:
            export_moe(ck, a.dumps, a.prompt, step, a.out)
    if "moe" in what:
        export_moe_weights(ck, a.out)
    if "lm" in what:
        export_lm(ck, a.dumps, a.prompt, "decode1", a.out)


if __name__ == "__main__":
    main()
