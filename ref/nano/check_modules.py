# SPDX-License-Identifier: Apache-2.0
# The functions marked "official" are copied from vLLM (Apache-2.0, Copyright contributors to the vLLM project),
# including Mistral AI's vLLM implementation of the model; see NOTICE.
"""Unit cross-checks of nano_ref.py against the plain-torch code paths of Mistral's vLLM
implementation, on real checkpoint weights. The official functions are copied verbatim
below (marked "official"), with only imports and device handling removed, because that
vLLM fork cannot be imported in the CPU image. The Triton / CUDA kernels cannot run here.

    SCRIPT=check_modules.py MODEL=... ref/nano/run.sh        # writes check_modules.json
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nano_ref as R  # noqa: E402

# ---------------------------------------------------------------- official (copied) code

# vllm/model_executor/layers/quantization/utils/mxfp4_utils.py
_E2M1_VALUES = (
    *(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
    *(-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
)
_MXFP4_BLOCK_SIZE = 32


def official_dequantize_mxfp4_e8m0(weight, scale, out_dtype):
    raw = weight.view(torch.uint8)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=raw.device)
    values = torch.stack((lut[(raw & 0xF).int()], lut[(raw >> 4).int()]), dim=-1).view(
        *scale.shape, _MXFP4_BLOCK_SIZE
    )
    values *= scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    return values.view(*raw.shape[:-1], -1).to(out_dtype)


# vllm/models/mistral/mistral_large5/nvidia/model.py (quantize_weight_to_mxfp8)
def official_quantize_weight_to_mxfp8(weight, scale):
    m, n = scale.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    finfo = torch.finfo(torch.float8_e4m3fn)
    scaled = weight.float().view(m, bm, n, bn) / scale.float().view(m, 1, n, 1)
    return scaled.clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn).view(weight.shape)


# tests/models/nemotron_shortcut/test_gdp_kernels.py (_normalize, _step)
KEY = 128


def _normalize(x, dtype=torch.float32):
    x = x.to(dtype)
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def official_step(mixer, state, q, k, v, a, b, l2norm=True):
    dtype = state.dtype

    def norm(x):
        return _normalize(x, dtype) if l2norm else x.to(dtype)

    A_log, dt_bias = mixer.A_log.to(dtype), mixer.dt_bias.to(dtype)
    decay = (-A_log.exp() * F.softplus(a.to(dtype) + dt_bias)).exp()
    state *= decay[:, :, None, None]
    for j in range(mixer.num_householder):
        key = norm(k[:, j])
        residual = v[:, j].to(dtype) - (state * key[:, :, None]).sum(-1)
        beta = b[:, j].to(dtype).sigmoid()[:, :, None]
        state += (beta * residual)[:, :, :, None] * key[:, :, None]
    return (state * norm(q)[:, :, None]).sum(-1) / KEY**0.5


# tests/kernels/mamba/test_causal_conv1d.py (causal_conv1d_ref, causal_conv1d_update_ref)
def official_causal_conv1d_ref(x, weight, bias=None, initial_states=None, return_final_states=False,
                               final_states_out=None, activation="silu"):
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states, x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]
    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(dtype_in)
        final_states_out = final_states
    out = (out if activation is None else F.silu(out)).to(dtype=dtype_in)
    return (out, None) if not return_final_states else (out, final_states_out)


def official_causal_conv1d_update_ref(x, conv_state, weight, bias=None, activation=None):
    dtype_in = x.dtype
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)
    batch, dim, seqlen = x.shape
    width = weight.shape[1]
    state_len = conv_state.shape[-1]
    x_new = torch.cat([conv_state, x], dim=-1).to(weight.dtype)
    conv_state.copy_(x_new[:, :, -state_len:])
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=dim)[:, :, -seqlen:]
    if unsqueeze:
        out = out.squeeze(-1)
    return (out if activation is None else F.silu(out)).to(dtype=dtype_in)


# vllm/model_executor/layers/layernorm.py (RMSNormGated.forward_static)
def official_rmsnorm_gated(x, z, weight, epsilon, orig_dtype, group_size=None, norm_before_gate=True,
                           activation="swish"):
    x = x.float()
    weight = weight.float()
    if z is not None:
        z = z.float()
    act_fn = F.sigmoid if activation == "sigmoid" else F.silu
    if z is not None and not norm_before_gate:
        x = x * act_fn(z)
    if group_size is None:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        out = x * torch.rsqrt(variance + epsilon) * weight
    else:
        x_group = x.unflatten(-1, (-1, group_size))
        variance = x_group.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_group * torch.rsqrt(variance + epsilon)
        out = x_normed.flatten(-2) * weight
    if z is not None and norm_before_gate:
        out *= act_fn(z)
    return out.to(orig_dtype)


# vllm/models/mistral/mistral_large5/nvidia/moe.py (torch path of sigmoid_bias_routing, clamped_relu2)
def official_sigmoid_bias_routing(gating_output, topk, *, router_biases, routed_scale, bias_space):
    logits = gating_output.float()
    scores = torch.sigmoid(logits)
    bias = router_biases.float()
    keys = logits + bias if bias_space == "logit" else scores + bias
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    return topk_weights, topk_ids


def official_clamped_relu2(input, clamp_scale):
    clamped = clamp_scale * torch.tanh(input.float() / clamp_scale)
    clamped = clamped.to(input.dtype)
    return torch.relu(clamped).square()


# vllm/models/mistral/mistral_large5/nvidia/wide_residual.py (WideResidualReadout.read,
# WideResidualConnection.write)
def official_read(read_logit, hidden_states, n):
    residuals = hidden_states.unflatten(-1, (n, -1))
    factors = torch.sigmoid(read_logit.float())
    return torch.matmul(factors.to(residuals.dtype), residuals)


def official_write(write_logit, retention_logit, max_forget, hidden_states, update, n):
    residuals = hidden_states.unflatten(-1, (n, -1))
    shape = (1,) * (residuals.ndim - 2) + (n, 1)
    write = (2 * torch.sigmoid(write_logit.float())).to(residuals.dtype).view(shape)
    retention = (1 - max_forget * torch.sigmoid(-retention_logit.float())).to(residuals.dtype).view(shape)
    return torch.addcmul(residuals * retention, update.to(residuals.dtype).unsqueeze(-2), write).flatten(-2)


# vllm/v1/attention/ops/rocm_aiter_mla_sparse.py (fp8_mqa_logits_torch)
def official_fp8_mqa_logits_torch(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
    k_fp8, scale = kv
    seq_len_kv = k_fp8.shape[0]
    k = k_fp8.to(torch.bfloat16)
    q = q.to(torch.bfloat16)
    mask_lo = torch.arange(0, seq_len_kv)[None, :] >= cu_seqlen_ks[:, None]
    mask_hi = torch.arange(0, seq_len_kv)[None, :] < cu_seqlen_ke[:, None]
    mask = mask_lo & mask_hi
    score = torch.einsum("mhd,nd->hmn", q, k).float() * scale.reshape(-1)
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    return logits.masked_fill(~mask, float("-inf"))


# ---------------------------------------------------------------- checks


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


class _Mixer:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", default="/dumps")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    cfg = R.Cfg(json.load(open(os.path.join(args.model, "params.json"))))
    ck = R.Checkpoint(args.model)
    store = R.Store(ck, "fp8", True, 1.0)
    model = R.Nano(cfg, store, R.Numerics())
    res = {}
    t0 = time.time()

    # 1. MXFP4 expert dequant: byte LUT vs official, bit exact
    p, s = ck.get("layers.5.experts.17.w1.weight"), ck.get("layers.5.experts.17.w1.weight_scale")
    a = R.dequant_mxfp4(p, s)
    b = official_dequantize_mxfp4_e8m0(p, s, torch.float32)
    p2, s2 = ck.get("layers.5.experts.17.w2.weight"), ck.get("layers.5.experts.17.w2.weight_scale")
    res["mxfp4_dequant_bit_exact"] = bool(torch.equal(a, b) and torch.equal(R.dequant_mxfp4(p2, s2), official_dequantize_mxfp4_e8m0(p2, s2, torch.float32)))

    # 2. MXFP8 weight quantization of a qscale'd weight vs official quantize_weight_to_mxfp8
    w, qs = ck.get("layers.5.attention.wq.weight"), ck.get("layers.5.attention.wq.qscale_weight")
    off = (official_quantize_weight_to_mxfp8(w, qs).float().view(qs.shape[0], 1, qs.shape[1], -1)
           * qs.view(qs.shape[0], 1, qs.shape[1], 1)).view(w.shape)
    mine = R.qdq_mxfp8_weight(w, qs).float()
    res["mxfp8_weight_qdq_bit_exact"] = bool(torch.equal(off, mine))
    res["mxfp8_weight_qdq_rel_change_vs_bf16"] = rel(mine, w.float())
    lp = (qs.log2() % 1 == 0).all().item()
    res["qscale_all_powers_of_two"] = bool(lp)

    # 3. GDP mixer: nano_ref chunked prefill + recurrent decode vs official conv / step / gated norm
    blk = cfg.blocks[0]
    T = 40
    x = torch.randn(T, cfg.D)
    bs_p, bs_d = R.BlockState(cfg, "gdp"), R.BlockState(cfg, "gdp")
    y_prefill = model.gdp(blk, x[:T - 4], bs_p, R.NOREC, "B00", False)
    y_tail = torch.cat([model.gdp(blk, x[t:t + 1], bs_p, R.NOREC, "B00", False) for t in range(T - 4, T)])
    y_mine = torch.cat([y_prefill, y_tail])
    # official pieces, token by token for the recurrence
    pre = "layers.0.attention."
    H, dk, dv, n = cfg.g_heads, cfg.g_dk, cfg.g_dv, cfg.g_hh
    qkv = torch.cat([R.mm(x, store.mat(pre + f"{c}.weight")) for c in ("wq", "wk", "wv")], 1)
    cw = torch.cat([ck.get(pre + f"{c}_conv1d.weight").float() for c in "qkv"], 0)
    conv_a, fs = official_causal_conv1d_ref(qkv[:T - 4].t()[None], cw, return_final_states=True, activation="silu")
    conv_b = torch.stack([official_causal_conv1d_update_ref(qkv[t][None], fs, cw, activation="silu")[0] for t in range(T - 4, T)])
    conv = torch.cat([conv_a[0].t(), conv_b])
    q, k, v = conv.split([H * dk, H * n * dk, H * n * dv], 1)
    mixer = _Mixer()
    mixer.A_log, mixer.dt_bias, mixer.num_householder = ck.get(pre + "decay.A_log").float(), ck.get(pre + "decay.dt_bias").float(), n
    dec = R.mm(x, store.mat(pre + "w_decay.weight"))
    bet = R.mm(x, store.mat(pre + "w_beta.weight")).view(T, H, n)
    state = torch.zeros(1, H, dv, dk)
    outs = []
    for t in range(T):
        outs.append(official_step(mixer, state, q[t].view(1, H, dk), k[t].view(1, H, n, dk).transpose(1, 2),
                                  v[t].view(1, H, n, dv).transpose(1, 2), dec[t][None], bet[t].t()[None])[0])
    core = torch.stack(outs)
    gate = R.mm(x, store.mat(pre + "wo_gate.weight"))
    y = official_rmsnorm_gated(core.reshape(T, H * dv), gate, ck.get(pre + "o_norm.weight"), cfg.eps, torch.float32,
                               group_size=dv, norm_before_gate=False)
    y_off = R.mm(y, store.mat(pre + "wo.weight"))
    res["gdp_mixer_prefill36_plus_decode4_vs_official_rel"] = rel(y_mine, y_off)
    res["gdp_final_state_vs_official_rel"] = rel(bs_p.ssm, state[0])
    res["gdp_conv_state_vs_official_rel"] = rel(bs_p.conv, fs[0].t())
    bs_r = R.BlockState(cfg, "gdp")
    model.num.gdp_impl = "recurrent"
    y_rec = model.gdp(blk, x, bs_r, R.NOREC, "B00", False)
    model.num.gdp_impl = "auto"
    res["gdp_recurrent_whole_vs_official_rel"] = rel(y_rec, y_off)

    # 4. Router of block 3 (sublayers 5/6) on real-scale inputs vs official torch routing
    gw = store.mat("layers.5.gate.weight").float()
    xs = R.rmsnorm(torch.randn(T, cfg.D), store.vec("layers.5.shortcut_moe_pre_norm.weight"), cfg.eps)
    rec = R.Recorder()
    model.moe("layers.5.", xs, xs, rec, "B03")
    w_off, id_off = official_sigmoid_bias_routing(xs @ gw.t(), cfg.topk, router_biases=ck.get("layers.5.router_biases"),
                                                  routed_scale=cfg.routed_scale, bias_space="score")
    res["router_ids_equal"] = bool(torch.equal(rec.data["B03.router.topk_ids"], id_off))
    res["router_weights_max_abs"] = float((rec.data["B03.router.topk_weights"] - w_off).abs().max())

    # 5. MoE latent path vs an independent dense re-implementation with official pieces
    lat = xs @ store.mat("layers.5.routed_expert_down_proj.weight").float().t()
    acc = torch.zeros(T, cfg.latent)
    for t in range(T):
        for j in range(cfg.topk):
            e = int(id_off[t, j])
            w1 = official_dequantize_mxfp4_e8m0(ck.get(f"layers.5.experts.{e}.w1.weight"), ck.get(f"layers.5.experts.{e}.w1.weight_scale"), torch.float32)
            w2 = official_dequantize_mxfp4_e8m0(ck.get(f"layers.5.experts.{e}.w2.weight"), ck.get(f"layers.5.experts.{e}.w2.weight_scale"), torch.float32)
            acc[t] += w_off[t, j] * (official_clamped_relu2(lat[t] @ w1.t(), cfg.clamp) @ w2.t())
    res["moe_routed_latent_vs_official_rel"] = rel(rec.data["B03.moe.routed_latent"], acc)
    # official rounds the tanh clamp to the input dtype; with bf16 activations:
    hb = (lat[:4] @ official_dequantize_mxfp4_e8m0(ck.get("layers.5.experts.0.w1.weight"), ck.get("layers.5.experts.0.w1.weight_scale"), torch.float32).t())
    res["clamped_relu2_fp32_exact"] = bool(torch.equal(R.clamped_relu2(hb, cfg.clamp), official_clamped_relu2(hb, cfg.clamp)))
    res["clamped_relu2_bf16_rounding_rel"] = rel(official_clamped_relu2(hb.bfloat16(), cfg.clamp).float(), R.clamped_relu2(hb, cfg.clamp))

    # 6. Wide residual read and write with the real logits of block 0
    S = torch.randn(T, 3, cfg.D)
    u = torch.randn(T, cfg.D)
    b0 = "layers.0.attention_connection."
    mine_w = model.write(S, blk, "attention_connection", u)
    off_w = official_write(ck.get(b0 + "writer.write_logit"), ck.get(b0 + "writer.discount.retention_logit"), cfg.max_forget,
                           S.flatten(-2), u, 3).unflatten(-1, (3, -1))
    res["wide_write_rel"] = rel(mine_w, off_w)
    off_r = R.rmsnorm(official_read(ck.get(b0 + "reader.read_logit"), S.flatten(-2), 3), store.vec("layers.0.attention_norm.weight"), cfg.eps)
    res["wide_read_rel"] = rel(model.read(S, blk, "attention_connection.reader.read_logit", "attention_norm.weight"), off_r)

    # 7. Indexer scores (FP8 emulation on) vs official fp8_mqa_logits_torch fed the same fp8 tensors
    ab = cfg.blocks[3]
    xa = torch.randn(T, cfg.D)
    model.num.idx8 = True
    bs = R.BlockState(cfg, "attn")
    rec = R.Recorder()
    model.sparse_mqa("layers.5.", xa, bs, rec, "B03", kv8=False)
    qi, ki, wts = rec.data["B03.indexer.q"], rec.data["B03.indexer.k"], rec.data["B03.indexer.weights"]
    kscale = ki.abs().amax(-1)  # ki is already qdq'd: its fp8 codes times a pow2 scale
    ks = ((R._f32_bits(kscale / 448.0) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    qs_ = ((R._f32_bits(qi.abs().amax(-1) / 448.0) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    off_l = official_fp8_mqa_logits_torch((qi / qs_[..., None]).to(torch.float8_e4m3fn), ((ki / ks[:, None]).to(torch.float8_e4m3fn), ks),
                                          wts * qs_, torch.zeros(T, dtype=torch.int32), torch.arange(1, T + 1, dtype=torch.int32))
    # same formula with the q.k product kept in fp32 (the copied torch path rounds it to bf16)
    qf, kf = (qi / qs_[..., None]).to(torch.float8_e4m3fn).float(), (ki / ks[:, None]).to(torch.float8_e4m3fn).float()
    off_l32 = ((torch.einsum("mhd,nd->hmn", qf, kf) * ks).relu() * (wts * qs_).t()[:, :, None]).sum(0)
    sc = rec.data["B03.indexer.scores"]
    fin = torch.isfinite(off_l)
    res["indexer_scores_fp8_vs_official_rel"] = rel(sc[fin], off_l[fin])
    res["indexer_scores_fp8_vs_official_with_fp32_einsum_rel"] = rel(sc[fin], off_l32[fin])
    res["indexer_mask_equal"] = bool(torch.equal(fin, torch.isfinite(sc)))
    model.num.idx8 = False

    # 8. Sparse MQA: dense-mask prefill vs per-token gather, small top-k so selection matters
    model.num.topk_override = 8
    bs1, bs2 = R.BlockState(cfg, "attn"), R.BlockState(cfg, "attn")
    r1, r2 = R.Recorder(), R.Recorder()
    model.num.attn_impl = "dense"
    o1 = model.sparse_mqa("layers.5.", xa, bs1, r1, "B03", kv8=False)
    model.num.attn_impl = "gather"
    o2 = model.sparse_mqa("layers.5.", xa, bs2, r2, "B03", kv8=False)
    model.num.attn_impl, model.num.topk_override = "auto", None
    scs = r1.data["B03.indexer.scores"]
    srt = scs.sort(-1, descending=True).values
    res["mqa_topk8_rows_with_tie_at_boundary"] = int(((srt[:, 7] == srt[:, 8]) & torch.isfinite(srt[:, 8])).sum())
    res["mqa_topk8_rows_with_zero_scores"] = int((scs == 0).any(-1).sum())
    res["mqa_topk8_dense_vs_gather_rel"] = rel(o1, o2)
    res["mqa_topk8_selection_equal"] = bool(torch.equal(r1.data["B03.indexer.topk"], r2.data["B03.indexer.topk"]))

    # 9. MXFP8 activation emulation: a few hand-checked values
    v = torch.tensor([[1.0] * 31 + [448.0], [3.0] + [0.0] * 31, [449.0] + [0.0] * 31])
    res["act_mxfp8_examples"] = R.qdq_mxfp8_act(v)[:, [0, 31]].tolist()

    res["wall_s"] = round(time.time() - t0, 1)
    res["peak_rss_gb"] = round(R.rss_gb(), 2)
    print(json.dumps(res, indent=1))
    with open(os.path.join(args.out, "check_modules.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
