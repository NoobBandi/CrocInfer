# SPDX-License-Identifier: Apache-2.0
# FP8BlockExperts.forward and the indexer score loop are adapted from Hugging Face Transformers'
# modeling_qwen4_exp.py (Apache-2.0, Copyright 2026 The Qwen Team and The HuggingFace Inc. team);
# see NOTICE.
"""Numerical oracle for Qwen4-35B-A3B-FP8: runs the Hugging Face reference
(transformers.models.qwen4_exp) on the CPU in bf16 and dumps activations.

Format and tensor meanings: ref/oracle/README.md. Normally started through
ref/oracle/run.sh, which runs this inside the CPU reference image (ref/Dockerfile).

What is reference code and what is ours:
  * Every forward op is the unmodified HF module code, with two storage-only
    replacements: the routed experts keep their FP8 block weights and
    dequantize an expert right before it is used (same math as dequantizing
    at load time), and the PLE n-gram table stays FP8 on disk and only the
    gathered rows are dequantized. Both use dequant(w) = (w.float() * scale)
    .to(bf16) with the scale broadcast over 128x128 blocks (one global scale
    for the n-gram table).
  * Everything else here only observes (forward hooks and thin wrappers
    around module-level functions that pass arguments and results through).
  * The QSA indexer is observed by recomputing its score loop for the dumped
    query rows on the side (no cache writes) and asserting that the
    recomputed selection mask equals the reference mask.
"""

import argparse
import json
import math
import os
import re
import struct
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from torch import nn

PROMPTS = {
    "en": "Explain why the sky is blue in three sentences.",
    "zh": "請用三句話解釋為什麼天空是藍色的。",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively.",
}
CKPT_PREFIX = "model.language_model."
EOS_IDS = (248046, 248044)  # <|im_end|>, <|endoftext|> (generation_config.json)
BLOCK = 128  # FP8 weight block size (quantization_config.weight_block_size)

# One line per dumped tensor kind; written to <out>/index.json and mirrored in README.md.
TENSOR_DOCS = {
    "rope.cos": "[L,64] bf16 cos table used by attention for the current tokens (rotary dims only, already duplicated halves)",
    "rope.sin": "[L,64] bf16 sin table, same layout as rope.cos",
    "L00.layer_in": "[L,8192] bf16 HC stream entering layer 0 (= embedding repeated 4x). For layer i>0 the input is L{i-1}.layer_out",
    "layer_out": "[L,8192] bf16 HC stream leaving the layer",
    "ple.ngram_ids": "[L,16] i64 (layer 1 only) n-gram row ids into the concatenated table (heads 0-7 bigram, 8-15 trigram, offsets included)",
    "ple.embed": "[L,2048] bf16 (layer 1) gathered n-gram rows, dequantized, 16 heads x 128 concatenated",
    "ple.gated_value": "[L,8192] bf16 (layer 1) sigmoid(sqrt-signed gate) * value, per stream, before norm_conv",
    "ple.out": "[L,8192] bf16 (layer 1) PLE output; the layer adds it to the HC stream before attn_hc",
    "attn_hc.normed": "[L,8192] bf16 grouped RMSNorm (4 groups of 2048, weight 1+w) of the stream entering attn_hc",
    "attn_hc.mixed_input": "[L,2048] bf16 attn GatedResidual mixed input (input of the mixer)",
    "attn_hc.injection_weights": "[L,4] bf16 attn GatedResidual 2*sigmoid(inject/4)",
    "mixer_out": "[L,2048] bf16 output of the mixer (GDN out_proj or attention o_proj)",
    "gdn.qkv_proj": "[L,8192] bf16 (layer 0) in_proj_qkv output before the conv (channels: q 0-2047, k 2048-4095, v 4096-8191)",
    "gdn.conv_state_in": "[8192,4] bf16 (layer 0, decode only) conv state before the step (last 4 qkv_proj inputs, oldest first)",
    "gdn.conv_out": "[L,8192] bf16 (layer 0) silu(causal depthwise conv k=4) of qkv_proj; q/k/v are its column slices",
    "gdn.g": "[L,32] f32 (layer 0) log decay g = -exp(A_log) * softplus(a + dt_bias)",
    "gdn.beta": "[L,32] bf16 (layer 0) beta = sigmoid(b)",
    "gdn.state_in": "[32,128,128] f32 (layer 0, decode only) recurrent state before the step, [v_head, k_dim, v_dim]",
    "gdn.state": "[32,128,128] f32 (layer 0) recurrent state after the step (after the last token for prefill)",
    "gdn.core_out": "[L,32,128] bf16 (layer 0) delta-rule output before the gated norm",
    "gdn.z": "[L,32,128] bf16 (layer 0) in_proj_z output (gate of the gated norm)",
    "gdn.norm_out": "[L,4096] bf16 (all GDN layers) gated RMSNorm output = out_proj input",
    "indexer.q": "[L,4,128] bf16 (attention layers) indexer query after q_layernorm and RoPE (first 64 dims rotated)",
    "indexer.keys": "[T,128] bf16 (attention layers) raw (un-normed, un-roped) indexer keys of all T cached tokens",
    "indexer.n_blocks": "[L] i32 complete blocks of 4 visible to each query",
    "indexer.block_scores": "[L,max_blocks] f32 relu-sum block scores per query (NaN = no such block)",
    "indexer.selected": "[L,2051] i32 selected token ids per query in reference order (top-k blocks by score, then the tail), -1 padded",
    "attn.q_rope": "[16,L,256] bf16 (attention layers) query after q_norm and RoPE",
    "attn.k_rope": "[2,L,256] bf16 (attention layers) new keys after k_norm and RoPE",
    "attn.k_cache": "[2,T,256] bf16 (attention layers) full key cache after this step",
    "attn.v_cache": "[2,T,256] bf16 (attention layers) full value cache after this step",
    "attn.gated_out": "[L,4096] bf16 (attention layers) attention output * sigmoid(gate) = o_proj input",
    "mlp_hc.in": "[L,8192] bf16 HC stream after the attention injection (input of mlp_hc)",
    "mlp_hc.normed": "[L,8192] bf16 grouped RMSNorm of mlp_hc.in",
    "mlp_hc.mixed_input": "[L,2048] bf16 mlp GatedResidual mixed input (input of the MoE block)",
    "mlp_hc.injection_weights": "[L,4] bf16 mlp GatedResidual injection weights",
    "router.logits": "[L,256] bf16 router logits",
    "router.topk_ids": "[L,8] i64 top-8 expert ids, in descending probability order",
    "router.topk_weights": "[L,8] bf16 renormalized top-8 weights (softmax and renorm in f32, then cast)",
    "moe.shared_out": "[L,2048] bf16 shared expert output before its sigmoid gate",
    "moe.shared_gate_logit": "[L,1] bf16 shared_expert_gate logit",
    "moe.routed_out": "[L,2048] bf16 weighted sum of the 8 routed experts (bf16 index_add in ascending expert id order)",
    "moe.out": "[L,2048] bf16 MoE block output = routed + sigmoid(gate) * shared",
    "final.hidden": "[L,2048] bf16 output of the final hyper_connection_mixer (lm_head input)",
    "logits": "[248320] f32 holding the bf16 logits of the reference lm_head (last position of the step)",
    "logits_f32": "[248320] f32 logits recomputed as final.hidden.float() @ lm_head.float().T (no bf16 rounding)",
    "top20_ids": "[20] i64 top-20 ids of `logits` (ties: lower id first)",
    "top20_logits": "[20] f32 matching values of `logits`",
}


# --------------------------------------------------------------------------------------------
# safetensors helpers


def read_st_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    hdr.pop("__metadata__", None)
    return hdr


class Checkpoint:
    def __init__(self, model_dir):
        from safetensors import safe_open

        self.dir = model_dir
        self.weight_map = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self._handles = {}
        self._safe_open = safe_open

    def handle(self, name):
        fname = self.weight_map[name]
        if fname not in self._handles:
            self._handles[fname] = self._safe_open(os.path.join(self.dir, fname), framework="pt")
        return self._handles[fname]

    def get(self, name):
        return self.handle(name).get_tensor(name)

    def get_rows(self, name, start, stop):
        return self.handle(name).get_slice(name)[start:stop]


def dequant_block_fp8(w, scale_inv):
    """Block FP8 -> bf16: w.float() * scale_inv broadcast over 128x128 blocks, then cast."""
    rows, cols = w.shape
    if rows % BLOCK == 0 and cols % BLOCK == 0:
        # Same elementwise products as the general path below, without materializing the scale map.
        s = scale_inv.float()[:, None, :, None]
        return (w.float().view(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK) * s).view(rows, cols).to(torch.bfloat16)
    s = scale_inv.float().repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:rows, :cols]
    return (w.float() * s).to(torch.bfloat16)


# --------------------------------------------------------------------------------------------
# Storage replacements (math identical to the reference modules they replace)


class FP8BlockExperts(nn.Module):
    """Stand-in for Qwen4ExpTextExperts that keeps the checkpoint's FP8 block weights.

    forward() is the reference eager loop verbatim; only the weight access is
    replaced by an on-the-fly dequantization of the expert being used. The
    reference fused layout is gate_up_proj[e] = cat(gate_proj, up_proj) along
    the output dim, and .chunk(2) splits it back into gate, up.
    """

    def __init__(self, num_experts, act_fn, fp8_weights):
        super().__init__()
        self.num_experts = num_experts
        self.act_fn = act_fn
        self.w = fp8_weights  # list over experts of dict(gate=(w, s), up=(w, s), down=(w, s))

    def gate_up_proj_of(self, e):
        g = dequant_block_fp8(*self.w[e]["gate"])
        u = dequant_block_fp8(*self.w[e]["up"])
        return torch.cat([g, u], dim=0)

    def down_proj_of(self, e):
        return dequant_block_fp8(*self.w[e]["down"])

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            e = int(expert_idx)
            gate, up = nn.functional.linear(current_state, self.gate_up_proj_of(e)).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = nn.functional.linear(current_hidden_states, self.down_proj_of(e))
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


class FP8RowGatherEmbedding(nn.Module):
    """Stand-in for the PLE n-gram nn.Embedding: rows stay FP8 in the checkpoint shards.

    The checkpoint splits the table along dim 0 into `num_shards` equal shards
    (ngram_embedding.shard_{i}.weight); one BF16 global scale covers all of it.
    Gathered rows are dequantized as (row.float() * scale.float()).to(bf16).
    """

    def __init__(self, ckpt, prefix, num_shards, rows_per_shard, dim, scale):
        super().__init__()
        self.ckpt = ckpt
        self.prefix = prefix
        self.num_shards = num_shards
        self.rows_per_shard = rows_per_shard
        self.dim = dim
        self.scale = scale
        # The reference forward reads `.weight.device`; a 0-element tensor is enough.
        self.register_buffer("weight", torch.empty(0, dtype=torch.float8_e4m3fn), persistent=False)

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        total = self.num_shards * self.rows_per_shard
        rows = []
        for i in flat:
            if not 0 <= i < total:
                raise IndexError(f"n-gram id {i} outside table of {total} rows")
            s, r = divmod(i, self.rows_per_shard)
            rows.append(self.ckpt.get_rows(f"{self.prefix}.shard_{s}.weight", r, r + 1))
        fp8 = torch.cat(rows, dim=0)
        out = (fp8.float() * self.scale.float()).to(torch.bfloat16)
        return out.reshape(*ids.shape, self.dim)


# --------------------------------------------------------------------------------------------
# Model construction and loading


def build_model(model_dir, attn_impl):
    import transformers.models.qwen4_exp.modeling_qwen4_exp as M
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    tc = dict(json.load(open(os.path.join(model_dir, "config.json")))["text_config"])
    tc.pop("model_type")  # checkpoint says qwen4_moe_text; the HF port calls it qwen4_exp_text
    config = Qwen4ExpTextConfig(**tc)
    config._attn_implementation = attn_impl
    config._experts_implementation = "eager"
    with torch.device("meta"):
        model = M.Qwen4ExpForCausalLM(config)
    model.eval()
    return M, config, model


def ckpt_name(param_name):
    if param_name.startswith("model."):
        return CKPT_PREFIX + param_name[len("model.") :]
    return param_name


def set_param(module_root, name, tensor):
    *path, leaf = name.split(".")
    mod = module_root
    for p in path:
        mod = getattr(mod, p)
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    else:
        mod._buffers[leaf] = tensor


def load_weights(M, config, model, ckpt, log):
    t0 = time.time()
    hdr_shapes = {}
    for fname in sorted(set(ckpt.weight_map.values())):
        for k, v in read_st_header(os.path.join(ckpt.dir, fname)).items():
            hdr_shapes[k] = v

    # 1. Routed experts -> FP8BlockExperts
    for i, layer in enumerate(model.model.layers):
        moe = layer.mlp
        weights = []
        for e in range(config.num_experts):
            d = {}
            for proj in ("gate", "up", "down"):
                base = f"{CKPT_PREFIX}layers.{i}.mlp.experts.{e}.{proj}_proj"
                w = ckpt.get(base + ".weight")
                s = ckpt.get(base + ".weight_scale_inv")
                assert w.dtype == torch.float8_e4m3fn and s.dtype == torch.float32, (base, w.dtype, s.dtype)
                assert tuple(s.shape) == (math.ceil(w.shape[0] / BLOCK), math.ceil(w.shape[1] / BLOCK)), base
                d[proj] = (w, s)
            weights.append(d)
        moe.experts = FP8BlockExperts(config.num_experts, moe.experts.act_fn, weights)
        if i % 10 == 9:
            log(f"  experts of layers 0-{i} loaded ({time.time() - t0:.0f} s)")

    # 2. PLE n-gram tables -> FP8RowGatherEmbedding (rows read on demand)
    for i, layer in enumerate(model.model.layers):
        if layer.ple is None:
            continue
        ng = layer.ple.ple_embedding
        prefix = f"{CKPT_PREFIX}layers.{i}.ple.ple_embedding.ngram_embedding"
        shards = sorted(
            (int(m.group(1)), hdr_shapes[k])
            for k in hdr_shapes
            if (m := re.fullmatch(re.escape(prefix) + r"\.shard_(\d+)\.weight", k))
        )
        assert [s for s, _ in shards] == list(range(len(shards))), "missing n-gram shards"
        rows = {tuple(h["shape"]) for _, h in shards}
        assert len(rows) == 1, f"unequal n-gram shards: {rows}"
        (rows_per_shard, dim), = rows
        assert {h["dtype"] for _, h in shards} == {"F8_E4M3"}
        total = rows_per_shard * len(shards)
        expected_rows, expected_dim = ng.ngram_embedding.weight.shape
        assert (total, dim) == (expected_rows, expected_dim), ((total, dim), (expected_rows, expected_dim))
        scale = ckpt.get(prefix + ".weight_scale")
        ng.ngram_embedding = FP8RowGatherEmbedding(ckpt, prefix, len(shards), rows_per_shard, dim, scale)
        # Buffers: computed by the reference __init__ code; check against the checkpoint copies.
        for buf, ref in (
            ("layer_multipliers", M._build_layer_multipliers(ng.unigram_vocab_size, ng.ngram_size, ng.ple_layer_index, ng.seed)),
            ("ngram_heads_vocab_sizes", torch.tensor(ng.head_vocab_sizes, dtype=torch.long)),
            ("ngram_heads_offsets", torch.tensor(ng.head_offsets, dtype=torch.long)),
        ):
            stored = ckpt.get(f"{CKPT_PREFIX}layers.{i}.ple.ple_embedding.{buf}")
            assert torch.equal(stored, ref), f"PLE buffer {buf} differs from the checkpoint: {stored} vs {ref}"
            ng._buffers[buf] = ref
        log(f"  PLE layer {i}: {len(shards)} FP8 shards x {rows_per_shard} rows x {dim}, scale {scale.item()}")

    # 3. Rotary buffers (non-persistent, recomputed with the reference function)
    inv_freq, scaling = model.model.rotary_emb.compute_default_rope_parameters(config)
    assert scaling == 1.0
    model.model.rotary_emb.inv_freq = inv_freq
    model.model.rotary_emb.original_inv_freq = inv_freq.clone()
    model.model.rotary_emb.attention_scaling = scaling

    # 4. Everything else: BF16 straight from the checkpoint
    n = 0
    for name, p in list(model.named_parameters()):
        if not p.is_meta:
            continue
        cname = ckpt_name(name)
        t = ckpt.get(cname)
        assert t.dtype == torch.bfloat16, (cname, t.dtype)
        assert tuple(t.shape) == tuple(p.shape), (cname, t.shape, p.shape)
        set_param(model, name, t)
        n += 1
    left = [k for k, v in list(model.named_parameters()) + list(model.named_buffers()) if v.is_meta]
    assert not left, f"tensors still on meta: {left}"
    log(f"  {n} BF16 tensors loaded; total load {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------------------------
# Recording


class Recorder:
    def __init__(self):
        self.active = False
        self.layer = -1
        self.seq_len = 0
        self.sel = None  # LongTensor of local positions to keep, or None for all
        self.data = {}

    def begin(self, seq_len, sel, active):
        self.active, self.seq_len, self.sel, self.layer = active, seq_len, sel, -1
        self.data = {}

    def put(self, name, t, seq_dim=None):
        """Store t (batch dim already removed). seq_dim: axis that holds the current tokens."""
        if not self.active:
            return
        t = t.detach()
        if seq_dim is not None:
            assert t.shape[seq_dim] == self.seq_len, (name, tuple(t.shape), self.seq_len)
            if self.sel is not None:
                t = t.index_select(seq_dim, self.sel)
        assert name not in self.data, f"recorded twice: {name}"
        self.data[name] = t.clone()

    def lname(self, short):
        return f"L{self.layer:02d}.{short}"


R = Recorder()
ORIG = {}  # unwrapped module-level reference functions, filled by install_hooks


def first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def hc_hook(prefix):
    # Forward hooks must return None (a returned value replaces the module output).
    def hook(mod, args, out):
        R.put(prefix + "mixed_input", out[0][0], 0)
        R.put(prefix + "injection_weights", out[2][0], 0)

    return hook


def router_hook(tag):
    def hook(mod, args, out):
        logits, weights, ids = out
        R.put(tag + "router.logits", logits, 0)
        R.put(tag + "router.topk_weights", weights, 0)
        R.put(tag + "router.topk_ids", ids, 0)

    return hook


def install_hooks(M, model, config):
    layers = model.model.layers
    layer_types = config.layer_types

    def on_rope(mod, args, out):
        cos, sin = out
        R.put("rope.cos", cos[0, -R.seq_len :], 0)
        R.put("rope.sin", sin[0, -R.seq_len :], 0)

    model.model.rotary_emb.register_forward_hook(on_rope)

    for i, layer in enumerate(layers):
        tag = f"L{i:02d}."

        def pre_layer(mod, args, kwargs, i=i, tag=tag):
            R.layer = i
            if i == 0:
                R.put(tag + "layer_in", args[0][0], 0)

        def post_layer(mod, args, kwargs, out, i=i, tag=tag):
            R.put(tag + "layer_out", out[0], 0)
            if i > 0 and R.active:
                # The input of layer i is the output of layer i-1 (not stored twice).
                assert torch.equal(args[0][0].index_select(0, R.sel) if R.sel is not None else args[0][0],
                                   R.data[f"L{i - 1:02d}.layer_out"]), f"layer {i} input != layer {i - 1} output"
            if layer_types[i] == "indexed_attention" and R.active:
                cache = kwargs["past_key_values"].layers[i]
                R.put(tag + "attn.k_cache", cache.keys[0])
                R.put(tag + "attn.v_cache", cache.values[0])

        layer.register_forward_pre_hook(pre_layer, with_kwargs=True)
        layer.register_forward_hook(post_layer, with_kwargs=True)

        layer.attn_hyper_connection.hc_norm.register_forward_hook(
            lambda m, a, o, tag=tag: R.put(tag + "attn_hc.normed", o[0], 0))
        layer.attn_hyper_connection.register_forward_hook(hc_hook(tag + "attn_hc."))
        layer.mlp_hyper_connection.register_forward_pre_hook(
            lambda m, a, tag=tag: R.put(tag + "mlp_hc.in", a[0][0], 0))
        layer.mlp_hyper_connection.hc_norm.register_forward_hook(
            lambda m, a, o, tag=tag: R.put(tag + "mlp_hc.normed", o[0], 0))
        layer.mlp_hyper_connection.register_forward_hook(hc_hook(tag + "mlp_hc."))

        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        mixer.register_forward_hook(lambda m, a, o, tag=tag: R.put(tag + "mixer_out", first(o)[0], 0))

        moe = layer.mlp
        moe.gate.register_forward_hook(router_hook(tag))
        moe.shared_expert.register_forward_hook(lambda m, a, o, tag=tag: R.put(tag + "moe.shared_out", o, 0))
        moe.shared_expert_gate.register_forward_hook(
            lambda m, a, o, tag=tag: R.put(tag + "moe.shared_gate_logit", o, 0))
        moe.experts.register_forward_hook(lambda m, a, o, tag=tag: R.put(tag + "moe.routed_out", o, 0))
        moe.register_forward_hook(lambda m, a, o, tag=tag: R.put(tag + "moe.out", o[0], 0))

        if layer.layer_type == "linear_attention":
            gdn = layer.linear_attn

            def on_norm(m, a, o, i=i, tag=tag):
                L = R.seq_len
                R.put(tag + "gdn.norm_out", o.reshape(L, -1), 0)
                if i == 0:
                    R.put(tag + "gdn.core_out", a[0].reshape(L, -1, a[0].shape[-1]), 0)
                    R.put(tag + "gdn.z", a[1].reshape(L, -1, a[1].shape[-1]), 0)

            gdn.norm.register_forward_hook(on_norm)
            if i == 0:
                gdn.in_proj_qkv.register_forward_hook(lambda m, a, o, tag=tag: R.put(tag + "gdn.qkv_proj", o[0], 0))
        else:
            attn = layer.self_attn
            attn.o_proj.register_forward_pre_hook(lambda m, a, tag=tag: R.put(tag + "attn.gated_out", a[0][0], 0))
            install_indexer_probe(M, attn.indexer, tag)

        if layer.ple is not None:
            ple = layer.ple
            ple.register_forward_hook(lambda m, a, o, tag=tag: R.put(tag + "ple.out", o[0], 0))
            ple.ple_embedding.register_forward_hook(lambda m, a, o, tag=tag: R.put(tag + "ple.embed", o[0], 0))
            ple.ple_embedding.ngram_embedding.register_forward_pre_hook(
                lambda m, a, tag=tag: R.put(tag + "ple.ngram_ids", a[0][0], 0))
            ple.norm_conv.register_forward_pre_hook(lambda m, a, tag=tag: R.put(tag + "ple.gated_value", a[0][0], 0))

    model.model.hyper_connection_mixer.register_forward_hook(lambda m, a, o: R.put("final.hidden", o[0], 0))

    # Module-level functions used inside GDN and attention: wrap to observe layer 0 GDN internals
    # and the post-RoPE attention q/k. Arguments and results pass through untouched.
    orig_fn, orig_upd = M.causal_conv1d_fn, M.causal_conv1d_update
    orig_chunk, orig_rec = M.torch_chunk_gated_delta_rule, M.torch_recurrent_gated_delta_rule
    orig_rope = M.apply_rotary_pos_emb
    ORIG["apply_rotary_pos_emb"] = orig_rope

    def conv_fn(hidden_states, weight, bias=None, activation=None, **kw):
        out = orig_fn(hidden_states, weight, bias, activation, **kw)
        if R.layer == 0:
            R.put("L00.gdn.conv_out", out[0, :, -R.seq_len :].transpose(0, 1), 0)
        return out

    def conv_upd(hidden_states, conv_state, weight, bias=None, activation=None):
        if R.layer == 0:
            R.put("L00.gdn.conv_state_in", conv_state[0])
        out = orig_upd(hidden_states, conv_state, weight, bias, activation)
        if R.layer == 0:
            R.put("L00.gdn.conv_out", out[0].transpose(0, 1), 0)
        return out

    def wrap_rule(orig):
        def rule(query, key, value, g, beta, *args, initial_state=None, **kw):
            if R.layer == 0:
                R.put("L00.gdn.g", g[0], 0)
                R.put("L00.gdn.beta", beta[0], 0)
                if initial_state is not None:
                    R.put("L00.gdn.state_in", initial_state[0])
            out, state = orig(query, key, value, g, beta, *args, initial_state=initial_state, **kw)
            if R.layer == 0:
                R.put("L00.gdn.state", state[0])
            return out, state

        return rule

    def rope(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        out = orig_rope(q, k, cos, sin, unsqueeze_dim)
        if k is not None and unsqueeze_dim == 1:  # main attention: q,k are [B, H, L, D]
            R.put(R.lname("attn.q_rope"), out[0][0], 1)
            R.put(R.lname("attn.k_rope"), out[1][0], 1)
        return out

    M.causal_conv1d_fn, M.causal_conv1d_update = conv_fn, conv_upd
    M.torch_chunk_gated_delta_rule = wrap_rule(orig_chunk)
    M.torch_recurrent_gated_delta_rule = wrap_rule(orig_rec)
    M.apply_rotary_pos_emb = rope


def install_indexer_probe(M, indexer, tag):
    """Records the indexer's q, keys, block scores and selection for the dumped query rows.

    The reference forward runs unchanged. Afterwards the score loop is
    recomputed here (copied from Qwen4ExpTextQSAIndexer.forward) on the same
    inputs, without touching the cache, and the resulting selection mask is
    asserted equal to the reference mask for every recorded row.
    """
    orig_forward = indexer.forward

    def forward(hidden_states, position_embeddings, attention_mask, past_key_values):
        mask = orig_forward(hidden_states, position_embeddings, attention_mask, past_key_values)
        if not R.active:
            return mask
        self = indexer
        batch_size, seq_length, _ = hidden_states.shape
        assert batch_size == 1
        hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
        full_cos, full_sin = position_embeddings
        current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]
        qk = self.index_qk_proj(hidden_states)
        q, _ = torch.split(qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1)
        q = self.q_layernorm(q.reshape(*hidden_shape))
        q = ORIG["apply_rotary_pos_emb"](q, cos=current_cos, sin=current_sin, unsqueeze_dim=2)
        raw_keys = past_key_values.layers[self.layer_idx].indexer_keys
        visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0

        rows = R.sel.tolist() if R.sel is not None else list(range(seq_length))
        kv_length = attention_mask.shape[-1]
        width = self.token_budget + self.compress_ratio - 1
        n_blocks = np.zeros(len(rows), dtype=np.int32)
        selected = np.full((len(rows), width), -1, dtype=np.int32)
        scores_rows = []
        for r, query_idx in enumerate(rows):
            local = torch.nonzero(visible[0, 0, query_idx], as_tuple=False).flatten()
            nb = local.shape[-1] // self.compress_ratio
            n_blocks[r] = nb
            if nb > 0:
                bti = local[: nb * self.compress_ratio].view(nb, self.compress_ratio)
                kg = raw_keys[0].index_select(0, bti.flatten()).view(*bti.shape, self.index_head_dim)
                pooled = self.k_layernorm(kg.float().mean(dim=1).to(raw_keys.dtype))
                starts = bti[:, 0]
                bks = ORIG["apply_rotary_pos_emb"](
                    pooled.unsqueeze(1), cos=full_cos[0].index_select(0, starts), sin=full_sin[0].index_select(0, starts)
                ).squeeze(1)
                sc = torch.matmul(q[0, query_idx].float(), bks.float().transpose(-1, -2)).transpose(-1, -2)
                sc = torch.relu(sc).sum(dim=-1) / math.sqrt(self.index_head_dim)
                top = sc.topk(min(self.block_topk, nb), dim=0).indices
                toks = bti.index_select(0, top).flatten()
                scores_rows.append(sc.numpy())
            else:
                toks = torch.tensor([], dtype=torch.long)
                scores_rows.append(np.zeros(0, dtype=np.float32))
            toks = torch.cat([toks, local[nb * self.compress_ratio :]]).to(torch.int32)
            selected[r, : toks.numel()] = toks.numpy()
            want = torch.zeros(kv_length, dtype=torch.bool)
            want[toks.long()] = True
            assert torch.equal(want, mask[0, 0, query_idx]), f"{tag} indexer probe disagrees with the reference"
        maxb = max(1, int(n_blocks.max()))
        scores = np.full((len(rows), maxb), np.nan, dtype=np.float32)
        for r, s in enumerate(scores_rows):
            scores[r, : len(s)] = s

        R.put(tag + "indexer.q", q[0], 0)
        R.put(tag + "indexer.keys", raw_keys[0])
        R.data[tag + "indexer.n_blocks"] = torch.from_numpy(n_blocks)
        R.data[tag + "indexer.block_scores"] = torch.from_numpy(scores)
        R.data[tag + "indexer.selected"] = torch.from_numpy(selected)
        return mask

    indexer.forward = forward


# --------------------------------------------------------------------------------------------
# Writing


def to_numpy(t):
    """Returns (array, dtype_tag). bf16 is stored as its raw uint16 bit pattern."""
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().view(np.uint16), "bf16"
    if t.dtype == torch.float32:
        return t.numpy(), "f32"
    if t.dtype in (torch.int64, torch.int32):
        return t.numpy(), {torch.int64: "i64", torch.int32: "i32"}[t.dtype]
    raise TypeError(f"unexpected dtype {t.dtype}")


def write_tensors(step_dir, rel_dir, data):
    os.makedirs(step_dir, exist_ok=True)
    entries = {}
    for name in sorted(data):
        arr, tag = to_numpy(data[name])
        fname = name + ".npy"
        np.save(os.path.join(step_dir, fname), arr)
        entries[name] = {"file": f"{rel_dir}/{fname}", "dtype": tag, "shape": list(arr.shape)}
    return entries


def topk_ties_low_id(logits_f32, k):
    """Top-k by value, ties broken by lower token id (stable sort on -value)."""
    order = np.argsort(-logits_f32, kind="stable")[:k]
    return order.astype(np.int64), logits_f32[order]


# --------------------------------------------------------------------------------------------
# Config facts


def config_facts(model_dir):
    weight_map = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    hdr = {}
    for fname in sorted(set(weight_map.values())):
        hdr.update(read_st_header(os.path.join(model_dir, fname)))

    def collapse(name):
        name = re.sub(r"\.experts\.\d+\.", ".experts.{0..255}.", name)
        return re.sub(r"\.shard_\d+\.", ".shard_{0..127}.", name)

    groups = defaultdict(lambda: {"count": 0})
    for k, v in hdr.items():
        if k.startswith("model.visual."):
            g = groups["model.visual.* (vision tower, not used by the text engine)"]
            g["count"] += 1
            continue
        m = re.match(re.escape(CKPT_PREFIX) + r"layers\.(\d+)\.", k)
        if m and int(m.group(1)) not in (0, 1, 3):
            continue
        g = groups[collapse(k)]
        shape, dtype = v["shape"], v["dtype"]
        if g["count"]:
            assert g["dtype"] == dtype and g["shape"] == shape, (k, g, v)
        g.update(dtype=dtype, shape=shape)
        g["count"] += 1
    tensors = {}
    for k in sorted(groups):
        g = groups[k]
        e = {"dtype": g.get("dtype"), "shape": g.get("shape")}
        if g["count"] > 1:
            e["count"] = g["count"]
        if g.get("dtype") == "F8_E4M3":
            e["format"] = "fp8 e4m3fn"
        tensors[k] = e

    by_dtype = defaultdict(int)
    for k, v in hdr.items():
        by_dtype[v["dtype"]] += 1
    qc = cfg["quantization_config"]
    fp8_modules = sorted({collapse(re.sub(r"\.weight$", "", k)) for k, v in hdr.items()
                          if v["dtype"] == "F8_E4M3" and not k.startswith("model.visual.")})
    return {
        "source": "safetensors headers + config.json of the checkpoint",
        "layers_listed": "layer 0 (GDN), layer 1 (GDN + PLE), layer 3 (full attention + QSA indexer), all non-layer tensors",
        "dequant": {
            "routed experts": "W_bf16 = (W_fp8.float() * weight_scale_inv[r // 128, c // 128]).to(bf16); scale_inv is f32 [ceil(rows/128), ceil(cols/128)]",
            "ple n-gram table": "row_bf16 = (row_fp8.float() * weight_scale.float()).to(bf16); weight_scale is one bf16 value; table split into 128 equal row shards",
            "everything else": "stored BF16, used as is",
        },
        "fp8_tensors": fp8_modules,
        "tensor_count_by_dtype": dict(by_dtype),
        "quantization_config": {k: v for k, v in qc.items() if k not in ("modules_to_not_convert", "modules_to_convert")},
        "modules_to_not_convert_count": len(qc.get("modules_to_not_convert", [])),
        "modules_to_convert": qc.get("modules_to_convert"),
        "tensors": tensors,
    }


def ple_constants(model):
    out = {}
    for i, layer in enumerate(model.model.layers):
        if layer.ple is None:
            continue
        ng = layer.ple.ple_embedding
        out[f"layer{i}"] = {
            "ple_layer_index": ng.ple_layer_index,
            "layer_multipliers": ng.layer_multipliers.tolist(),
            "head_vocab_sizes": ng.head_vocab_sizes,
            "head_offsets": ng.head_offsets,
            "total_vocab_size": ng.total_vocab_size,
            "padded_rows": ng.ngram_embedding.num_shards * ng.ngram_embedding.rows_per_shard,
            "eos_token_id": ng.eos_token_id,
            "ngram_size": ng.ngram_size,
            "heads_per_ngram": ng.heads_per_ngram,
            "head_dim": ng.ngram_embedding.dim,
            "scale": float(ng.ngram_embedding.scale.float().item()),
            "conv_kernel": layer.ple.conv1d.kernel_size[0],
            "conv_dilation": layer.ple.conv1d.dilation[0],
        }
    return out


# --------------------------------------------------------------------------------------------
# Main loop


def run_prompt(model, tok, enc_cls, name, text, args, lm_head_f32, log):
    from transformers.cache_utils import DynamicCache

    messages = [{"role": "user", "content": text}]
    tmpl = dict(add_generation_prompt=True, enable_thinking=False)
    rendered = tok.apply_chat_template(messages, tokenize=False, **tmpl)
    ids = tok.apply_chat_template(messages, tokenize=True, return_dict=True, **tmpl)["input_ids"]
    ids = list(ids[0]) if isinstance(ids[0], list) else list(ids)
    segments = enc_cls(tok).encode(messages, **tmpl)
    seg_out, seg_ids = [], []
    for s in segments:
        sid = tok.tokenize_segment(s.text, allow_special=s.allow_special) if s.text else []
        seg_out.append({"text": s.text, "allow_special": s.allow_special, "tag": s.tag, "ids": sid})
        seg_ids += sid
    assert seg_ids == ids, "segment tokenization disagrees with apply_chat_template"
    assert "".join(s.text for s in segments) == rendered

    L = len(ids)
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    dump_steps = sorted(set(args.dump_steps))
    log(f"[{name}] {L} prompt tokens")

    cache = DynamicCache(config=model.config)
    gen, trace_ids, trace_vals, steps_meta, timings = [], [], [], {}, {}

    def forward(token_ids, start, step_name, active):
        n = len(token_ids)
        sel = None
        if n > args.max_full_prefill:
            keep = [0] + list(range(n - 8, n))
            sel = torch.tensor(keep, dtype=torch.long)
        R.begin(n, sel, active)
        t = time.time()
        with torch.no_grad():
            out = model(
                input_ids=torch.tensor([token_ids], dtype=torch.long),
                position_ids=torch.arange(start, start + n, dtype=torch.long)[None],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        timings[step_name] = round(time.time() - t, 3)
        logits = out.logits[0, -1]
        assert logits.dtype == torch.bfloat16
        lf = logits.float().numpy()
        top_ids, top_vals = topk_ties_low_id(lf, 20)
        nxt = int(top_ids[0])
        assert lf[nxt] == lf.max()
        trace_ids.append(top_ids)
        trace_vals.append(top_vals)
        if active:
            data = dict(R.data)
            hid = data["final.hidden"][-1]
            data["logits"] = logits.float()
            data["logits_f32"] = (hid.float()[None] @ lm_head_f32.T)[0]
            data["top20_ids"] = torch.from_numpy(top_ids)
            data["top20_logits"] = torch.from_numpy(top_vals.astype(np.float32))
            positions = list(range(start, start + n)) if sel is None else [start + p for p in sel.tolist()]
            steps_meta[step_name] = {
                "input_ids": [int(x) for x in token_ids] if sel is None else [int(token_ids[p]) for p in sel.tolist()],
                "positions": positions,
                "num_tokens_in_forward": n,
                "kv_len_after": start + n,
                "next_token": nxt,
                "tensors": write_tensors(os.path.join(out_dir, step_name), step_name, data),
            }
        R.active = False
        return nxt

    gen.append(forward(ids, 0, "prefill", True))
    log(f"[{name}] prefill {timings['prefill']} s, first token {gen[0]} {tok.decode([gen[0]])!r}")
    for s in range(1, args.gen):
        step = f"decode{s}"
        gen.append(forward([gen[-1]], L + s - 1, step, s in dump_steps))
        if s % 16 == 0:
            log(f"[{name}] step {s}: {tok.decode(gen)!r}")

    first_eos = next((i for i, t in enumerate(gen) if t in EOS_IDS), None)
    np.save(os.path.join(out_dir, "input_ids.npy"), np.array(ids, dtype=np.int32))
    np.save(os.path.join(out_dir, "generated_ids.npy"), np.array(gen, dtype=np.int32))
    np.save(os.path.join(out_dir, "greedy_top20_ids.npy"), np.stack(trace_ids).astype(np.int64))
    np.save(os.path.join(out_dir, "greedy_top20_logits.npy"), np.stack(trace_vals).astype(np.float32))
    with open(os.path.join(out_dir, "prompt.txt"), "w") as fh:
        fh.write(rendered)
    margins = np.stack(trace_vals)[:, 0] - np.stack(trace_vals)[:, 1]
    text_all = tok.decode(gen)
    text_eos = tok.decode(gen[:first_eos]) if first_eos is not None else text_all
    with open(os.path.join(out_dir, "generated.txt"), "w") as fh:
        fh.write(text_all)
    manifest = {
        "prompt_name": name,
        "user_text": text,
        "chat_template": {"messages": messages, **tmpl, "note": "Qwen4Tokenizer.apply_chat_template (trust_remote_code); thinking off = system 'Reasoning effort is set to off.' + '<think></think>' prefill"},
        "rendered_prompt": rendered,
        "segments": seg_out,
        "input_ids": ids,
        "num_prompt_tokens": L,
        "generated_ids": gen,
        "generated_text": text_all,
        "generated_text_until_eos": text_eos,
        "first_eos_index": first_eos,
        "greedy": {
            "rule": "gen[0] = argmax(prefill logits); decode step s (1-based) feeds gen[s-1] at position L+s-1 and yields gen[s]; argmax over the bf16 logits, ties -> lowest id; EOS does not stop decoding",
            "top20_ids_file": "greedy_top20_ids.npy",
            "top20_logits_file": "greedy_top20_logits.npy",
            "min_top1_top2_margin": float(margins.min()),
            "steps_with_margin_below_0.125": [int(i) for i in np.nonzero(margins < 0.125)[0]],
        },
        "steps": steps_meta,
        "timings_s": timings,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    log(f"[{name}] done: {text_eos!r}")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--out", default="/dumps")
    ap.add_argument("--prompts", default="en,zh,code")
    ap.add_argument("--gen", type=int, default=128, help="tokens to generate (greedy)")
    ap.add_argument("--dump-steps", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 64])
    ap.add_argument("--max-full-prefill", type=int, default=128,
                    help="prefill tensors keep all positions up to this length, else position 0 + last 8")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--facts-only", action="store_true")
    args = ap.parse_args()

    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    facts = config_facts(args.model)
    with open(os.path.join(args.out, "config_facts.json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    log("config_facts.json written")
    if args.facts_only:
        return

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    enc_cls = sys.modules[type(tok).__module__].Qwen4ChatEncoder

    M, config, model = build_model(args.model, args.attn)
    for fn in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"):
        assert getattr(M, fn).__module__ == M.__name__, f"{fn} is not the torch reference implementation"
    ckpt = Checkpoint(args.model)
    log("loading weights")
    load_weights(M, config, model, ckpt, log)
    install_hooks(M, model, config)
    lm_head_f32 = model.lm_head.weight.float()

    facts["ple_constants"] = ple_constants(model)
    facts["rope"] = {
        "rotary_dim": int(config.head_dim * config.rope_parameters["partial_rotary_factor"]),
        "theta": config.rope_parameters["rope_theta"],
        "mrope_section": config.rope_parameters["mrope_section"],
        "inv_freq_f32": model.model.rotary_emb.inv_freq.tolist(),
    }
    with open(os.path.join(args.out, "config_facts.json"), "w") as fh:
        json.dump(facts, fh, indent=1)

    run_info = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "attn_implementation": args.attn,
        "experts_implementation": "eager (FP8 block weights dequantized per use)",
        "dtype": "bfloat16",
    }
    summary = {}
    for name in args.prompts.split(","):
        man = run_prompt(model, tok, enc_cls, name, PROMPTS[name], args, lm_head_f32, log)
        summary[name] = {"num_prompt_tokens": man["num_prompt_tokens"], "first_eos_index": man["first_eos_index"],
                         "generated_text_until_eos": man["generated_text_until_eos"], "timings_s": man["timings_s"]}
    run_info["wall_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out, "index.json"), "w") as fh:
        json.dump({"run_info": run_info, "prompts": summary, "tensor_docs": TENSOR_DOCS}, fh, ensure_ascii=False, indent=1)
    log("all done")


if __name__ == "__main__":
    main()
