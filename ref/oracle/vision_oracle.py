# SPDX-License-Identifier: Apache-2.0
"""Numerical oracle for the Qwen4 vision tower: runs the Hugging Face Qwen4ExpVisionModel
(transformers.models.qwen4_exp, unmodified) on the CPU in bf16 with the checkpoint's
model.visual.* weights, on synthetic images, and dumps inputs and activations as .npy.

Normally started through ref/oracle/run_vision.sh. Per case <out>/<case>/:
  patches.npy   [N,1536] u2 (bf16 bits) pixel rows in HF order (C, T, 16, 16; 2x2 merge-block order)
  grid_thw.npy  [I,3] i32
  embed.npy     [N,1152] u2 patch_embed + interpolated pos_embed (input of block 0)
  b00.norm1.npy [N,1152] u2 block 0 norm1 output
  b00.attn.npy  [N,1152] u2 block 0 attention output (after proj)
  bXX.npy       [N,1152] u2 output of block XX (00, 13, 26 by default; 26 = last_hidden_state)
  merger.norm.npy [N,1152] u2 merger LayerNorm output
  merged.npy    [N/4,2048] u2 merged features (pooler_output)
  rope_cos.npy  [N,72] f4 rotary cos table (sin in rope_sin.npy)
With --fp32 the same patches run through an fp32 copy of the model instead and every tensor is saved
as f4 into <out>/<case>_f32/ (the bf16 noise floor: compare engine and HF bf16 against it).
The synthetic image is a smooth random field plus a little noise in [-1, 1] (already normalized
the way image_mean = image_std = 0.5 would), patchified exactly as Qwen2VLImageProcessor.patchify.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

CASES = {
    # name: list of (t, h, w) grids, one per image or video (the frame is doubled into the temporal
    # patch as the image processor does for images)
    "sq32": [(1, 32, 32)],
    "r24x40": [(1, 24, 40)],
    "batch2": [(1, 16, 20), (1, 28, 12)],
    "sq64": [(1, 64, 64)],
    # a video of t = 2 temporal patches (each its own attention segment) followed by an image
    "video2": [(2, 16, 20), (1, 12, 12)],
}


def synth_image(h_px, w_px, seed):
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(1, 3, max(2, h_px // 48), max(2, w_px // 48), generator=g) * 2 - 1
    img = torch.nn.functional.interpolate(low, size=(h_px, w_px), mode="bicubic", align_corners=False)
    img = img + 0.08 * torch.randn(1, 3, h_px, w_px, generator=g)
    return img.clamp(-1, 1)[0]  # [3, H, W]


def patchify(img, ps=16, merge=2, tps=2):
    c, H, W = img.shape
    gh, gw = H // ps, W // ps
    p = img.reshape(c, gh // merge, merge, ps, gw // merge, merge, ps)
    p = p.permute(1, 4, 2, 5, 0, 3, 6)  # [gh/m, gw/m, m, m, c, ps, ps]
    p = p.unsqueeze(5).expand(-1, -1, -1, -1, -1, tps, -1, -1)
    return p.reshape(gh * gw, c * tps * ps * ps)


def bits(t):
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def load_visual(model_dir, M, cfg):
    from safetensors import safe_open

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    names = sorted(k for k in idx if k.startswith("model.visual."))
    with torch.device("meta"):
        model = M.Qwen4ExpVisionModel(cfg)
    by_file = {}
    for k in names:
        by_file.setdefault(idx[k], []).append(k)
    state = {}
    for f, ks in by_file.items():
        with safe_open(os.path.join(model_dir, f), framework="pt") as sf:
            for k in ks:
                state[k[len("model.visual."):]] = sf.get_tensor(k)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    # inv_freq buffers are not persistent; rebuild them on the CPU
    if unexpected:
        raise RuntimeError(f"unexpected weights: {unexpected[:5]}")
    for m in missing:
        if "inv_freq" not in m:
            raise RuntimeError(f"missing weight {m}")
    rot = model.rotary_pos_emb
    inv, _ = rot.compute_axial_rope_parameters(cfg)
    rot.inv_freq = inv
    rot.original_inv_freq = inv.clone()
    model.eval()
    return model, len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="sq32,r24x40,batch2")
    ap.add_argument("--blocks", default="0,13,26")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--fp32", action="store_true", help="run an fp32 copy of the model (dumps <case>_f32)")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 8)

    import transformers.models.qwen4_exp.modeling_qwen4_exp as M
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig

    vc = dict(json.load(open(os.path.join(args.model, "config.json")))["vision_config"])
    vc.pop("model_type", None)
    vc.pop("deepstack_visual_indexes", None)
    cfg = Qwen4ExpVisionConfig(**vc)
    cfg._attn_implementation = args.attn
    t0 = time.time()
    model, nw = load_visual(args.model, M, cfg)
    print(f"loaded {nw} vision tensors in {time.time() - t0:.1f} s; inv_freq {model.rotary_pos_emb.inv_freq[:3].tolist()}"
          f" attn {cfg._attn_implementation}", flush=True)
    if args.fp32:
        model = model.float()
    keep = [int(b) for b in args.blocks.split(",")]

    for case in args.cases.split(","):
        grids = CASES[case]
        rows = []
        for ii, (t, h, w) in enumerate(grids):
            for f in range(t):  # one synthetic image per temporal patch (frames doubled as for images)
                img = synth_image(h * 16, w * 16, seed=1000 * list(CASES).index(case) + 10 * ii + f + 1)
                rows.append(patchify(img))
        patches = torch.cat(rows, 0).to(torch.bfloat16)
        grid = torch.tensor(grids, dtype=torch.int64)
        d = os.path.join(args.out, case + ("_f32" if args.fp32 else ""))
        if args.fp32:
            patches = patches.float()  # the bf16 patches, exactly
        os.makedirs(d, exist_ok=True)

        caps = {}
        hooks = []
        def save(name):
            def f(mod, inp, out):
                caps[name] = out[0] if isinstance(out, tuple) else out
            return f
        def save_in(name):
            def f(mod, inp):
                caps[name] = inp[0]
            return f
        hooks.append(model.blocks[0].register_forward_pre_hook(save_in("embed")))
        hooks.append(model.blocks[0].norm1.register_forward_hook(save("b00.norm1")))
        hooks.append(model.blocks[0].attn.register_forward_hook(save("b00.attn")))
        hooks.append(model.merger.norm.register_forward_hook(save("merger.norm")))
        for b in keep:
            hooks.append(model.blocks[b].register_forward_hook(save(f"b{b:02d}")))
        orig_rope = model.rotary_pos_emb.forward
        def rope_spy(x, pos):
            cos, sin = orig_rope(x, pos)
            caps["rope_cos"], caps["rope_sin"] = cos, sin
            return cos, sin
        model.rotary_pos_emb.forward = rope_spy
        t0 = time.time()
        with torch.no_grad():
            out = model(patches, grid_thw=grid)
        dt = time.time() - t0
        model.rotary_pos_emb.forward = orig_rope
        for hk in hooks:
            hk.remove()

        np.save(os.path.join(d, "patches.npy"), bits(patches))  # bf16 bits also for --fp32
        np.save(os.path.join(d, "grid_thw.npy"), grid.numpy().astype(np.int32))
        for k, v in caps.items():
            if k.startswith("rope_") or args.fp32:
                np.save(os.path.join(d, k + ".npy"), v.float().numpy())
            else:
                assert v.dtype == torch.bfloat16, (k, v.dtype)
                np.save(os.path.join(d, k + ".npy"), bits(v))
        merged = out.pooler_output
        np.save(os.path.join(d, "merged.npy"), merged.float().numpy() if args.fp32 else bits(merged))
        print(f"{case}: grids {grids} N {patches.shape[0]} merged {tuple(merged.shape)} "
              f"rms {merged.float().pow(2).mean().sqrt():.4f} ({dt:.1f} s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
