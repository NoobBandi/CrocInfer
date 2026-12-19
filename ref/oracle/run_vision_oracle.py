# SPDX-License-Identifier: Apache-2.0
"""Image prompt oracle: the HF reference (CPU, bf16) on one chat turn with an image.

Runs the checkpoint's own processor (Qwen4VLProcessor: chat rendering, pad expansion, pixel
preprocessing), the vision tower (Qwen4ExpVisionModel), Qwen4's M-RoPE position rule and the text
model on inputs_embeds, then decodes greedily. Dumps what the engine needs to check each stage:

  meta.json          input_ids (expanded), image grid_thw, image token span, position rows (3 x L),
                     greedy tokens with their top-20 ids / logits per step, decoded text
  pixel_values.f32   [patches][1536] float32 (processor output, HF patch order)
  image_embeds.bf16  [image tokens][2048] bf16 (vision tower + merger output)

Usage (inside the CPU reference image, ref/Dockerfile; see run_vision.sh for the mounts):
  run_vision_oracle.py --model /model --image /in/shapes.png --text "..." --out /dumps/vision/shapes
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_oracle as ro  # noqa: E402


def rope_positions(ids, mm_types, grids, merge):
    """Qwen4ExpModel.get_rope_index for one sequence of images and text: [3][L] positions."""
    pos = np.zeros((3, len(ids)), dtype=np.int64)
    cur, i, g = 0, 0, 0
    while i < len(ids):
        j = i
        while j < len(ids) and mm_types[j] == mm_types[i]:
            j += 1
        if mm_types[i] == 0:
            n = j - i
            pos[:, i:j] = np.arange(cur, cur + n)[None]
            cur += n
        else:
            t, h, w = (int(x) for x in grids[g])
            g += 1
            gh, gw = h // merge, w // merge
            assert t == 1 and gh * gw == j - i, (t, gh, gw, j - i)
            hh, ww = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            pos[0, i:j] = cur
            pos[1, i:j] = cur + hh.reshape(-1)
            pos[2, i:j] = cur + ww.reshape(-1)
            cur += max(gh, gw)
        i = j
    return pos, cur - len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/model")
    ap.add_argument("--image", required=True)
    ap.add_argument("--text", default="Describe this image.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-text-model", action="store_true", help="processor and vision tower only")
    args = ap.parse_args()
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)

    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    from PIL import Image
    from transformers import AutoProcessor
    import transformers.models.qwen4_exp.modeling_qwen4_exp as M
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    proc = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    image = Image.open(args.image)
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": args.text}]}]
    enc = proc.apply_chat_template(messages, tokenize=True, return_dict=True, add_generation_prompt=True,
                                   enable_thinking=False, return_tensors="pt")
    ids = enc["input_ids"][0].tolist()
    pixel_values = enc["pixel_values"].float()
    grids = enc["image_grid_thw"].tolist()
    image_id = cfg["image_token_id"]
    mm = [1 if t == image_id else 0 for t in ids]
    span = [mm.index(1), sum(mm)]
    log(f"{len(ids)} tokens, image grid {grids}, image tokens at {span[0]}..{span[0] + span[1] - 1}, "
        f"pixel_values {tuple(pixel_values.shape)}")
    pixel_values.numpy().astype(np.float32).tofile(os.path.join(args.out, "pixel_values.f32"))

    vc = dict(cfg["vision_config"])
    vc.pop("model_type", None)
    vconf = Qwen4ExpVisionConfig(**vc)
    vconf._attn_implementation = "sdpa"
    with torch.device("meta"):
        vis = M.Qwen4ExpVisionModel(vconf)
    vis.eval()
    ckpt = ro.Checkpoint(args.model)
    for name, p in list(vis.named_parameters()):
        t = ckpt.get("model.visual." + name)
        assert t.dtype == torch.bfloat16 and tuple(t.shape) == tuple(p.shape), name
        ro.set_param(vis, name, t)
    inv = vis.rotary_pos_emb.compute_axial_rope_parameters(vconf)[0]
    vis.rotary_pos_emb.inv_freq = inv
    vis.rotary_pos_emb.original_inv_freq = inv.clone()
    with torch.no_grad():
        feats = vis(pixel_values.to(torch.bfloat16), grid_thw=enc["image_grid_thw"]).pooler_output
    assert feats.dtype == torch.bfloat16 and feats.shape[0] == span[1], feats.shape
    feats.view(torch.int16).numpy().tofile(os.path.join(args.out, "image_embeds.bf16"))
    log(f"vision tower: {tuple(feats.shape)}")

    pos, delta = rope_positions(ids, mm, grids, vconf.spatial_merge_size)
    meta = {"input_ids": ids, "grid_thw": grids, "image_span": span, "positions": pos.tolist(), "rope_delta": int(delta),
            "text": args.text, "image_size": list(image.size)}
    if not args.skip_text_model:
        Mt, config, model = ro.build_model(args.model, "sdpa")
        log("loading text weights")
        ro.load_weights(Mt, config, model, ckpt, log)
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache(config=model.config)
        with torch.no_grad():
            emb = model.model.embed_tokens(torch.tensor([ids]))
            mask = torch.tensor(mm, dtype=torch.bool)[None, :, None]
            emb = emb.masked_scatter(mask, feats)
        gen, tops = [], []
        step_in = dict(inputs_embeds=emb, position_ids=torch.from_numpy(pos)[:, None, :],
                       ple_input_ids=torch.tensor([ids]))
        L = len(ids)
        for s in range(args.gen):
            t = time.time()
            with torch.no_grad():
                out = model(**step_in, past_key_values=cache, use_cache=True, logits_to_keep=1)
            lf = out.logits[0, -1].float().numpy()
            top_ids, top_vals = ro.topk_ties_low_id(lf, 20)
            nxt = int(top_ids[0])
            gen.append(nxt)
            tops.append({"ids": [int(x) for x in top_ids], "logits": [float(x) for x in top_vals]})
            log(f"step {s}: {nxt} ({time.time() - t:.1f} s)")
            if nxt in ro.EOS_IDS:
                break
            p = L + s + delta
            step_in = dict(input_ids=torch.tensor([[nxt]]), position_ids=torch.full((3, 1, 1), p, dtype=torch.long),
                           ple_input_ids=torch.tensor([[nxt]]))
        meta["generated"] = gen
        meta["top20"] = tops
        meta["generated_text"] = proc.tokenizer.decode(gen)
        log(f"generated: {meta['generated_text']!r}")
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    log("done")


if __name__ == "__main__":
    main()
