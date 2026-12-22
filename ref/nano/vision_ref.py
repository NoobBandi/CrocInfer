# SPDX-License-Identifier: Apache-2.0
"""CPU reference of NemoChonk Nano's vision path: image -> [IMG] embeddings, in bf16 as vLLM serves it.

    MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview SCRIPT=vision_ref.py ref/nano/run.sh \\
        --image /dumps/in/chart.png [--image ...] [--make-test-images /dumps/in]

Written from vLLM's Pixtral code as Mistral's Nano wrapper uses it
(vllm/model_executor/models/pixtral.py: VisionTransformer, PatchMerger, VisionLanguageAdapter;
mistral_large5/nvidia/model.py: MistralLarge5ForConditionalGeneration, which sets the adapter's GELU
to the tanh form and the pre-projector norm's eps to the text model's):

  pixels   mistral_common ImageEncoder: scale down to <= 1540 px a side (aspect kept), round each side
           up to a multiple of 28 px, cv2.resize INTER_CUBIC on float32 RGB, /255, CLIP mean / std
  patches  14 x 14 patches, rows of (C, 14, 14) in row-major patch order, bf16
  x        patch_conv (a linear, no bias) -> ln_pre RMSNorm
  30 x     x += wo(attn(rope2d(wq, wk, wv(norm(x))))); x += w2(silu(w1(n)) * w3(n)), n = norm(x)
           2D rope: 64 interleaved pairs per 128-dim head, pairs 0..31 rotate by row * freqs[0::2],
           pairs 32..63 by col * freqs[1::2], freqs = 10000^(-2i/128); attention over the whole image
  out      pre_mm_projector_norm -> 2x2 patch merge (channel-major, as F.unfold) -> merging_layer
           -> w_out(gelu_tanh(w_in(.)))                                          [N / 4, 3072]

Every op runs on bf16 tensors with fp32 inside (RMSNorm as vLLM's forward_native: normalize in fp32,
round, multiply by the weight in bf16; rope in fp32; SiLU * up in fp32 with one rounding, as the fused
activation kernels; softmax in fp32). Writes per image a directory <out>/vision/<name>/ with
manifest.json, the prompt ids of a one-image user turn, the pixels and every block's output.

--fp32 runs the same math in fp32 instead (weights and every activation) into <name>-fp32/: the
yardstick for the bf16 drift of the last blocks, against which test_nano_vision compares both the
engine and the bf16 reference.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mistral_common.protocol.instruct.chunk import ImageURLChunk, TextChunk
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from safetensors import safe_open

BF = torch.bfloat16
EPS = 1e-5


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf.to(BF) * w


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.linear(x, w)  # bf16 in and out, fp32 accumulation on CPU


class Weights:
    def __init__(self, model: str):
        idx = json.load(open(os.path.join(model, "consolidated.safetensors.index.json")))["weight_map"]
        self.files: dict[str, str] = {}
        for k, f in idx.items():
            self.files[k] = os.path.join(model, f)
        self.cache: dict[str, torch.Tensor] = {}

    def __call__(self, name: str) -> torch.Tensor:
        if name not in self.cache:
            with safe_open(self.files[name], "pt") as f:
                self.cache[name] = f.get_tensor(name).to(BF)
        return self.cache[name]


def freqs_2d(head_dim: int, side: int, theta: float) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    h = torch.arange(side)
    fh = torch.outer(h, freqs[::2]).float()
    fw = torch.outer(h, freqs[1::2]).float()
    f2 = torch.cat([fh[:, None, :].repeat(1, side, 1), fw[None, :, :].repeat(side, 1, 1)], dim=-1)
    return torch.polar(torch.ones_like(f2), f2)  # [side, side, head_dim / 2] complex64


def rope(x: torch.Tensor, fc: torch.Tensor) -> torch.Tensor:  # x [N, H, D] bf16, fc [N, D / 2]
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * fc[:, None, :]).flatten(2).to(BF)


def encode(W: Weights, vc: dict, pixels: np.ndarray, dump) -> torch.Tensor:
    p = vc["patch_size"]
    D, H = vc["hidden_size"], vc["num_attention_heads"]
    hd = D // H
    C, Hp, Wp = pixels.shape
    gh, gw = Hp // p, Wp // p
    img = torch.from_numpy(pixels)
    patches = img.reshape(C, gh, p, gw, p).permute(1, 3, 0, 2, 4).reshape(gh * gw, C * p * p).to(BF)
    dump("patches", patches)
    conv = W("vision_encoder.patch_conv.weight").reshape(D, -1)
    x = rms_norm(linear(patches, conv), W("vision_encoder.ln_pre.weight"))
    dump("embed", x)
    rows = torch.arange(gh).repeat_interleave(gw)
    cols = torch.arange(gw).repeat(gh)
    fc = freqs_2d(hd, vc["image_size"] // p, vc["rope_theta"])[rows, cols]
    N = gh * gw
    for b in range(vc["num_hidden_layers"]):
        pre = f"vision_encoder.transformer.layers.{b}."
        n = rms_norm(x, W(pre + "attention_norm.weight"))
        q = rope(linear(n, W(pre + "attention.wq.weight")).reshape(N, H, hd), fc)
        k = rope(linear(n, W(pre + "attention.wk.weight")).reshape(N, H, hd), fc)
        v = linear(n, W(pre + "attention.wv.weight")).reshape(N, H, hd)
        s = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / math.sqrt(hd)
        a = torch.einsum("hqk,khd->qhd", torch.softmax(s, dim=-1), v.float()).to(BF).reshape(N, D)
        if b == 0:
            dump("b00.attn", a)
        x = x + linear(a, W(pre + "attention.wo.weight"))
        n = rms_norm(x, W(pre + "ffn_norm.weight"))
        g = linear(n, W(pre + "feed_forward.w1.weight"))
        u = linear(n, W(pre + "feed_forward.w3.weight"))
        act = (F.silu(g.float()) * u.float()).to(BF)
        x = x + linear(act, W(pre + "feed_forward.w2.weight"))
        dump(f"b{b:02d}", x)
    x = rms_norm(x, W("pre_mm_projector_norm.weight"))
    dump("norm", x)
    m = vc["spatial_merge_size"]
    grid = np.arange(N).reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1, m * m)
    merged = x[torch.from_numpy(grid)].transpose(1, 2).reshape(grid.shape[0], -1)
    x = linear(merged, W("patch_merger.merging_layer.weight"))
    dump("merged", x)
    x = F.gelu(linear(x, W("vision_language_adapter.w_in.weight")), approximate="tanh")
    x = linear(x, W("vision_language_adapter.w_out.weight"))
    dump("features", x)
    return x


def make_test_images(dirpath: Path) -> list[Path]:
    """Synthetic, license-free test images: a labelled bar chart and shapes with text."""
    from PIL import Image, ImageDraw

    dirpath.mkdir(parents=True, exist_ok=True)
    out = []
    im = Image.new("RGB", (640, 420), "white")
    d = ImageDraw.Draw(im)
    for i, (h, c) in enumerate([(120, "#257de0"), (260, "#f47230"), (190, "#00b894")]):
        d.rectangle([80 + i * 170, 360 - h, 180 + i * 170, 360], fill=c)
    d.line([60, 360, 600, 360], fill="black", width=3)
    d.text((240, 30), "SALES 2026", fill="black", font_size=36)
    out.append(dirpath / "chart.png")
    im.save(out[-1])
    im = Image.new("RGB", (900, 300), "#f4f1e8")
    d = ImageDraw.Draw(im)
    d.ellipse([40, 60, 220, 240], fill="red")
    d.rectangle([300, 60, 480, 240], fill="blue")
    d.text((560, 120), "CROC 42", fill="black", font_size=56)
    out.append(dirpath / "shapes.png")
    im.save(out[-1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--make-test-images", help="write the synthetic test images to this directory and use them")
    ap.add_argument("--prompt", default="Describe this image.")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--fp32", action="store_true",
                    help="compute in fp32 (the accuracy yardstick) and write <name>-fp32 directories")
    a = ap.parse_args()
    if a.fp32:
        global BF
        BF = torch.float32
    torch.set_num_threads(a.threads)
    images = [Path(p) for p in a.image]
    if a.make_test_images:
        images += make_test_images(Path(a.make_test_images))
    if not images:
        ap.error("no --image")

    vc = json.load(open(os.path.join(a.model, "params.json")))["vision_encoder"]
    tok = MistralTokenizer.from_file(os.path.join(a.model, "tekken.json"))
    W = Weights(a.model)
    enc = tok.instruct_tokenizer.image_encoder
    for path in images:
        name = path.stem
        d = Path(a.out) / "vision" / (name + ("-fp32" if a.fp32 else ""))
        d.mkdir(parents=True, exist_ok=True)
        url = "file://" + str(path.resolve())
        e = enc(ImageURLChunk(image_url=url))
        req = ChatCompletionRequest(messages=[UserMessage(content=[TextChunk(text=a.prompt), ImageURLChunk(image_url=url)])])
        prompt = tok.encode_chat_completion(req).tokens
        manifest = {"image": path.name, "pixels_shape": list(e.image.shape), "image_tokens": e.tokens,
                    "prompt_text": a.prompt, "prompt_ids": prompt, "tensors": {}}

        def dump(tname: str, t: torch.Tensor) -> None:
            arr = t.contiguous().view(torch.int16).numpy().view(np.uint16) if t.dtype == torch.bfloat16 else t.numpy()
            np.save(d / f"{tname}.npy", arr)
            manifest["tensors"][tname] = {"shape": list(t.shape), "dtype": "bf16" if t.dtype == torch.bfloat16 else str(arr.dtype)}

        np.save(d / "pixels.npy", e.image.astype(np.float32))
        feats = encode(W, vc, e.image.astype(np.float32), dump)
        json.dump(manifest, open(d / "manifest.json", "w"), indent=1)
        print(f"{name}: pixels {e.image.shape}, {feats.shape[0]} image tokens, prompt {len(prompt)} ids -> {d}", flush=True)


if __name__ == "__main__":
    main()
