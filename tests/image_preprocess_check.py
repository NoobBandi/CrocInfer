#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compares src/vision/image_preprocess (build/test_image_preprocess --dump) with the checkpoint's processor.

Driver (host):
    tests/image_preprocess_check.py --model-dir /path/to/Qwen4-35B-A3B-FP8 [--work DIR] [--build] [--bench]

Stages:
  1. gen   (python image, as the calling uid): synthetic test images written with PIL into WORK -- photo-like
           noise + gradients + hard edges at odd sizes, a tiny image (upscaled by min_pixels), huge ones
           (downscaled by max_pixels), RGBA / LA / tRNS PNGs, 8- and 16-bit grayscale, palette GIFs, JPEGs
           (4:2:0, 4:4:4, progressive, grayscale, EXIF-rotated), BMPs (24 / 32 bit / palette), PNGs carrying
           every EXIF orientation, a WebP (must be refused), plus a smart_resize sweep;
  2. cpp   (crocinfer-dev image through scripts/run.sh): test_image_preprocess --dump / --smart-resize;
  3. ref   (python image): AutoImageProcessor from the checkpoint (Qwen2VLImageProcessor, torchvision
           backend) on Image.open + ImageOps.exif_transpose (what vLLM feeds it), compared stage by stage:
           decoded RGB bytes, pixel_values (float32) and their bf16 rounding. For every image the reference
           is also run on the C++ decoder's RGB, which isolates resize/normalize/patchify from decoder
           differences (JPEG).
The python image is qwen4-vllm-xpu:dflash2-20261204 (transformers 5.23, torch 2.15, torchvision 0.29,
Pillow 13), overridable with IMGCHECK_IMAGE. Build first (or pass --build):
    scripts/run.sh "cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx && \
                    cmake --build build --target test_image_preprocess"
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY_IMAGE = os.environ.get("IMGCHECK_IMAGE", "qwen4-vllm-xpu:dflash2-20261204")

# ---------------------------------------------------------------------------------------------------
# stage gen (inside the python image)


def photo(rng, h, w, edges=True):
    import numpy as np
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    chans = []
    for c in range(3):
        base = 128 + 90 * np.sin(xx / (23 + 9 * c) + c) * np.cos(yy / (41 - 7 * c) - c)
        base += 60 * (xx / max(w - 1, 1) - 0.5) * (1 if c != 1 else -1) + 40 * (yy / max(h - 1, 1) - 0.5)
        chans.append(base)
    img = np.stack(chans, -1) + rng.normal(0, 22, (h, w, 3))
    if edges:
        # hard-edged blocks at the extremes and a fine checkerboard stress the bicubic overshoot clamp
        for _ in range(12):
            y0, x0 = rng.integers(0, h), rng.integers(0, w)
            y1, x1 = min(h, y0 + rng.integers(1, max(2, h // 4))), min(w, x0 + rng.integers(1, max(2, w // 4)))
            img[y0:y1, x0:x1] = rng.choice([0, 255], size=3)
        ch, cw = min(h, 40), min(w, 40)
        img[:ch, :cw] = (((yy[:ch, :cw].astype(int) + xx[:ch, :cw].astype(int)) % 2) * 255)[..., None]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def stage_gen(work: Path):
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(1234)
    work.mkdir(parents=True, exist_ok=True)
    (work / "out").mkdir(exist_ok=True)
    entries = []  # (file name, min_pixels or None, max_pixels or None)

    def add(name, im, **kw):
        im.save(work / name, **kw)
        entries.append((name, None, None))

    add("photo_517x333.png", Image.fromarray(photo(rng, 333, 517)))
    add("tiny_20x20.png", Image.fromarray(photo(rng, 20, 20)))
    add("small_100x37.png", Image.fromarray(photo(rng, 37, 100)))
    add("wide_3000x32.png", Image.fromarray(photo(rng, 32, 3000)))
    add("big_5000x3000.png", Image.fromarray(photo(rng, 3000, 5000)))
    add("huge_6000x4000.png", Image.fromarray(photo(rng, 4000, 6000)))
    add("square_2048.png", Image.fromarray(photo(rng, 2048, 2048)))
    add("hd_1280x720.png", Image.fromarray(photo(rng, 720, 1280)))
    rgb = photo(rng, 211, 301)
    alpha = np.clip(np.rint(np.linspace(0, 255, 301)[None, :] * np.ones((211, 1)) +
                            rng.normal(0, 40, (211, 301))), 0, 255).astype(np.uint8)
    alpha[:20] = 0
    alpha[-20:] = 255
    add("rgba_301x211.png", Image.fromarray(np.dstack([rgb, alpha]), "RGBA"))
    gray = photo(rng, 190, 257)[..., 0]
    add("gray_257x190.png", Image.fromarray(gray, "L"))
    add("la_257x190.png", Image.fromarray(np.dstack([gray, alpha[:190, :257]]), "LA"))
    g16 = np.clip(rng.normal(300, 400, (96, 128)), 0, 65535).astype(np.uint16)
    add("gray16_128x96.png", Image.fromarray(g16))
    rgb16 = (photo(rng, 77, 91).astype(np.uint16) * 257 + rng.integers(0, 256, (77, 91, 3))).astype(">u2")
    try:  # 16-bit RGB PNG written by hand (Pillow cannot save one)
        import zlib, struct
        raw = b"".join(b"\0" + rgb16[y].tobytes() for y in range(77))
        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 91, 77, 16, 2, 0, 0, 0)) + \
            chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
        (work / "rgb16_91x77.png").write_bytes(png)
        entries.append(("rgb16_91x77.png", None, None))
    except Exception as e:  # pragma: no cover
        print("rgb16 skipped:", e)
    pal = Image.fromarray(photo(rng, 150, 230)).quantize(64)
    add("palette_230x150.png", pal)
    pal_t = pal.copy()
    pal_t.info["transparency"] = 5
    add("palette_trns_230x150.png", pal_t, transparency=5)
    rgbt = photo(rng, 120, 160)
    rgbt[30:60, 40:90] = (10, 200, 30)
    add("rgb_trns_160x120.png", Image.fromarray(rgbt), transparency=(10, 200, 30))
    add("palette_230x150.gif", Image.fromarray(photo(rng, 150, 230)).quantize(128))
    add("palette_trns_230x150.gif", Image.fromarray(photo(rng, 150, 230)).quantize(128), transparency=7)
    jp = Image.fromarray(photo(rng, 333, 517))
    add("photo_517x333.jpg", jp, quality=90)
    add("photo444_517x333.jpg", jp, quality=95, subsampling=0)
    add("photo_prog_517x333.jpg", jp, quality=85, progressive=True)
    add("gray_257x190.jpg", Image.fromarray(gray, "L"), quality=90)
    add("square_2048.jpg", Image.open(work / "square_2048.png"), quality=90)
    ex = Image.Exif()
    ex[0x0112] = 6
    add("exif6_517x333.jpg", jp, quality=90, exif=ex)
    add("bmp24_301x211.bmp", Image.fromarray(rgb))
    add("bmp32_301x211.bmp", Image.fromarray(np.dstack([rgb, alpha]), "RGBA"))
    add("bmp8_230x150.bmp", pal)
    small = Image.fromarray(photo(rng, 45, 70))
    for o in range(1, 9):
        ex = Image.Exif()
        ex[0x0112] = o
        add(f"orient{o}_70x45.png", small, exif=ex)
    try:
        add("photo_517x333.webp", jp, quality=90)
    except Exception as e:  # pragma: no cover
        print("webp skipped:", e)
    # the processor with a server-side pixel cap and a raised floor
    entries.append(("photo_517x333.png", 65536, 100000))
    entries.append(("hd_1280x720.png", 65536, 262144))
    entries.append(("small_100x37.png", 400000, 16777216))
    # random sizes and caps: many different scale factors for the resize weights (up and down, one or
    # both axes)
    for i in range(160):
        h, w = int(rng.integers(1, 900)), int(rng.integers(1, 900))
        if max(h, w) / min(h, w) > 150:
            h = max(h, w // 150 + 1)
        name = f"rand{i:03d}_{w}x{h}.png"
        Image.fromarray(photo(rng, h, w, edges=bool(i % 2))).save(work / name)
        mn = int(rng.choice([1024, 4096, 65536, 300000]))
        mx = int(rng.choice([16777216, 131072, 50000, 20000]))
        entries.append((name, mn, max(mn, mx)))
    with open(work / "list.txt", "w") as f:
        for name, mn, mx in entries:
            f.write(name + ("" if mn is None else f" {mn} {mx}") + "\n")
    # smart_resize sweep: random sizes and caps
    with open(work / "sr.txt", "w") as f:
        for _ in range(20000):
            h = int(rng.choice([rng.integers(1, 64), rng.integers(1, 4000), rng.integers(1, 20000)]))
            w = int(rng.choice([rng.integers(1, 64), rng.integers(1, 4000), rng.integers(1, 20000)]))
            mn = int(rng.choice([65536, 3136, 1 << 20]))
            mx = int(rng.choice([16777216, 1 << 20, 262144, 1003520]))
            f.write(f"{h} {w} {mn} {mx}\n")
    print(f"gen: {len(entries)} entries in {work}")


# ---------------------------------------------------------------------------------------------------
# stage ref (inside the python image)


def stage_ref(work: Path, model: str):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoImageProcessor
    from transformers.image_transforms import convert_to_rgb
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    ip = AutoImageProcessor.from_pretrained(model, trust_remote_code=True)
    print(f"reference: {type(ip).__name__} backend={getattr(ip, 'backend', '?')} size={dict(ip.size)}")

    # smart_resize sweep
    cpp = (work / "sr_cpp.txt").read_text().split("\n")
    bad = 0
    lines = (work / "sr.txt").read_text().split("\n")
    n = 0
    for line, got in zip(lines, cpp):
        if not line:
            continue
        h, w, mn, mx = map(int, line.split())
        try:
            want = "%d %d" % smart_resize(h, w, 32, mn, mx)
        except ValueError:
            want = "error"
        n += 1
        if want != got:
            bad += 1
            if bad <= 5:
                print(f"  smart_resize({h}, {w}, min={mn}, max={mx}): ref {want} cpp {got}")
    print(f"smart_resize sweep: {n} cases, {bad} mismatches")

    rows = []
    failures = 0
    for line in (work / "list.txt").read_text().split("\n"):
        if not line:
            continue
        parts = line.split()
        name = parts[0]
        kw = {}
        tag = base = name
        if len(parts) == 3:
            kw["size"] = {"shortest_edge": int(parts[1]), "longest_edge": int(parts[2])}
            tag = f"{name} [{parts[1]},{parts[2]}]"
            base = f"{name}@{parts[1]}_{parts[2]}"
        mpath = work / "out" / (base + ".json")
        meta = json.loads(mpath.read_text()) if mpath.exists() else None
        try:
            im = Image.open(work / name)
            im = ImageOps.exif_transpose(im)
            ref_rgb = np.asarray(convert_to_rgb(im, return_numpy=True))
        except Exception:
            im = ref_rgb = None
        if meta is None or "error" in meta:
            err = meta["error"] if meta else "no output"
            ok = name.endswith(".webp") and err == "unsupported format: webp"
            rows.append((tag, "-", "-", "refused: " + err, "", "", "", "OK" if ok else "FAIL"))
            failures += 0 if ok else 1
            continue
        out = work / "out" / base
        cw, ch = meta["width"], meta["height"]
        c_rgb = np.fromfile(str(out) + ".rgb", dtype=np.uint8).reshape(ch, cw, 3)
        res = ip(images=im, return_tensors="pt", **kw)
        pv = res["pixel_values"].float().numpy()
        grid = res["image_grid_thw"][0].tolist()
        c_pv = np.fromfile(str(out) + ".f32", dtype=np.float32).reshape(-1, meta["patch_dim"])
        c_bf = np.fromfile(str(out) + ".bf16", dtype=np.uint16).reshape(-1, meta["patch_dim"])
        ref_bf = res["pixel_values"].to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        # the reference on the C++ decoder's pixels: resize + normalize + patchify only
        res2 = ip(images=c_rgb.copy(), return_tensors="pt", input_data_format="channels_last", **kw)
        pv2 = res2["pixel_values"].float().numpy()
        same_shape = ref_rgb is not None and ref_rgb.shape == c_rgb.shape
        dec = "shape!" if not same_shape else (
            f"{int((ref_rgb != c_rgb).any(-1).sum())} px, max {int(np.abs(ref_rgb.astype(int) - c_rgb).max())}")
        if grid != meta["grid_thw"] or pv.shape != c_pv.shape:
            rows.append((tag, f"{cw}x{ch}", f"grid ref {grid} cpp {meta['grid_thw']}", dec, "", "", "", "FAIL"))
            failures += 1
            continue
        d_pv = float(np.abs(pv - c_pv).max())
        n_bf = int((ref_bf != c_bf).sum())
        d_pv2 = float(np.abs(pv2 - c_pv).max())
        exact_resize = d_pv2 == 0.0
        exact = d_pv == 0.0 and n_bf == 0
        jpeg = name.endswith(".jpg")
        verdict = "exact" if exact else ("decoder only" if (jpeg and exact_resize) else "FAIL")
        if verdict == "FAIL":
            failures += 1
        rows.append((tag, f"{cw}x{ch}", f"{meta['resized_width']}x{meta['resized_height']} {grid} "
                     f"tok {meta['num_tokens']}", dec, f"{d_pv:.3g}", f"{n_bf}/{c_bf.size}", f"{d_pv2:.3g}", verdict))
    rand = [r for r in rows if r[0].startswith("rand")]
    if rand:
        rows = [r for r in rows if not r[0].startswith("rand")]
        n_exact = sum(r[-1] == "exact" for r in rand)
        rows.append((f"rand*.png x{len(rand)} [random caps]", "1..900 px sides", "random", "-",
                     f"{max(float(r[4]) for r in rand):.3g}", f"{sum(int(r[5].split('/')[0]) for r in rand)} total",
                     f"{max(float(r[6]) for r in rand):.3g}", f"{n_exact}/{len(rand)} exact"))
    hdr = ("image [min,max]", "decoded", "resized / grid_thw / tokens", "decode diff (ref vs stb)",
           "pv max|d|", "bf16 != ", "pv max|d| on cpp RGB", "")
    widths = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
    for r in [hdr] + rows:
        print("  ".join(str(c).ljust(wd) for c, wd in zip(r, widths)))
    print("FAILURES:", failures + bad)
    return 1 if failures + bad else 0


# ---------------------------------------------------------------------------------------------------
# driver (host)


def docker_py(work: Path, args, model_dir=None):
    cmd = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           "-v", f"{REPO}:/src:ro", "-v", f"{work}:/work"]
    if model_dir:
        cmd += ["-v", f"{model_dir}:/model:ro"]
    cmd += ["--entrypoint", "/opt/venv/bin/python", PY_IMAGE, "/src/tests/image_preprocess_check.py"] + args
    return subprocess.run(cmd).returncode


def run_cpp(work: Path, cmd: str):
    env = dict(os.environ, CROCINFER_DOCKER_ARGS=f"-v {work}:/work", CARDS=os.environ.get("CARDS", "1"))
    return subprocess.run([str(REPO / "scripts/run.sh"), cmd], env=env).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "ref"])
    ap.add_argument("--work", default=str(REPO / "build/imgcheck"))
    ap.add_argument("--model-dir")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if a.stage == "gen":
        return stage_gen(Path(a.work))
    if a.stage == "ref":
        return stage_ref(Path(a.work), "/model")
    if not a.model_dir:
        ap.error("--model-dir is required")
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if a.build and run_cpp(work, "cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx >/dev/null"
                           " && cmake --build build --target test_image_preprocess"):
        return 1
    if docker_py(work, ["--stage", "gen", "--work", "/work"]):
        return 1
    if run_cpp(work, "build/test_image_preprocess && build/test_image_preprocess --dump /work && "
                     "build/test_image_preprocess --smart-resize /work/sr.txt > /work/sr_cpp.txt"):
        return 1
    rc = docker_py(work, ["--stage", "ref", "--work", "/work"], model_dir=a.model_dir)
    if a.bench:
        run_cpp(work, "for f in square_2048.png square_2048.jpg hd_1280x720.png big_5000x3000.png huge_6000x4000.png; do "
                      "build/test_image_preprocess --bench /work/$f 5; done")
    return rc


if __name__ == "__main__":
    sys.exit(main())
