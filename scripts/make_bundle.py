#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lay out a model's packs and the few checkpoint files the engine still reads as one directory for a
Hugging Face model repository, so a user can download that instead of the checkpoint and skip packing.

    scripts/make_bundle.py --model CHECKPOINT --packs PACKS --out DIR

DIR gets:
  packs/        the three .b70pack files (hard links when PACKS is on the same file system)
  model/        what crocinfer-serve --model reads besides the packs: the tokenizer and configuration
                files, the license, and vision.safetensors with only the vision tower's tensors (the
                packs leave it out; the server reads it from the model directory)
  README.md     the model card: where the weights come from, their license, how to use the bundle
  crocinfer-bundle.json   kind, engine version, pack format, source model and its revision

Standard library only. The vision tensors are copied byte for byte, with their dtype and shape.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys

KINDS = {
    "nano": {
        "id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "name": "NemoChonk-Nano-95B-A7B",
        "pack": "nano-95b-a7b",
        "files": ["params.json", "tekken.json", "LICENSE.md"],
        "license": "other",
        "license_name": "mistral-5-ecosystem-open-weight-license",
        "license_file": "LICENSE.md",
        "vision": ("vision_encoder.", "patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm."),
        "serve": "nano",
    },
    "qwen4": {
        "id": "Qwen/Qwen4-35B-A3B-FP8",
        "name": "Qwen4-35B-A3B-FP8",
        "pack": "qwen4-35b-a3b",
        "files": ["config.json", "generation_config.json", "tokenizer_config.json", "tiktoken.model",
                  "preprocessor_config.json", "LICENSE"],
        "license": "apache-2.0",
        "license_file": "LICENSE",
        "vision": ("model.visual.",),
        "serve": "qwen4",
    },
}


def kind_of(model):
    if os.path.isfile(os.path.join(model, "params.json")) and os.path.isfile(os.path.join(model, "tekken.json")):
        return "nano"
    if os.path.isfile(os.path.join(model, "config.json")):
        return "qwen4"
    sys.exit(f"{model}: not a NemoChonk Nano or Qwen4-35B-A3B checkpoint")


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def write_vision(model, prefixes, out):
    """Copies the tensors whose names start with one of the prefixes into one safetensors file."""
    found = []  # (name, dtype, shape, file, absolute begin, length)
    for fn in sorted(os.listdir(model)):
        if not fn.endswith(".safetensors"):
            continue
        path = os.path.join(model, fn)
        header, base = read_header(path)
        for name, t in header.items():
            if name != "__metadata__" and name.startswith(prefixes):
                b, e = t["data_offsets"]
                found.append((name, t["dtype"], t["shape"], path, base + b, e - b))
    if not found:
        sys.exit(f"{model}: no tensors start with {prefixes}")
    found.sort()
    header, off = {"__metadata__": {"format": "pt"}}, 0
    for name, dtype, shape, _, _, n in found:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for _, _, _, path, begin, n in found:
            with open(path, "rb") as src:
                src.seek(begin)
                while n:
                    chunk = src.read(min(n, 64 << 20))
                    if not chunk:
                        sys.exit(f"{path}: truncated")
                    f.write(chunk)
                    n -= len(chunk)
    return len(found), off


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def readme(k, version, revision, nbytes):
    kd = KINDS[k]
    meta = [f"license: {kd['license']}"]
    if "license_name" in kd:
        meta += [f"license_name: {kd['license_name']}", f"license_link: model/{kd['license_file']}"]
    meta += [f"base_model: {kd['id']}", "tags:", "- crocinfer", "- intel-arc", "- b70pack"]
    gb = nbytes / 1e9
    return f"""---
{chr(10).join(meta)}
---

# {kd['name']} for CrocInfer

[{kd['id']}](https://huggingface.co/{kd['id']}) (revision `{revision}`), converted into the weight
packs of [CrocInfer](https://github.com/NoobBandi/CrocInfer) {version}: a C++/SYCL inference engine for
two Intel Arc Pro B70 GPUs. With this repository the engine starts without downloading the original
checkpoint or packing it ({gb:.0f} GB to download).

- `packs/`: one pack per card and one for host memory, every tensor in the layout its kernel reads
  (pack format 1, [docs/PACK.md](https://github.com/NoobBandi/CrocInfer/blob/main/docs/PACK.md)).
- `model/`: the tokenizer and configuration files of the checkpoint, its license, and
  `vision.safetensors` with the vision tower's tensors copied unchanged.

The conversion keeps the precision the engine runs at and adds nothing else; how each tensor is
converted is in the pack documentation. Packs made by another engine version may not load.

## Use

```sh
git clone https://github.com/NoobBandi/CrocInfer && cd CrocInfer
./crocinfer serve {kd['serve']}
```

`./crocinfer` downloads this repository when its version matches. By hand:

```sh
hf download <this repository> --local-dir {kd['serve']}-bundle
scripts/serve.sh --model {kd['serve']}-bundle/model --packs {kd['serve']}-bundle/packs
```

## License

The weights keep the license of the original model: see `model/{kd['license_file']}`, which applies
to everything in this repository that is derived from them. CrocInfer itself is Apache-2.0.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument("--packs", required=True, help="directory with the three .b70pack files")
    ap.add_argument("--out", required=True, help="output directory (must not exist)")
    ap.add_argument("--revision", default="", help="the checkpoint's Hugging Face revision (commit), for the card")
    a = ap.parse_args()
    k = kind_of(a.model)
    kd = KINDS[k]
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    version = open(os.path.join(repo, "VERSION")).read().strip()
    revision = a.revision or "unknown"

    os.makedirs(os.path.join(a.out, "packs"))
    os.makedirs(os.path.join(a.out, "model"))
    total = 0
    for part in ("rank0", "rank1", "host"):
        fn = f"{kd['pack']}.{part}.b70pack"
        src = os.path.join(a.packs, fn)
        if not os.path.isfile(src):
            sys.exit(f"{src} missing")
        link_or_copy(src, os.path.join(a.out, "packs", fn))
        total += os.path.getsize(src)
    for fn in kd["files"]:
        src = os.path.join(a.model, fn)
        if not os.path.isfile(src):
            sys.exit(f"{src} missing")
        shutil.copy2(src, os.path.join(a.out, "model", fn))
        total += os.path.getsize(src)
    n, nbytes = write_vision(a.model, kd["vision"], os.path.join(a.out, "model", "vision.safetensors"))
    total += nbytes
    print(f"vision.safetensors: {n} tensors, {nbytes / 1e9:.2f} GB")

    commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(a.out, "crocinfer-bundle.json"), "w") as f:
        json.dump({"kind": k, "crocinfer_version": version, "crocinfer_commit": commit, "pack_format": 1,
                   "source_model": kd["id"], "source_revision": revision}, f, indent=2)
        f.write("\n")
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(readme(k, version, revision, total))
    print(f"{a.out}: {total / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
