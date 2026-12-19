---
name: Bug report
about: Something crashes, hangs, gives wrong output or is slower than expected
title: ""
labels: bug
assignees: ""
---

<!-- Security vulnerabilities: please do not file them here; see SECURITY.md. -->

## What happened

<!-- What you did, what you expected, and what happened instead. -->

## Hardware and software

- Cards (number and model, e.g. 2 x Arc Pro B70; board vendor if known):
- Host (CPU, RAM, PCIe slots if relevant):
- Linux distribution and kernel version (`uname -r`):
- GPU driver (`xe` kernel driver; compute-runtime / Level Zero version if different from the image):
- Build image tag (`CROCINFER_IMAGE`):
- CrocInfer commit (`git rev-parse --short HEAD`):

## Model

- Model / checkpoint (e.g. `Qwen/Qwen4-35B-A3B-FP8`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`):
- Packs (how they were made, e.g. `crocinfer-pack --dense-fp8`; does `crocinfer-pack --verify` pass?):

## Command

```sh
# the exact command line (crocinfer-serve, crocinfer-run, a test, ...) and environment variables such as CARDS
```

<!-- For a server bug, the request body (or a minimal one that reproduces it). -->

## Logs

```text
# the full output, including the start-up lines; for a crash, the last lines before it
```

<!-- Please remove local paths, hostnames and keys you do not want to publish. -->
