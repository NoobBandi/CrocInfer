# Contributing to CrocInfer

Issues and pull requests are welcome: bug reports, measurements on other machines, kernel
improvements, fixes to the server and the parsers. For a larger change (a new model, a new kernel
family, a change to the pack format), please open an issue first so the design can be discussed
before the work is done.

## Build

Everything builds and runs inside one pinned image (Intel oneAPI DPC++ 2026.1 with compute-runtime
26.35 and IGC 2.41.5). Battlemage AOT needs that runtime and compiler, so please do not build on the
host or in another image; results from other toolchains are hard to compare.

```sh
docker/build-image.sh                     # prints the tag, crocinfer-dev:2026.1-26.35-<date>
export CROCINFER_IMAGE=crocinfer-dev:<tag>
scripts/run.sh "cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx && cmake --build build -j"
```

`scripts/run.sh "<command>"` runs a command in the image with the repository mounted at `/src`.
`CARDS` selects the cards (Level Zero indices, default `1`; `0,1` for two-card runs), and
`CROCINFER_DOCKER_ARGS` adds docker options such as read-only mounts of a checkpoint or packs. See
[docs/USAGE.md](docs/USAGE.md) for converting checkpoints and serving.

## Tests

`scripts/test.sh` runs the test suite in the image. The tests are registered with CTest and
labelled, so a subset can also be run directly with `ctest -L <label>` from the build directory.

- **CPU-only tests** need no GPU: the tokenizer, chat rendering, the reasoning and tool-call parsers,
  JSON, pack I/O and image preprocessing (`test_mistral_parser`, `test_tool_parser`, `test_io`,
  `test_image_preprocess`). Every change to `src/server/`, `src/tokenizer/`, `src/io/` or
  `src/vision/` should pass them.
- **Kernel tests** (`build/test_*`) run each kernel on a B70 and compare it with a CPU reference;
  most of them also time the kernel. Run the tests of every kernel you touch, and report the timing
  before and after for a performance change.
- **Model checks** compare the full forward passes with reference activations (`crocinfer-run --oracle`,
  `crocinfer-nano-check --full`, `ref/`). They need the checkpoint, packs and reference dumps; run them for
  changes to `src/model/` or to numerics shared by the models.
- Some Python checkers in `tests/` (tokenizer, parsers, image preprocessing, packs) compare the C++
  code with the models' own Python code or with vLLM. Their docstrings say which image they need.

Please state in the pull request which tests you ran and on what hardware.

## Development rules

- **GPU spins stay below one second.** Every busy-wait or polling loop on the device is bounded
  well below one second. The `xe` driver resets a queue after a 5 s job, which takes the whole
  process down with it.
- **SYCL kernel functors get file-unique names.** Same-named functors in anonymous namespaces of two
  translation units collide at launch (launch errors or a lost device). Give each functor a name
  that is unique across the tree, for example prefixed with its file or kernel family.
- **No weights, activation dumps, local paths or keys** in commits: no checkpoint or pack files,
  no `.npy` / `.bin` dumps, no absolute paths from your machine, no tokens or credentials. Use
  environment variables or command-line arguments for paths, and keep large outputs under `build/`.
- **Every source file carries an SPDX header** on its first line (after a shebang, if any):
  `// SPDX-License-Identifier: Apache-2.0` for C++, `# SPDX-License-Identifier: Apache-2.0` for
  Python, shell, CMake and Dockerfiles. Vendored third-party files under `third_party/` keep their own
  license. Code copied or translated from another project needs a comment naming its origin and
  license, and an entry in [NOTICE](NOTICE); its license must be compatible with Apache-2.0.
- Kernel interfaces in `include/crocinfer/` take raw device pointers, shapes and a `sycl::queue`, and do no
  allocation inside. New kernels come with a test against a CPU reference.

## Commits and pull requests

- One logical change per commit. The subject follows [Conventional Commits](https://www.conventionalcommits.org):
  a type (`feat`, `fix`, `perf`, `docs`, `test`, `refactor`, `ci`, `chore`), an optional scope, and a
  short imperative summary (`perf(nano): keep the MTP head in MXFP8`, `fix(server): reject n > 1`).
  The body explains why the change is needed and what was measured, not only what changed.
- A sign-off (`Signed-off-by`) is not required.
- Keep pull requests focused; unrelated clean-ups are easier to review separately.
- By contributing you agree that your contribution is licensed under the Apache License 2.0, as
  section 5 of the license describes.

## Releases

1. Set `VERSION`, commit, and tag the commit `vVERSION`.
2. `docker/build-release.sh --push` builds `ghcr.io/noobbandi/crocinfer:VERSION` (and `:latest`) from
   `git archive HEAD` and pushes it. It needs the build image (docker/build-image.sh) and a login to
   ghcr.io with `write:packages`.
3. When the pack format or a pack plan changed, rebuild the packed models:
   `scripts/make_bundle.py --model CHECKPOINT --packs PACKS --out DIR --revision COMMIT`, then upload
   DIR to its Hugging Face repository (`hf upload REPO DIR .`).
4. Publish the GitHub release with the notes: what changed, the measured speeds, and the image tag.

## Reporting security issues

Please do not open a public issue for a vulnerability. See [SECURITY.md](SECURITY.md).
