## What and why

<!-- What the change does, and why it is needed. Link the issue if there is one. -->

## Measurements

<!-- For performance or numerics changes: before / after numbers, the hardware, and the command. -->

## Checklist

- [ ] Tests run (`scripts/test.sh`, plus the kernel tests and model checks this change touches); list them and the hardware:
- [ ] New kernels have a test against a CPU reference, and every GPU spin stays well below one second
- [ ] SYCL kernel functor names are unique across the tree
- [ ] Every new source file has an SPDX header (`SPDX-License-Identifier: Apache-2.0`)
- [ ] Code taken from another project names its origin and license in the file and in `NOTICE`
- [ ] No weights, packs, activation dumps, local paths, hostnames or keys are committed
- [ ] Commit subjects are short and imperative, and the bodies explain why
