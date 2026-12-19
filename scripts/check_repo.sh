#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Repository hygiene checks, run by CI and usable locally before a commit:
#   - every tracked source file (C++, Python, shell, CMake, Dockerfile, YAML) carries an
#     SPDX-License-Identifier line in its first lines (third_party/ keeps its own licenses);
#   - no tracked file looks like weights or activation dumps: model / tensor formats by extension,
#     or anything larger than 5 MB;
#   - no tracked file holds a home-directory path or a private key / access token.
# Checks the files git tracks (including staged ones), so run it from a checkout.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: scripts/check_repo.sh [--help]

Checks the tracked files of this repository: SPDX headers on source files, no weights / dumps
(by extension or > 5 MB), no home-directory paths or keys. Exits 1 and lists the offending
files when a check fails.
EOF
}
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  "") ;;
  *) usage >&2; exit 2 ;;
esac

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
MAX_BYTES=$((5 * 1024 * 1024))
fail=0
report() {  # report LIST FAIL_TITLE OK_TITLE
  local list="$1"
  shift
  if [[ -n "$list" ]]; then
    echo "FAIL: $1"
    sed 's/^/  /' <<< "$list"
    fail=1
  else
    echo "ok:   $2"
  fi
}

mapfile -d '' files < <(git ls-files -z)

# 1. SPDX headers
spdx=$(for f in "${files[@]}"; do
  [[ -f "$f" ]] || continue
  case "$f" in
    third_party/*) continue ;;
    *.cpp|*.cc|*.c|*.h|*.hpp|*.inc|*.py|*.sh|*.cmake|*.yml|*.yaml|CMakeLists.txt|*/CMakeLists.txt|Dockerfile|*/Dockerfile|*.Dockerfile) ;;
    *) continue ;;
  esac
  head -n 5 "$f" | grep -q 'SPDX-License-Identifier:' || echo "$f"
done)
report "$spdx" "source files without an SPDX-License-Identifier line in their first 5 lines" "SPDX headers"

# 2. weights, dumps, large files
big=$(for f in "${files[@]}"; do
  [[ -f "$f" ]] || continue
  case "${f,,}" in
    *.safetensors|*.b70pack|*.gguf|*.npy|*.npz|*.pt|*.pth|*.ckpt|*.bin|*.onnx|*.h5|*.pkl|*.pickle|*.spv|*.o|*.a|*.so)
      echo "$f (file type)"; continue ;;
  esac
  size=$(stat -c %s "$f")
  if (( size > MAX_BYTES )); then echo "$f ($((size / 1024 / 1024)) MB)"; fi
done)
report "$big" "files that look like weights, dumps or build output (or exceed 5 MB)" "no weights, dumps or files over 5 MB"

# 3. local paths and secrets
leaks=$({
  git grep -nIE '/home/[a-z_][a-z0-9_-]*/|/Users/[A-Za-z][A-Za-z0-9_-]*/' -- ':!third_party' || true
  git grep -nIE 'BEGIN [A-Z ]*PRIVATE KEY|\bhf_[A-Za-z0-9]{30,}\b|\bgh[pousr]_[A-Za-z0-9]{30,}\b' -- ':!third_party' || true
})
report "$leaks" "home-directory paths or keys in tracked files" "no home-directory paths or keys"

if (( fail )); then
  echo "check_repo: FAILED"
  exit 1
fi
echo "check_repo: all checks passed"
