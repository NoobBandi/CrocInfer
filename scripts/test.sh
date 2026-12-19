#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build if needed and run the CTest sets (labels in cmake/tests.cmake) inside the pinned image.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: scripts/test.sh [cpu|gpu|gpu2|all] [--host] [-- CTEST_ARGS...]

Builds the tree if needed, then runs the labelled CTest sets and prints a summary.

  cpu    tests that need no GPU (parsers, pack I/O, image preprocessing)
  gpu    kernel tests on one card (CARDS, default 1)
  gpu2   two-card tests (CARDS=0,1; both cards must be idle)
  all    cpu, then gpu, then gpu2 (the default)

Everything runs inside the pinned build image through scripts/run.sh (CROCINFER_IMAGE selects the tag),
using the build directory CROCINFER_BUILD_DIR (default build, relative to the repository).

  --host        cpu only: build with the host compiler (-DCROCINFER_CPU_ONLY=ON, in build-cpu/) and run
                there, without Docker or a GPU (as CI does). Chosen automatically for cpu when the
                machine has no /dev/dri render node.
  -- ARGS       passed to ctest, e.g. -- -R gemv, -- -LE slow, -- -j4, -- -V

Tests labelled needs-ref compare with local reference data (checkpoints, oracle dumps, packs). They
are skipped unless the variables listed in cmake/tests.cmake are set, for example
  CROCINFER_QWEN4_MODEL=/models/Qwen4-35B-A3B-FP8 CROCINFER_QWEN4_ORACLE=/scratch/oracle scripts/test.sh gpu
Each set variable's path is mounted read-only into the container at the same path.

"All passed" means every test that ran exited 0: each kernel matched its CPU reference (or the
parser its expected output) within the tolerances the test itself states. Skipped tests did not
run and are listed by ctest; they are not failures.
EOF
}

mode=all
host=0
ctest_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    cpu|gpu|gpu2|all) mode=$1 ;;
    --host) host=1 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; ctest_args=("$@"); break ;;
    *) echo "scripts/test.sh: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
BUILD="${CROCINFER_BUILD_DIR:-build}"

if [[ $host -eq 1 && $mode != cpu ]]; then
  echo "scripts/test.sh: --host runs only the cpu set" >&2
  exit 2
fi
if [[ $mode == cpu && $host -eq 0 && ! -e /dev/dri/renderD128 ]]; then
  echo "No GPU render node: building and running the cpu set with the host compiler (--host)."
  host=1
fi

extra=""
if [[ ${#ctest_args[@]} -gt 0 ]]; then extra=$(printf ' %q' "${ctest_args[@]}"); fi

declare -a names results
fail=0
record() {  # record NAME EXIT_CODE
  names+=("$1")
  if [[ $2 -eq 0 ]]; then results+=("passed"); else results+=("FAILED (ctest exit $2)"); fail=1; fi
}

if [[ $host -eq 1 ]]; then
  if [[ ! -f build-cpu/CMakeCache.txt ]]; then
    gen=()
    if command -v ninja >/dev/null; then gen=(-G Ninja); fi
    cmake -S . -B build-cpu "${gen[@]}" -DCROCINFER_CPU_ONLY=ON
  fi
  cmake --build build-cpu -j "$(nproc)"
  rc=0
  ctest --test-dir build-cpu -L cpu --output-on-failure "${ctest_args[@]}" || rc=$?
  record "cpu (host build)" $rc
else
  # Reference data for the needs-ref tests: pass each set variable through, its path mounted read-only.
  for v in CROCINFER_QWEN4_MODEL CROCINFER_QWEN4_DUMPS CROCINFER_QWEN4_ORACLE CROCINFER_QWEN4_VISION_DUMPS CROCINFER_QWEN4_PACKS \
           CROCINFER_QWEN4_BF16_PACKS CROCINFER_NANO_MODEL CROCINFER_NANO_DUMPS CROCINFER_NANO_FP8_DUMPS CROCINFER_NANO_KNORM; do
    p="${!v:-}"
    [[ -n "$p" ]] || continue
    if [[ ! -e "$p" ]]; then echo "warning: $v=$p does not exist; its tests will be skipped" >&2; continue; fi
    p="$(realpath "$p")"
    CROCINFER_DOCKER_ARGS="${CROCINFER_DOCKER_ARGS:-} -v $p:$p:ro -e $v=$p"
  done
  export CROCINFER_DOCKER_ARGS="${CROCINFER_DOCKER_ARGS:-}"

  configure="cmake -S . -B $BUILD -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx"
  scripts/run.sh "{ [ -f $BUILD/build.ninja ] || $configure; } && cmake --build $BUILD"

  run_set() {  # run_set NAME CARDS LABEL_REGEX
    local rc=0
    echo
    echo "==== $1 (CARDS=$2) ===="
    CARDS="$2" scripts/run.sh "ctest --test-dir $BUILD -L '$3' --output-on-failure$extra" || rc=$?
    record "$1" $rc
  }
  case "$mode" in
    cpu) run_set cpu "${CARDS:-1}" '^cpu$' ;;
    gpu) run_set gpu "${CARDS:-1}" '^gpu$' ;;
    gpu2) run_set gpu2 0,1 '^gpu2$' ;;
    all)
      run_set cpu "${CARDS:-1}" '^cpu$'
      run_set gpu "${CARDS:-1}" '^gpu$'
      run_set gpu2 0,1 '^gpu2$'
      ;;
  esac
fi

echo
echo "==== summary ===="
for i in "${!names[@]}"; do printf '  %-18s %s\n' "${names[$i]}" "${results[$i]}"; done
if [[ $fail -eq 0 ]]; then
  echo "All passed: every test that ran matched its reference within the test's own tolerances."
  echo "Skipped tests (listed above by ctest) need reference data: see 'scripts/test.sh --help'."
else
  echo "Some tests FAILED: rerun one with 'scripts/test.sh <set> -- -R <name> -V' for its full output."
fi
exit $fail
