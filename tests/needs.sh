#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CTest wrapper for tests that read local reference data (checkpoints, oracle dumps, packs):
#
#   tests/needs.sh VAR[,VAR...] [NAME=VALUE ...] -- COMMAND [ARG ...]
#
# Every VAR must be set to an existing file or directory; otherwise the test is skipped: the script
# says which variable is missing and exits 77 (the tests' SKIP_RETURN_CODE). In the NAME=VALUE
# assignments (exported to COMMAND) and in the arguments, @VAR@ is replaced by the value of VAR.
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: tests/needs.sh VAR[,VAR...] [NAME=VALUE ...] -- COMMAND [ARG ...]" >&2
  exit 2
fi

IFS=',' read -r -a vars <<< "$1"
shift
for v in "${vars[@]}"; do
  if [[ -z "${!v:-}" ]]; then
    echo "SKIP: $v is not set (see cmake/tests.cmake for the reference data this test reads)"
    exit 77
  fi
  if [[ ! -e "${!v}" ]]; then
    echo "SKIP: $v=${!v} does not exist"
    exit 77
  fi
done

subst() {
  local s="$1" v
  for v in "${vars[@]}"; do s="${s//@$v@/${!v}}"; done
  printf '%s' "$s"
}

while [[ $# -gt 0 && "$1" != "--" ]]; do
  [[ "$1" == *=* ]] || { echo "tests/needs.sh: expected NAME=VALUE or --, got '$1'" >&2; exit 2; }
  export "${1%%=*}=$(subst "${1#*=}")"
  shift
done
[[ $# -gt 1 ]] || { echo "tests/needs.sh: no command after --" >&2; exit 2; }
shift

cmd=()
for a in "$@"; do cmd+=("$(subst "$a")"); done
exec "${cmd[@]}"
