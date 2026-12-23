#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/bench.sh: decode and prefill speed of the model in a checkpoint, on both cards, with the
# benchmark prompts in bench/prompts (see bench/prompts/README.md for the exact settings).
set -euo pipefail

usage() {
  cat <<'EOF'
usage: scripts/bench.sh --model CKPT --packs PACKS [--tokens N] [--drafts "0 1 2 3"]
                        [--prefill "1024 8192 32768"] [--capacity N] [--log FILE]

Runs the three benchmark prompts (en, zh, code) through build/crocinfer-run inside the build image on
both cards (scripts/run.sh with CARDS=0,1; the checkpoint and the packs are mounted read-only),
then prefill() of synthetic prompts, and prints one table.

  --model CKPT     checkpoint directory: NemoChonk-Nano-95B-A7B (params.json + tekken.json) or
                   Qwen4-35B-A3B-FP8 (config.json); the model type comes from it
  --packs PACKS    directory with the model's crocinfer-pack output
  --tokens N       greedy tokens per prompt, EOS ignored (default: Nano 256, Qwen4 300)
  --drafts LIST    MTP drafts per cycle to compare, 0 = plain decoding (default: Nano "0 1 2 3",
                   Qwen4 "0 1 2 3 7"; for Qwen4 the value is the most drafts per cycle, the count
                   adapts below it)
  --prefill LIST   prompt sizes for the prefill benchmark (default "1024 8192 32768"; "" skips it)
  --capacity N     context of the run (default: 1024 above the largest prefill size, at least 16384)
  --log FILE       keep the full output there (default: a temporary file, printed at the end)

Environment: CROCINFER_IMAGE (the build image, as for scripts/run.sh), CROCINFER_DOCKER_ARGS (extra docker
options), CARDS (default 0,1). Build first: scripts/run.sh "cmake --build build --target crocinfer-run".
EOF
}

model="" packs="" tokens="" drafts="" prefill="1024 8192 32768" capacity="" log=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) model="$2"; shift 2 ;;
    --packs) packs="$2"; shift 2 ;;
    --tokens) tokens="$2"; shift 2 ;;
    --drafts) drafts="$2"; shift 2 ;;
    --prefill) prefill="$2"; shift 2 ;;
    --capacity) capacity="$2"; shift 2 ;;
    --log) log="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n "$model" && -n "$packs" ]] || { usage >&2; exit 2; }
[[ -d "$model" ]] || { echo "no such checkpoint directory: $model" >&2; exit 2; }
[[ -d "$packs" ]] || { echo "no such pack directory: $packs" >&2; exit 2; }
model="$(cd "$model" && pwd)"
packs="$(cd "$packs" && pwd)"

repo="$(cd "$(dirname "$0")/.." && pwd)"
run_bin=build/crocinfer-run
if [[ "${CROCINFER_PREBUILT:-}" == 1 ]]; then
  run_bin=/opt/crocinfer/bin/crocinfer-run  # inside the release image
else
  [[ -x "$repo/build/crocinfer-run" ]] || { echo "build/crocinfer-run is missing: build it first (see --help)" >&2; exit 2; }
fi

if [[ -f "$model/config.json" ]]; then
  arch=qwen4 name="Qwen4-35B-A3B"
  : "${tokens:=300}" "${drafts:=0 1 2 3 7}"
elif [[ -f "$model/params.json" && -f "$model/tekken.json" ]]; then
  arch=nano name="NemoChonk-Nano-95B-A7B"
  : "${tokens:=256}" "${drafts:=0 1 2 3}"
else
  echo "cannot tell the model type of $model (config.json: Qwen4; params.json + tekken.json: Nano)" >&2
  exit 2
fi

csv() { echo "$*" | tr -s ' ,' ',' | sed 's/^,//; s/,$//'; }
largest=0
for n in $prefill; do (( n > largest )) && largest=$n; done
if [[ -z "$capacity" ]]; then
  capacity=$(( (largest + 1024 + 1023) / 1024 * 1024 ))
  (( capacity < 16384 )) && capacity=16384
fi

cmd="$run_bin --packs /packs --model /model --capacity $capacity --bench-prompts bench/prompts/$arch"
cmd+=" --max-new $tokens --spec $(csv "$drafts")"
if [[ $arch == nano ]]; then
  cmd+=" --system 'You are a helpful assistant.' --reasoning-effort low --greedy --ignore-eos"
else
  cmd="CROCINFER_PF_BENCH_SPLITS=160 $cmd"  # the default prefill pairing only
fi
[[ -n "${prefill// /}" ]] && cmd+=" --prefill-bench $(csv "$prefill")"

if [[ -z "$log" ]]; then log="$(mktemp -t crocinfer-bench.XXXXXX.log)"; fi
echo "$name: $cmd"
echo "(running on cards ${CARDS:-0,1}; full output in $log)"
if ! CARDS="${CARDS:-0,1}" CROCINFER_DOCKER_ARGS="-v $model:/model:ro -v $packs:/packs:ro ${CROCINFER_DOCKER_ARGS:-}" \
    "$repo/scripts/run.sh" "$cmd" >"$log" 2>&1; then
  tail -n 20 "$log" >&2
  echo "the run failed; full output in $log" >&2
  exit 1
fi

echo
grep -m1 'loaded in' "$log" || true
if [[ $arch == nano ]]; then
  echo "greedy, $tokens tokens per prompt (EOS ignored), system prompt + reasoning effort low"
else
  echo "greedy, $tokens tokens per prompt (EOS ignored), reasoning off; second of two rounds"
fi
awk '
  /^result / {
    for (i = 2; i <= NF; ++i) { split($i, kv, "="); v[kv[1]] = kv[2] }
    if (!header++) printf "%-6s %6s %8s %13s %11s %8s %14s\n", "prompt", "drafts", "tok/s", "tokens/cycle", "acceptance", "prefill", "same as plain"
    printf "%-6s %6s %8s %13s %11s %8s %14s\n", v["prompt"], v["drafts"], v["tok_s"], v["tokens_per_cycle"], v["acceptance"], v["prefill_tok_s"], v["plain_match"]
  }
  END { if (!header) { print "no results (see the log)"; exit 1 } }
' "$log"
if grep -q '^  n=' "$log"; then
  echo
  echo "prefill (tok/s):"
  awk '/^  n=/ { sub("n=", "", $1); printf "  %6s tokens  %8s\n", $1, $2 }' "$log"
fi
echo
echo "full output: $log"
