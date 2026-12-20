#!/usr/bin/env bash
set -euo pipefail

share=${1:?usage: run_llama_candidate.sh SHARE TAG}
tag=${2:?usage: run_llama_candidate.sh SHARE TAG}
[[ $share == 40 || $share == 50 || $share == 60 || $share == 70 ]] || exit 2
[[ $tag =~ ^[A-Za-z0-9._-]+$ ]] || exit 2

repro=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$repro/../../../.." && pwd)
expected_source=$(<"$repro/shared-spec-source.sha")
actual_source=$(git -C "$repo" rev-parse HEAD:vllm_ascend HEAD:csrc HEAD:examples/benchmark_nano_pearl_speculative.py)
[[ $actual_source == "$expected_source" ]] || {
  echo "SpecSLO production source differs from shared model contract" >&2
  exit 2
}
(cd "$repo" && sha256sum --check --status "$repro/shared-launch-source.sha256") || {
  echo "SpecSLO shared launch scripts differ from the paired model contract" >&2
  exit 2
}
export SPECSLO_REQUEST_MANIFEST=${SPECSLO_REQUEST_MANIFEST:-$repro/manifests/mix-tight-${share}.jsonl}
export SPECSLO_RESULT_ROOT="$repro/results/llama"
export SPECSLO_PRODUCTION_GATE_SCRIPT="$repro/gate_mix.py"
export SPECSLO_VISIBLE_DEVICES=${SPECSLO_VISIBLE_DEVICES:-1,2,6,7}
export SPECSLO_LOOSE_ADMISSION_TIGHT_GATE=${SPECSLO_LOOSE_ADMISSION_TIGHT_GATE:--1}
export SPECSLO_LOOSE_ADMISSION_NORMAL_GATE=${SPECSLO_LOOSE_ADMISSION_NORMAL_GATE:--1}
export SPECSLO_LOOSE_ACTIVE_CAP=${SPECSLO_LOOSE_ACTIVE_CAP:-8}
export SPECSLO_TIGHT_TARGET_BURST=${SPECSLO_TIGHT_TARGET_BURST:-0}
python "$repro/preflight_candidate.py" "$SPECSLO_REQUEST_MANIFEST" \
  "${SPECSLO_GAMMA:-4}" "${SPECSLO_MIN_GAMMA:-4}" \
  "${SPECSLO_VERIFICATION_BUDGET:-128}" "${SPECSLO_MAX_TARGET_BATCH:-16}" \
  "${SPECSLO_BATCH_SIZE:-64}" "${SPECSLO_TIGHT_HOME_FRACTION:-0.5}"
exec bash "$repo/research/specslo-linear-650/reproduction/llama70b/run_candidate.sh" "$tag"
