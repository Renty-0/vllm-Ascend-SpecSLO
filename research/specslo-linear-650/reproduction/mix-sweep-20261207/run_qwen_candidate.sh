#!/usr/bin/env bash
set -euo pipefail

share=${1:?usage: run_qwen_candidate.sh SHARE TAG}
tag=${2:?usage: run_qwen_candidate.sh SHARE TAG}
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
export SPECSLO_RESULT_ROOT="$repro/results/qwen"
export SPECSLO_PRODUCTION_GATE_SCRIPT="$repro/gate_mix.py"
export SPECSLO_MC2_PROFILE="$repro/profiles/mc2-profile-qwen-llama-rope-rebind.json"
export SPECSLO_VISIBLE_DEVICES=${SPECSLO_VISIBLE_DEVICES:-1,2,6,7} SPECSLO_BATCH_SIZE=${SPECSLO_BATCH_SIZE:-64}
export SPECSLO_MC2_MODE=on SPECSLO_ABLATION_MODE=auto
export SPECSLO_DRAFT_MODEL=/root/data/shared-models/Qwen3-0.6B
export SPECSLO_TARGET_MODEL=/root/data/shared-models/Qwen3-32B
export SPECSLO_GAMMA=${SPECSLO_GAMMA:-4}
export SPECSLO_MIN_GAMMA=${SPECSLO_MIN_GAMMA:-$SPECSLO_GAMMA}
export SPECSLO_VERIFICATION_BUDGET=${SPECSLO_VERIFICATION_BUDGET:-128}
export SPECSLO_NORMAL_ACTIVE_CAP=${SPECSLO_NORMAL_ACTIVE_CAP:-8} SPECSLO_EAGER_CLASS_FLOOR_BIAS=${SPECSLO_EAGER_CLASS_FLOOR_BIAS:-0.1}
export SPECSLO_LOOSE_ADMISSION_TIGHT_GATE=${SPECSLO_LOOSE_ADMISSION_TIGHT_GATE:-6}
export SPECSLO_DRAIN_PADDING_REPAIR=0
python "$repro/preflight_candidate.py" "$SPECSLO_REQUEST_MANIFEST" \
  "$SPECSLO_GAMMA" "$SPECSLO_MIN_GAMMA" "$SPECSLO_VERIFICATION_BUDGET" \
  "${SPECSLO_MAX_TARGET_BATCH:-32}" "$SPECSLO_BATCH_SIZE" \
  "${SPECSLO_TIGHT_HOME_FRACTION:-0.5}"
exec bash "$repo/research/specslo-linear-650/run.sh" "$tag" 0.4
