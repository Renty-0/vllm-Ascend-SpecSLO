#!/usr/bin/env bash
set -euo pipefail

share=${1:?usage: run_qwen_candidate.sh SHARE TAG}
tag=${2:?usage: run_qwen_candidate.sh SHARE TAG}
[[ $share == 40 || $share == 50 || $share == 60 || $share == 70 ]] || exit 2
[[ $tag =~ ^[A-Za-z0-9._-]+$ ]] || exit 2

repro=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=/root/SpecSLO/specslo-linear-650-publish
export SPECSLO_REQUEST_MANIFEST="$repro/manifests/mix-tight-${share}.jsonl"
export SPECSLO_RESULT_ROOT="$repro/results/qwen"
export SPECSLO_PRODUCTION_GATE_SCRIPT="$repro/gate_mix.py"
export SPECSLO_MC2_PROFILE="$repro/profiles/mc2-profile-qwen-llama-rope-rebind.json"
export SPECSLO_VISIBLE_DEVICES=1,2,6,7 SPECSLO_BATCH_SIZE=64
export SPECSLO_MC2_MODE=on SPECSLO_ABLATION_MODE=auto
export SPECSLO_DRAFT_MODEL=/root/data/shared-models/Qwen3-0.6B
export SPECSLO_TARGET_MODEL=/root/data/shared-models/Qwen3-32B
export SPECSLO_GAMMA=4 SPECSLO_MIN_GAMMA=4 SPECSLO_VERIFICATION_BUDGET=128
export SPECSLO_NORMAL_ACTIVE_CAP=8 SPECSLO_EAGER_CLASS_FLOOR_BIAS=0.1
export SPECSLO_LOOSE_ADMISSION_TIGHT_GATE=6
export SPECSLO_DRAIN_PADDING_REPAIR=0
exec bash "$repo/research/specslo-linear-650/run.sh" "$tag" 0.4
