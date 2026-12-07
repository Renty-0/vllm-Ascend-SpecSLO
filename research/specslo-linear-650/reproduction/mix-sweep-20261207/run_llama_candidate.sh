#!/usr/bin/env bash
set -euo pipefail

share=${1:?usage: run_llama_candidate.sh SHARE TAG}
tag=${2:?usage: run_llama_candidate.sh SHARE TAG}
[[ $share == 40 || $share == 50 || $share == 60 || $share == 70 ]] || exit 2
[[ $tag =~ ^[A-Za-z0-9._-]+$ ]] || exit 2

repro=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$repro/../../../.." && pwd)
export SPECSLO_REQUEST_MANIFEST="$repro/manifests/mix-tight-${share}.jsonl"
export SPECSLO_RESULT_ROOT="$repro/results/llama"
export SPECSLO_PRODUCTION_GATE_SCRIPT="$repro/gate_mix.py"
export SPECSLO_VISIBLE_DEVICES=1,2,6,7
export SPECSLO_LOOSE_ADMISSION_TIGHT_GATE=${SPECSLO_LOOSE_ADMISSION_TIGHT_GATE:--1}
export SPECSLO_LOOSE_ADMISSION_NORMAL_GATE=${SPECSLO_LOOSE_ADMISSION_NORMAL_GATE:--1}
export SPECSLO_LOOSE_ACTIVE_CAP=${SPECSLO_LOOSE_ACTIVE_CAP:-8}
export SPECSLO_TIGHT_TARGET_BURST=${SPECSLO_TIGHT_TARGET_BURST:-0}
exec bash "$repo/research/specslo-linear-650/reproduction/llama70b/run_candidate.sh" "$tag"
