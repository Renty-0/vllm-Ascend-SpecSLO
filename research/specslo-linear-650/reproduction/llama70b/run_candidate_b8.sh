#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo 'usage: run_candidate_b8.sh UNIQUE_TAG' >&2
  exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
repro="$repo/research/specslo-linear-650/reproduction/llama70b"
[[ -f "$repro/baseline-v021-llama70b-b8-three-run-mean.json" ]] || {
  echo 'The b8 three-run baseline must be frozen before running SpecSLO' >&2
  exit 2
}
export SPECSLO_RESULT_ROOT=${SPECSLO_RESULT_ROOT:-$repo/research/specslo-linear-650/results/llama-b8}
export SPECSLO_VISIBLE_DEVICES=${SPECSLO_VISIBLE_DEVICES:-0,1,3,7}
export SPECSLO_BATCH_SIZE=8
export SPECSLO_MC2_MODE=off SPECSLO_ABLATION_MODE=auto
export SPECSLO_DRAFT_MODEL=/data/shared_upload/models/Llama-3.2-1B-Instruct
export SPECSLO_TARGET_MODEL=/data/shared_upload/models/Meta-Llama-3.1-70B-Instruct
export SPECSLO_MAX_ACLGRAPH_ENTRIES=32 SPECSLO_NUM_KVCACHE_BLOCKS=640
export SPECSLO_MAX_TARGET_BATCH=8 SPECSLO_ONLINE_TARGET_MAX_BATCH=0
export SPECSLO_TARGET_FALLBACK_MAX_BATCH=0
export SPECSLO_TARGET_NZ_MODE=default
export SPECSLO_LOOSE_ADMISSION_TIGHT_GATE=0 SPECSLO_LOOSE_ADMISSION_NORMAL_GATE=0
export SPECSLO_ADMISSION_KV_GUARD_PAGES=639
export SPECSLO_NORMAL_ACTIVE_CAP=2 SPECSLO_NORMAL_ACTIVE_HARD_CAP=2
export SPECSLO_TIGHT_ACTIVE_CAP=2 SPECSLO_EAGER_CLASS_FLOOR_BIAS=0.1
export SPECSLO_GAMMA=4 SPECSLO_MIN_GAMMA=4 SPECSLO_VERIFICATION_BUDGET=128
export SPECSLO_TARGET_SLO_FIRST=1 SPECSLO_HCCL_CONNECT_TIMEOUT=900
export SPECSLO_PROMPT_TOKENIZER_MODEL=target
export SPECSLO_WORKER_TIMEOUT_SECONDS=${SPECSLO_WORKER_TIMEOUT_SECONDS:-7200}
export SPECSLO_RUN_TIMEOUT_SECONDS=${SPECSLO_RUN_TIMEOUT_SECONDS:-14400}
export SPECSLO_PRODUCTION_GATE_SCRIPT="$repro/gate.py"

exec bash "$repo/research/specslo-linear-650/run.sh" "$1" 0.4
