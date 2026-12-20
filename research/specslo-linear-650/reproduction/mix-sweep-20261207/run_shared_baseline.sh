#!/usr/bin/env bash
set -euo pipefail

model=${1:?usage: run_shared_baseline.sh qwen|llama BATCH TAG}
batch=${2:?usage: run_shared_baseline.sh qwen|llama BATCH TAG}
tag=${3:?usage: run_shared_baseline.sh qwen|llama BATCH TAG}
[[ $model == qwen || $model == llama ]] || exit 2
[[ $batch == 8 || $batch == 16 || $batch == 32 || $batch == 64 ]] || exit 2
[[ $tag =~ ^[A-Za-z0-9._-]+$ ]] || exit 2
[[ -f ${SPECSLO_REQUEST_MANIFEST:-} ]] || { echo 'SPECSLO_REQUEST_MANIFEST must name the exact workload' >&2; exit 2; }

repro=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SPECSLO_DEVICE_MAP_SCRIPT="$repro/../../scripts/map_current.py"
export SPECSLO_VISIBLE_DEVICES=${SPECSLO_VISIBLE_DEVICES:-1,2,6,7}
exec bash /root/SpecSLO/budget-calibration-20261015/serial-v1/runtime.sh \
  --environment-only /bin/bash -c '
set -euo pipefail
export PYTHONPATH=/root/SpecSLO/official-v021-baseline-20261112/harness:/root/SpecSLO/official-v021-baseline-20261019/python-v2:/root/SpecSLO/official-v021-baseline-20261019/python:/root/SpecSLO/official-v021-baseline-20261019/vllm-ascend:/root/SpecSLO/official-v021-baseline-20261019/vllm:/root/data/specslo-cann-runtime/cann-9.0.0/python/site-packages
export ASCEND_RT_VISIBLE_DEVICES=$(python -B "$SPECSLO_DEVICE_MAP_SCRIPT" "$SPECSLO_VISIBLE_DEVICES")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0
exec "$@"
' baseline-env bash "$repro/run_shared_baseline_inner.sh" "$model" "$batch" "$tag"
