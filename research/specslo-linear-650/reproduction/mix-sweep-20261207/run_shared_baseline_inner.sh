#!/usr/bin/env bash
set -euo pipefail
umask 077

model=${1:?}
batch=${2:?}
tag=${3:?}
repro=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "$model" in
  qwen)
    target_model=/root/data/shared-models/Qwen3-32B
    mc2=1
    ;;
  llama)
    target_model=/data/shared_upload/models/Meta-Llama-3.1-70B-Instruct
    mc2=0
    ;;
  *) exit 2 ;;
esac
run="$repro/results/baseline/$model/runs/official-v021-${model}-b${batch}-${tag}"
[[ ! -e $run ]]
mkdir -p "$run"
cd /root

export VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE=$mc2 VLLM_ASCEND_ENABLE_FUSED_MC2=0
export VLLM_ASCEND_ENABLE_NZ=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT="$run/compile-cache"
export TASK_QUEUE_ENABLE=1 HCCL_DETERMINISTIC=true HCCL_CONNECT_TIMEOUT=900
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256
unset HCCL_OP_EXPANSION_MODE ASCEND_CUSTOM_OPP_PATH VLLM_ASCEND_ACLGRAPH_BENCHMARK_JSONL

npu-smi info > "$run/npu-before.txt"
graph_metrics_args=()
if [[ ${SPECSLO_BASELINE_CUDAGRAPH_METRICS:-1} == 1 ]]; then
  graph_metrics_args=(--cudagraph-metrics)
fi
python -B - "$run" "$batch" "$target_model" <<'PY'
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import vllm
import vllm_ascend

run, batch, model = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
root = Path('/root/SpecSLO/official-v021-baseline-20261019')
benchmark_entrypoint = Path('/root/SpecSLO/official-v021-baseline-20261112/harness/examples/benchmark_nano_pearl_target_only.py')
repro = Path('/root/SpecSLO/specslo-linear-650-publish/research/specslo-linear-650/reproduction/mix-sweep-20261207')
git = lambda path: subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
tracked_changes = any(subprocess.check_output(
    ['git', '-C', str(root / name), 'status', '--porcelain', '--untracked-files=no'],
    text=True).strip() for name in ('vllm', 'vllm-ascend'))
data = dict(created_unix=time.time(), batch_size=batch, python=sys.version,
            packages={n: importlib.metadata.version(n) for n in
                      ['torch', 'torch-npu', 'vllm', 'vllm-ascend', 'transformers', 'triton-ascend']},
            ascend_commit=git(root / 'vllm-ascend'), vllm_commit=git(root / 'vllm'),
            vllm_source=vllm.__file__, vllm_ascend_source=vllm_ascend.__file__,
            physical_devices=[int(x) for x in os.environ['SPECSLO_VISIBLE_DEVICES'].split(',')],
            model=model, request_manifest=os.environ['SPECSLO_REQUEST_MANIFEST'],
            benchmark_entrypoint=str(benchmark_entrypoint),
            benchmark_entrypoint_sha256=hashlib.sha256(benchmark_entrypoint.read_bytes()).hexdigest(),
            launcher_sha256={name: hashlib.sha256((repro / name).read_bytes()).hexdigest()
                             for name in ('run_shared_baseline.sh', 'run_shared_baseline_inner.sh')},
            safetensors_load_strategy='eager',
            baseline_cudagraph_metrics=os.environ.get('SPECSLO_BASELINE_CUDAGRAPH_METRICS', '1') == '1',
            environment={k: os.environ.get(k) for k in
                         ['ASCEND_RT_VISIBLE_DEVICES', 'PYTHONPATH', 'LD_LIBRARY_PATH',
                          'VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE', 'VLLM_ASCEND_ENABLE_FUSED_MC2',
                          'VLLM_ASCEND_ENABLE_NZ', 'HCCL_OP_EXPANSION_MODE', 'TASK_QUEUE_ENABLE',
                          'HCCL_DETERMINISTIC', 'HCCL_CONNECT_TIMEOUT', 'VLLM_CACHE_ROOT']},
            inference_source_modified=tracked_changes)
assert data['ascend_commit'] == '80610e4438dba05011b05f89fc45d91e96992671'
assert data['vllm_commit'] == 'ad7125a431e176d4161099480a66f0169609a690'
assert not tracked_changes, 'Native inference source has tracked modifications'
(run / 'launch-environment.json').write_text(json.dumps(data, indent=2) + '\n')
PY

exec timeout --signal=TERM --kill-after=30 1800 python -B -u \
  /root/SpecSLO/official-v021-baseline-20261112/harness/examples/benchmark_nano_pearl_target_only.py \
  --model "$target_model" --tensor-parallel-size 4 --dtype bfloat16 \
  --safetensors-load-strategy eager \
  --max-model-len 4096 --max-num-seqs "$batch" --gpu-memory-utilization 0.8 \
  --max-num-batched-tokens 640 --max-cudagraph-capture-size 640 \
  --cudagraph-capture-sizes 1,2,4,8,16,24,32,40,48,56,64,128,192,256,320,384,448,512,640 \
  --cudagraph-copy-inputs --batch-sizes "$batch" --num-prompts 463 --max-tokens 256 \
  "${graph_metrics_args[@]}" \
  --warmup-prompts "$batch" --warmup-max-tokens 256 --warmup-runs 1 \
  --request-manifest "$SPECSLO_REQUEST_MANIFEST" \
  --online-arrivals --prefill-coalesce-min-requests 1 --prefill-coalesce-max-wait-ms 0 \
  --output-json "$run/result.json" > "$run/run.log" 2>&1
