#!/usr/bin/env bash
set -euo pipefail
model=${1:?}
batch=${2:?}
label=${3:?}
here=$(cd "$(dirname "$0")" && pwd)
suite=$(cd "$here/../mix-sweep-20261207" && pwd)
export SPECSLO_VISIBLE_DEVICES=${SPECSLO_VISIBLE_DEVICES:-2,3,5,7}
export SPECSLO_REQUEST_MANIFEST="$here/$label.jsonl"
directory="$suite/results/baseline/$model/runs"
results=()
for number in 1 2 3; do
    tag="$label-20261217-r$number"
    path="$directory/official-v021-$model-b$batch-$tag"
    if [[ ! -s "$path/result.json" ]]; then
        echo "$(date -u) starting $model b$batch $tag"
        bash "$suite/run_shared_baseline.sh" "$model" "$batch" "$tag"
    fi
    python -B "$suite/audit_baseline_graph_log.py" --log "$path/run.log" --batch "$batch" --output "$path/graph-audit.json"
    results+=("$path/result.json")
done
python -B "$suite/freeze_mix_baseline.py" --model "$model" --batch "$batch" --manifest "$SPECSLO_REQUEST_MANIFEST" --baseline "${results[@]}" --output "$here/$model-b$batch-$label-frozen.json"
