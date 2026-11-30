#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! $1 =~ ^(64|32|16|8)$ || ! $2 =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo 'usage: run_final_candidate.sh <64|32|16|8> UNIQUE_TAG' >&2
  exit 2
fi

batch=$1
tag=$2
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
repro="$repo/research/specslo-linear-650/reproduction/llama70b"

export SPECSLO_VISIBLE_DEVICES=${SPECSLO_VISIBLE_DEVICES:-0,1,3,7}
export SPECSLO_RESULT_ROOT=${SPECSLO_RESULT_ROOT:-$repo/research/specslo-linear-650/results/llama-final-retest}
export SPECSLO_FROZEN_BASELINE_FILE="$repro/baseline-v021-llama70b-b${batch}-final-20261130-three-run-mean.json"
export SPECSLO_PRODUCTION_GATE_SCRIPT="$repro/gate.py"

[[ -s "$SPECSLO_FROZEN_BASELINE_FILE" ]] || {
  echo "Missing frozen final b${batch} baseline: $SPECSLO_FROZEN_BASELINE_FILE" >&2
  exit 2
}
python - "$SPECSLO_FROZEN_BASELINE_FILE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

frozen = json.loads(Path(sys.argv[1]).read_text())
assert len(frozen["runs"]) == 3, "Expected three frozen baseline runs"
for run in frozen["runs"]:
    result = Path(run["result_path"])
    assert result.is_file(), f"Missing baseline result: {result}"
    assert hashlib.sha256(result.read_bytes()).hexdigest() == run["result_sha256"], (
        f"Baseline result hash changed: {result}"
    )
PY

if [[ $batch == 64 ]]; then
  runner="$repro/run_candidate.sh"
else
  runner="$repro/run_candidate_b${batch}.sh"
fi

bash "$runner" "$tag"
run_dir="$SPECSLO_RESULT_ROOT/runs/candidate-off-$tag"
python -B "$repro/final_compare.py" \
  "$SPECSLO_FROZEN_BASELINE_FILE" \
  "$run_dir/result.json" \
  "$run_dir/final-compare.json"
