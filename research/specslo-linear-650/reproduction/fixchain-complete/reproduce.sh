#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
label="tight60-mt46-repeat-${1:-$(date -u +%Y%m%dT%H%M%S)}"
[[ $label =~ ^[A-Za-z0-9._-]+$ ]] || exit 2
python -B verify_results.py
for ext in jsonl meta.json; do
    if [[ -e "$label.$ext" ]]; then
        cmp "tight60-mt46.$ext" "$label.$ext"
    else
        cp "tight60-mt46.$ext" "$label.$ext"
    fi
done
for batch in 32 64 16 8; do
    python -Bu compare.py --label "$label" --batch "$batch"
done
