"""Summarize native vLLM's per-iteration CUDAGraph runtime-mode log.

NONE rows may include ordinary prefill, so this report never labels them as
decode fallbacks without a phase-aware trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import regex as re

ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|$")


def summarize(log: Path, batch: int) -> dict:
    raw = log.read_bytes()
    rows = []
    in_table = False
    for line in raw.decode(errors="replace").splitlines():
        if "**CUDAGraph Stats:**" in line:
            in_table = True
            continue
        if not in_table:
            continue
        # vLLM prefixes every line of a multi-line metrics table with its
        # ordinary INFO logger header, including the data rows.
        table_start = line.find("|")
        match = ROW.match(line[table_start:]) if table_start >= 0 else None
        if match:
            unpadded, padded, paddings, mode, count = match.groups()
            rows.append(
                {
                    "unpadded_tokens": int(unpadded),
                    "padded_tokens": int(padded),
                    "paddings": int(paddings),
                    "mode": mode.strip(),
                    "count": int(count),
                }
            )
    if not rows:
        raise ValueError(f"No CUDAGraph Stats rows in {log}; run with --cudagraph-metrics")
    counts = Counter()
    possible_decode_none = 0
    for row in rows:
        counts[row["mode"]] += row["count"]
        if row["mode"].endswith("NONE") and row["unpadded_tokens"] <= batch:
            possible_decode_none += row["count"]
    return {
        "log": str(log),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "batch": batch,
        "observed_iterations": sum(counts.values()),
        "runtime_mode_counts": dict(counts),
        "none_at_or_below_batch": possible_decode_none,
        "decode_fallback_verified_zero": not any(mode.endswith("NONE") for mode in counts),
        "note": "NONE can be normal prefill; count alone cannot prove a decode fallback.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.log, args.batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
