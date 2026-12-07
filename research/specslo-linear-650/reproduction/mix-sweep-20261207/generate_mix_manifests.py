"""Derive matched SLO-mix workloads from the existing 463-request trace.

Keep the original Poisson arrival offsets and the original three dataset pools.
For each tight share, assign classes to arrival slots using a fixed seed and
draw requests from the corresponding original class pool. If a pool is shorter
than its new quota, cycle through a shuffled copy of that pool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


DEFAULT_SOURCE = Path(
    "/root/data/specslo-workloads/eurosys27-rps4-seed0-author-slo40-50-150/"
    "rps4.0_mix0.6_0.2_0.2_seed0.jsonl"
)
THRESHOLDS = {"tight": 40.0, "normal": 50.0, "loose": 150.0}


def generate(source: Path, destination: Path, tight_percent: int, seed: int) -> dict:
    original = [json.loads(line) for line in source.read_text().splitlines() if line]
    assert len(original) == 463
    arrivals = [row["arrival_offset_sec"] for row in original]
    assert arrivals == sorted(arrivals)
    pools = {name: [row for row in original if row["slo_class"] == name] for name in THRESHOLDS}
    assert all(pools.values())
    tight = round(len(original) * tight_percent / 100)
    normal = (len(original) - tight) // 2
    loose = len(original) - tight - normal
    quotas = {"tight": tight, "normal": normal, "loose": loose}
    classes = [name for name, count in quotas.items() for _ in range(count)]
    rng = random.Random(seed)
    rng.shuffle(classes)
    draws = {}
    for name, pool in pools.items():
        shuffled = pool.copy()
        rng.shuffle(shuffled)
        draws[name] = [shuffled[i % len(shuffled)] for i in range(quotas[name])]
    consumed = Counter()
    output = []
    for index, (arrival, name) in enumerate(zip(arrivals, classes, strict=True)):
        row = draws[name][consumed[name]].copy()
        consumed[name] += 1
        row["request_id"] = f"rps4p0-mix{tight_percent}-seed{seed}-{index:06d}"
        row["arrival_offset_sec"] = arrival
        row["slo_class"] = name
        row["slo_tpot_ms"] = THRESHOLDS[name]
        output.append(row)
    assert consumed == quotas
    assert all(row["max_tokens"] == 256 and row["per_request_gamma"] == 4 for row in output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as stream:
        for row in output:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return {"tight_percent": tight_percent, "counts": quotas, "sha256": digest,
            "manifest": str(destination), "source": str(source), "seed": seed,
            "arrival_offsets_unchanged": True, "dataset_class_mapping_preserved": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "manifests")
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    reports = [generate(args.source, args.output_dir / f"mix-tight-{share}.jsonl", share, args.seed)
               for share in (40, 50, 60, 70)]
    (args.output_dir / "provenance.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports, indent=2))
