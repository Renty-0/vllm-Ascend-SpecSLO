"""Reject incompatible fixed-window gamma/manifest/B before loading a model."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def check(
    manifest: Path,
    gamma: int,
    min_gamma: int,
    budget: int,
    target_batch: int,
    batch: int,
    tight_home_fraction: float,
) -> None:
    if not manifest.is_file():
        raise ValueError(f"missing request manifest: {manifest}")
    if not (1 <= min_gamma <= gamma <= 8):
        raise ValueError("invalid gamma or min_gamma")
    if budget < 0 or target_batch <= 0 or batch <= 1:
        raise ValueError("invalid verification budget, target batch, or global batch")
    if not math.isfinite(tight_home_fraction) or not 0 < tight_home_fraction < 1:
        raise ValueError("tight home fraction must be in (0, 1)")
    if gamma != min_gamma:
        return
    home0 = min(batch - 1, max(1, math.ceil(batch * tight_home_fraction)))
    home1 = batch - home0
    minimum_budget = max(target_batch, home0, home1) * gamma
    if budget and (budget % gamma or budget < minimum_budget):
        raise ValueError(
            f"fixed gamma={gamma} requires B divisible by gamma and B >= "
            f"gamma*max(target batch, home capacities)={minimum_budget}; got B={budget}"
        )
    for number, line in enumerate(manifest.read_text().splitlines(), start=1):
        if not line:
            continue
        row = json.loads(line)
        limit = row.get("per_request_gamma")
        if limit is not None and int(limit) < gamma:
            raise ValueError(f"manifest row {number} limits gamma to {limit}, below fixed gamma={gamma}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("gamma", type=int)
    parser.add_argument("min_gamma", type=int)
    parser.add_argument("budget", type=int)
    parser.add_argument("target_batch", type=int)
    parser.add_argument("batch", type=int)
    parser.add_argument("tight_home_fraction", type=float)
    args = parser.parse_args()
    check(
        args.manifest,
        args.gamma,
        args.min_gamma,
        args.budget,
        args.target_batch,
        args.batch,
        args.tight_home_fraction,
    )
    print("fixed-window preflight: pass")


if __name__ == "__main__":
    main()
