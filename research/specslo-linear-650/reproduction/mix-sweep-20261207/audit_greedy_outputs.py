"""Compare request-aligned greedy token IDs to native runs and native repeatability."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median


def read(path):
    doc = json.loads(path.read_bytes())
    (row,) = doc["results"]
    request_ids = [m["request_id"] for m in row["slo"]["request_metrics"]]
    tokens = row["output_token_ids"]
    assert len(request_ids) == len(tokens) == len(set(request_ids))
    assert all(
        len(seq) == limit and limit > 0 for seq, limit in zip(tokens, row["request_output_token_limits"], strict=True)
    )
    identity = (
        doc.get("target_model", doc.get("model")),
        doc["request_manifest_sha256"],
        row["prompt_token_ids_sha256"],
        row["batch_size"],
        request_ids,
        row["request_output_token_limits"],
    )
    return identity, tokens


def compare(left, right):
    prefixes = [
        next((i for i, (a, b) in enumerate(zip(u, v, strict=True)) if a != b), len(u))
        for u, v in zip(left, right, strict=True)
    ]
    return {
        "requests": len(prefixes),
        "first_token_matches": sum(n > 0 for n in prefixes),
        "median_common_prefix_tokens": median(prefixes),
        "all_tokens_match": sum(n == len(u) for n, u in zip(prefixes, left, strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, nargs=3, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [*args.native, args.candidate]
    data = [read(p) for p in paths]
    assert all(d[0] == data[0][0] for d in data)
    pairs = [
        {
            "left": str(paths[a]),
            "right": str(paths[b]),
            "type": "candidate/native" if b == 3 else "native/native",
            **compare(data[a][1], data[b][1]),
        }
        for a, b in combinations(range(4), 2)
    ]
    args.output.write_text(json.dumps(pairs, indent=2) + "\n")
    for pair in pairs:
        print(pair["type"], pair["first_token_matches"], pair["median_common_prefix_tokens"], pair["all_tokens_match"])
