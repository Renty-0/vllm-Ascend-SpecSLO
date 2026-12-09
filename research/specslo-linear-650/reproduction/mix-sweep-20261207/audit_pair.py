"""Audit matched native/SpecSLO runs on a variable tight-SLO workload."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

SOURCE_PATHS = ("vllm_ascend", "csrc", "examples/benchmark_nano_pearl_speculative.py")
EXPECTED_SOURCE = tuple(Path(__file__).with_name("shared-spec-source.sha").read_text().splitlines())


def source_hashes(commit: str) -> tuple[str, ...]:
    repo = Path(__file__).resolve().parents[4]
    output = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", *(f"{commit}:{path}" for path in SOURCE_PATHS)],
        text=True,
    )
    return tuple(output.splitlines())


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def inspect(path: Path, manifest: Path, kind: str, batch: int) -> dict:
    document = load(path)
    rows = document.get("results", [])
    assert len(rows) == 1, (path, "expected exactly one result")
    row = rows[0]
    expected = [json.loads(line) for line in manifest.read_text().splitlines() if line]
    assert len(expected) == 463
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert document["request_manifest_sha256"] == digest, (path, "manifest mismatch")
    assert row["batch_size"] == batch and row["num_prompts"] == 463
    assert row["output_tokens"] == 118528
    assert row["request_output_token_limits"] == [256] * 463
    assert len(row["output_token_ids"]) == 463
    assert all(len(tokens) == 256 for tokens in row["output_token_ids"])
    paper = row["slo"]["paper"]
    assert paper["constrained_requests"] == 463
    assert paper["missing_timing_requests"] == 0
    metrics = row["slo"]["request_metrics"]
    assert len(metrics) == 463
    attained = 0
    for target, measured in zip(expected, metrics, strict=True):
        assert measured["request_id"] == target["request_id"]
        assert float(measured["slo_tpot_ms"]) == float(target["slo_tpot_ms"])
        value = float(measured["paper_tpot_ms"])
        assert math.isfinite(value)
        attained += value <= float(target["slo_tpot_ms"])
    assert paper["attained_requests"] == attained
    assert paper["goodput_tokens"] == attained * 256
    elapsed = float(row["e2e_elapsed_seconds"])
    assert math.isclose(paper["goodput_tokens_per_e2e_second"], attained * 256 / elapsed, rel_tol=1e-8)
    if kind == "spec":
        run_dir = path.parent
        git_head = (run_dir / "git-head.txt").read_text().strip()
        assert source_hashes(git_head) == EXPECTED_SOURCE, (path, "different SpecSLO production source", git_head)
        for line in (run_dir / "git-status.txt").read_text().splitlines():
            changed_path = line[3:]
            assert not changed_path.startswith(
                ("vllm_ascend/", "csrc/", "examples/benchmark_nano_pearl_speculative.py")
            ), (path, "uncommitted production code", changed_path)
        assert document["require_no_graph_fallback"] is True
        assert row["graph_qualification_fixed_point"] is True
        assert row["aclgraph_shape_fallbacks"] == 0
        assert row["aclgraph_capacity_fallbacks"] == 0
        for worker in row["measured_worker_aclgraph_deltas"]:
            for key, value in worker.items():
                if key.startswith("aclgraph_") and any(
                    term in key for term in ("failed_captures", "fallbacks", "validation_failures")
                ):
                    assert value == 0, (key, value)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "spec_code_commit": git_head if kind == "spec" else None,
        "spec_source_hashes": EXPECTED_SOURCE if kind == "spec" else None,
        "manifest_sha256": digest,
        "prompt_token_ids_sha256": row["prompt_token_ids_sha256"],
        "batch": batch,
        "goodput": paper["goodput_tokens_per_e2e_second"],
        "raw": row.get("e2e_throughput_tokens_per_second", row.get("output_throughput_tokens_per_second")),
        "attained": attained,
        "attained_by_class": {name: data["attained_requests"] for name, data in paper["by_class"].items()},
        "counts_by_class": dict(Counter(item["slo_class"] for item in expected)),
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--min-ratio", type=float, default=1.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = inspect(args.baseline, args.manifest, "baseline", args.batch)
    candidate = inspect(args.candidate, args.manifest, "spec", args.batch)
    assert baseline["prompt_token_ids_sha256"] == candidate["prompt_token_ids_sha256"], "prompt tokenization differs"
    ratio = candidate["goodput"] / baseline["goodput"]
    report = {
        "status": "pass" if ratio >= args.min_ratio else "fail",
        "ratio": ratio,
        "min_ratio": args.min_ratio,
        "baseline": baseline,
        "candidate": candidate,
        "same_manifest": True,
        "same_prompt_token_ids": True,
        "baseline_graph_fallback_count_available": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if ratio < args.min_ratio:
        sys.exit(1)


if __name__ == "__main__":
    main()
