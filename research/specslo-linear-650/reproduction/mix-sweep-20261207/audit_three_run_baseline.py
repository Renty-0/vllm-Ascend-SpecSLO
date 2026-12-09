"""Compare one candidate with the frozen arithmetic mean of three native runs."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from audit_pair import inspect


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, nargs=3)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--min-ratio", type=float, default=1.4)
    parser.add_argument("--saturated-slo-exception", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baselines = [inspect(path, args.manifest, "baseline", args.batch) for path in args.baseline]
    candidate = inspect(args.candidate, args.manifest, "spec", args.batch)
    assert len({entry["sha256"] for entry in baselines}) == 3, "baseline runs must be distinct"
    assert all(entry["prompt_token_ids_sha256"] == candidate["prompt_token_ids_sha256"] for entry in baselines)
    candidate_document = json.loads(args.candidate.read_text())
    candidate_timing_scope = candidate_document["results"][0]["e2e_timing_scope"]
    contract = dict(
        line.split("=", 1) for line in (args.candidate.parent / "contract.env").read_text().splitlines() if "=" in line
    )
    candidate_devices = [int(value) for value in contract["visible_devices"].split(",")]
    baseline_environments = [
        json.loads((path.parent / "launch-environment.json").read_text()) for path in args.baseline
    ]
    for path, environment in zip(args.baseline, baseline_environments, strict=True):
        assert environment["ascend_commit"] == "80610e4438dba05011b05f89fc45d91e96992671", path
        assert environment["vllm_commit"] == "ad7125a431e176d4161099480a66f0169609a690", path
        assert environment["physical_devices"] == candidate_devices, (path, "different physical NPU set")
        assert environment["batch_size"] == args.batch
        assert json.loads(path.read_text())["model"] == candidate_document["target_model"]
        assert json.loads(path.read_text())["results"][0]["e2e_timing_scope"] == candidate_timing_scope
        assert (environment["environment"]["VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE"] == "1") == candidate_document[
            "enable_mc2"
        ]
        assert environment["inference_source_modified"] is False
    mean = statistics.mean(entry["goodput"] for entry in baselines)
    frozen = json.loads(args.frozen.read_text())
    assert frozen["batch"] == args.batch
    assert frozen["contract"]["manifest_sha256"] == candidate["manifest_sha256"]
    assert [entry["sha256"] for entry in frozen["runs"]] == [entry["sha256"] for entry in baselines]
    assert frozen["baseline_goodput_mean"] == mean
    assert frozen["contract"]["physical_devices"] == candidate_devices
    assert frozen["baseline_decode_graph_fallback_verified_zero"] is True
    assert len(frozen["graph_audits"]) == 3
    ratio = candidate["goodput"] / mean
    if args.saturated_slo_exception:
        assert frozen["model"] == "qwen" and args.batch in (8, 16)
        passed = candidate["attained"] == 463 and candidate["goodput"] > mean
    else:
        passed = ratio >= args.min_ratio
    report = {
        "status": "pass" if passed else "fail",
        "batch": args.batch,
        "manifest_sha256": candidate["manifest_sha256"],
        "baseline_goodput_mean": mean,
        "frozen_baseline": str(args.frozen),
        "candidate_to_mean_ratio": ratio,
        "min_ratio": args.min_ratio,
        "saturated_slo_exception": args.saturated_slo_exception,
        "baselines": baselines,
        "candidate": candidate,
        "baseline_ascend_commit": baseline_environments[0]["ascend_commit"],
        "baseline_vllm_commit": baseline_environments[0]["vllm_commit"],
        "physical_devices": candidate_devices,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "mean": mean, "candidate": candidate["goodput"], "ratio": ratio}))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
