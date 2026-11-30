#!/usr/bin/env python3
"""Compare one complete SpecSLO run with a prespecified three-run baseline mean."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()

    frozen = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    gate_path = args.candidate.with_name("mechanism-gate.json")
    gate = json.loads(gate_path.read_text())
    contract_file = args.candidate.with_name("contract.env")
    settings = dict(
        line.split("=", 1)
        for line in contract_file.read_text().splitlines()
        if "=" in line
    )
    contract = frozen["contract"]
    rows = candidate.get("results", [])
    row = rows[0] if len(rows) == 1 else {}
    paper = row.get("slo", {}).get("paper", {})
    errors: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    require(len(frozen.get("runs", [])) == 3, "Baseline is not three-run mean")
    for baseline_run in frozen.get("runs", []):
        path = Path(baseline_run["result_path"])
        require(path.is_file() and sha256(path) == baseline_run["result_sha256"],
                f"Baseline run changed: {path}")
    require(gate.get("status") == "pass" and gate.get("result_sha256") == sha256(args.candidate),
            "Mechanism gate failed or refers to another result")
    require(contract.get("physical_devices") == [int(x) for x in settings["visible_devices"].split(",")],
            "Baseline and SpecSLO used different physical devices")
    require(row.get("batch_size") == contract.get("max_num_seqs"), "Batch differs")
    require(candidate.get("request_manifest_sha256") == contract.get("request_manifest_sha256"),
            "Request manifest differs")
    require(row.get("prompt_token_ids_sha256") == contract.get("prompt_token_ids_sha256"),
            "Prompt tokens differ")
    require(candidate.get("online_arrivals") is True, "Online arrivals disabled")
    require(candidate.get("spec_rhythm_ablation_mode") == "auto", "Dual batch mode disabled")
    require(candidate.get("draft_tensor_parallel_size") == 1 and
            candidate.get("target_tensor_parallel_size") == 3, "Expected TP1+TP3")
    require(candidate.get("enable_mc2") is False, "MC2 setting differs")
    require(row.get("num_prompts") == contract.get("num_prompts") == 463, "Request count differs")
    require(row.get("output_tokens") == contract.get("output_tokens") == 118528,
            "Output work differs")
    require(paper.get("missing_timing_requests") == 0, "Missing TPOT measurement")
    require(row.get("graph_qualification_fixed_point") is True, "Graph did not reach fixed point")

    baseline_goodput = float(frozen["baseline_goodput_mean_tokens_per_second"])
    if len(frozen.get("runs", [])) == 3:
        measured_mean = mean(run["goodput_tokens_per_second"] for run in frozen["runs"])
        require(math.isclose(baseline_goodput, measured_mean, rel_tol=1e-12),
                "Frozen mean differs from its three runs")
    require(math.isclose(frozen["specslo_1_5x_goodput_threshold_tokens_per_second"],
                         1.5 * baseline_goodput, rel_tol=1e-12),
            "Frozen threshold is not 1.5x its mean")
    goodput = float(paper.get("goodput_tokens_per_e2e_second") or 0)
    ratio = goodput / baseline_goodput if baseline_goodput > 0 else math.nan
    require(math.isfinite(ratio) and ratio >= 1.5, "Goodput is below 1.5x baseline")
    report = {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "batch": row.get("batch_size"),
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_goodput_mean": baseline_goodput,
        "candidate": str(args.candidate),
        "candidate_sha256": sha256(args.candidate),
        "candidate_goodput": goodput,
        "candidate_raw": row.get("e2e_throughput_tokens_per_second"),
        "goodput_ratio": ratio,
        "attained_requests": paper.get("attained_requests"),
        "attained_by_class": {
            name: paper.get("by_class", {}).get(name, {}).get("attained_requests")
            for name in ("tight", "normal", "loose")
        },
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
