"""Freeze three matched native vLLM-Ascend runs before evaluating a candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from audit_pair import inspect


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen", "llama"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, nargs=3, required=True)
    parser.add_argument("--batch", type=int, choices=(8, 16, 32, 64), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runs = [inspect(path, args.manifest, "baseline", args.batch) for path in args.baseline]
    assert len({run["sha256"] for run in runs}) == 3, "expected three independent result files"
    expected_mc2 = "1" if args.model == "qwen" else "0"
    expected_name = "Qwen3-32B" if args.model == "qwen" else "Llama-3.1-70B"
    contracts = []
    graph_audits = []
    for path in args.baseline:
        document = json.loads(path.read_text())
        launch = json.loads((path.parent / "launch-environment.json").read_text())
        graph_path = path.parent / "graph-audit.json"
        assert graph_path.is_file(), (path, "missing CUDAGraph runtime audit")
        graph = json.loads(graph_path.read_text())
        log_hash = hashlib.sha256((path.parent / "run.log").read_bytes()).hexdigest()
        assert graph["log_sha256"] == log_hash, (path, "stale graph audit")
        assert graph["batch"] == args.batch
        assert graph["observed_iterations"] > 0
        assert graph["decode_fallback_verified_zero"] is True, (path, "graph NONE mode observed")
        assert graph["none_at_or_below_batch"] == 0
        assert set(graph["runtime_mode_counts"]) <= {"FULL", "PIECEWISE"}
        graph_audits.append(
            {
                "path": str(graph_path),
                "log_sha256": log_hash,
                "observed_iterations": graph["observed_iterations"],
                "runtime_mode_counts": graph["runtime_mode_counts"],
            }
        )
        contract = {
            "model": document["model"],
            "tensor_parallel_size": document["tensor_parallel_size"],
            "max_num_seqs": document["max_num_seqs"],
            "manifest_sha256": document["request_manifest_sha256"],
            "prompt_token_ids_sha256": document["results"][0]["prompt_token_ids_sha256"],
            "ascend_commit": launch["ascend_commit"],
            "vllm_commit": launch["vllm_commit"],
            "physical_devices": launch["physical_devices"],
            "benchmark_entrypoint": launch.get("benchmark_entrypoint"),
            "benchmark_entrypoint_sha256": launch.get("benchmark_entrypoint_sha256"),
            "launcher_sha256": launch.get("launcher_sha256"),
            "safetensors_load_strategy": launch.get("safetensors_load_strategy"),
            "baseline_cudagraph_metrics": launch.get("baseline_cudagraph_metrics"),
            "matmul_allreduce": launch["environment"]["VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE"],
            "fused_mc2": launch["environment"]["VLLM_ASCEND_ENABLE_FUSED_MC2"],
            "enforce_eager": document["enforce_eager"],
        }
        assert expected_name in contract["model"]
        assert contract["tensor_parallel_size"] == 4 and contract["max_num_seqs"] == args.batch
        assert contract["matmul_allreduce"] == expected_mc2
        assert contract["fused_mc2"] == "0" and contract["enforce_eager"] is False
        assert launch["inference_source_modified"] is False
        assert launch["baseline_cudagraph_metrics"] is True
        contracts.append(contract)
    assert contracts[0] == contracts[1] == contracts[2], "baseline configurations differ"
    assert contracts[0]["ascend_commit"] == "80610e4438dba05011b05f89fc45d91e96992671"
    assert contracts[0]["vllm_commit"] == "ad7125a431e176d4161099480a66f0169609a690"

    goodputs = [run["goodput"] for run in runs]
    payload = {
        "model": args.model,
        "batch": args.batch,
        "contract": contracts[0],
        "runs": runs,
        "graph_audits": graph_audits,
        "aggregation": "arithmetic mean of three prespecified independent native runs",
        "baseline_goodput_mean": statistics.mean(goodputs),
        "baseline_goodput_population_std": statistics.pstdev(goodputs),
        "threshold_1_4x": 1.4 * statistics.mean(goodputs),
        "threshold_1_5x": 1.5 * statistics.mean(goodputs),
        "baseline_decode_graph_fallback_verified_zero": True,
    }
    output = json.dumps(payload, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and args.output.read_text() != output:
        raise FileExistsError(f"Frozen baseline already differs: {args.output}")
    args.output.write_text(output)
    print(json.dumps({"status": "frozen", "output": str(args.output), "mean": payload["baseline_goodput_mean"]}))


if __name__ == "__main__":
    main()
