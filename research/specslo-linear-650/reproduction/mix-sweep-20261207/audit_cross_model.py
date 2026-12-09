"""Verify that Qwen and Llama candidate runs used one SpecSLO code revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from audit_pair import inspect

REPO = Path(__file__).resolve().parents[3]
SHARED_SCRIPTS = (
    "research/specslo-linear-650/run.sh",
    "research/specslo-linear-650/body_candidate.sh",
)


def shared_script_hashes(run_dir: Path) -> dict[str, str]:
    """Reconstruct the shared launch scripts from the run's captured patch."""
    commit = (run_dir / "git-head.txt").read_text().strip()
    patch = (run_dir / "working-tree.patch").resolve()
    assert patch.is_file(), (run_dir, "missing working-tree snapshot")
    hashes = {}
    for relative in SHARED_SCRIPTS:
        base = subprocess.check_output(["git", "-C", str(REPO), "show", f"{commit}:{relative}"])
        with tempfile.TemporaryDirectory(prefix="specslo-script-audit-") as directory:
            path = Path(directory) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base)
            subprocess.run(
                ["git", "apply", f"--include={relative}", str(patch)],
                cwd=directory,
                check=True,
                capture_output=True,
            )
            hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def extension_hash(run_dir: Path) -> str:
    lines = (run_dir / "input.sha256").read_text().splitlines()
    matches = [line.split()[0] for line in lines if "vllm_ascend_C." in line]
    assert len(matches) == 1, (run_dir, "missing or ambiguous extension binary")
    return matches[0]


def physical_devices(run_dir: Path) -> str:
    lines = (run_dir / "contract.env").read_text().splitlines()
    matches = [line.split("=", 1)[1] for line in lines if line.startswith("visible_devices=")]
    assert len(matches) == 1
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    qwen = inspect(args.qwen, args.manifest, "spec", args.batch)
    llama = inspect(args.llama, args.manifest, "spec", args.batch)
    assert qwen["spec_code_commit"] == llama["spec_code_commit"], "SpecSLO commits differ"
    assert qwen["spec_source_hashes"] == llama["spec_source_hashes"]
    qwen_scripts = shared_script_hashes(args.qwen.parent)
    llama_scripts = shared_script_hashes(args.llama.parent)
    assert qwen_scripts == llama_scripts, "shared launch scripts differ between model runs"
    assert qwen["manifest_sha256"] == llama["manifest_sha256"]
    qwen_extension = extension_hash(args.qwen.parent)
    assert qwen_extension == extension_hash(args.llama.parent), "different compiled extension binaries"
    devices = physical_devices(args.qwen.parent)
    assert devices == physical_devices(args.llama.parent), "different physical NPU sets"
    qwen_result = json.loads(args.qwen.read_text())
    llama_result = json.loads(args.llama.read_text())
    assert "Qwen3-32B" in qwen_result["target_model"]
    assert "Llama-3.1-70B" in llama_result["target_model"]
    assert qwen_result["gamma"] > 0 and llama_result["gamma"] > 0
    for result in (qwen_result, llama_result):
        assert result["draft_mode"] == "serial_linear"
        assert result["enable_spec_rhythm"] is True
        assert result["spec_rhythm_linear_full_window"] is True
        assert result["spec_rhythm_tree_width"] == result["spec_rhythm_tree_depth"] == 1
    assert qwen_result["results"][0]["e2e_timing_scope"] == llama_result["results"][0]["e2e_timing_scope"]
    assert qwen_result["draft_tensor_parallel_size"] == llama_result["draft_tensor_parallel_size"] == 1
    assert qwen_result["target_tensor_parallel_size"] == llama_result["target_tensor_parallel_size"] == 3

    report = {
        "same_spec_code_commit": qwen["spec_code_commit"] == llama["spec_code_commit"],
        "same_production_source": True,
        "same_manifest": True,
        "qwen_code_commit": qwen["spec_code_commit"],
        "llama_code_commit": llama["spec_code_commit"],
        "spec_source_hashes": qwen["spec_source_hashes"],
        "shared_script_sha256": qwen_scripts,
        "extension_sha256": qwen_extension,
        "physical_devices": devices,
        "manifest_sha256": qwen["manifest_sha256"],
        "batch": args.batch,
        "qwen": qwen,
        "llama": llama,
        "qwen_gamma": qwen_result["gamma"],
        "llama_gamma": llama_result["gamma"],
        "shared_decode_method": "serial linear full-window speculative decoding",
        "note": "The model weights, tokenizers, MC2 qualification, and model-specific configuration may differ.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": "pass",
                "output": str(args.output),
                "same_commit": report["same_spec_code_commit"],
                "same_production_source": True,
            }
        )
    )


if __name__ == "__main__":
    main()
