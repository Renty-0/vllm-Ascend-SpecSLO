"""Run paired four-dataset Goodput trials, one model at a time on four NPUs."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
NATIVE = LIVE = WORK.parent / "mix-sweep-20261207"
DEVICES = os.environ.get("SPECSLO_VISIBLE_DEVICES", "2,3,5,7")


def read(path):
    return json.loads(path.read_bytes())


def audit(script, *args, allow_miss=False):
    proc = subprocess.run([sys.executable, "-B", NATIVE / script, *map(str, args)], cwd=WORK)
    if not (allow_miss and proc.returncode == 1):
        proc.check_returncode()
    return proc.returncode


def options(model, batch, profile):
    conf = dict(GAMMA=4, MIN_GAMMA=4, VERIFICATION_BUDGET=128, MAX_TARGET_BATCH=min(32, batch))
    if model == "llama":
        cap = min(8, max(2, batch // 4))
        conf.update(
            MAX_TARGET_BATCH=min(16, batch),
            NORMAL_ACTIVE_CAP=cap,
            NORMAL_ACTIVE_HARD_CAP=cap,
            TIGHT_ACTIVE_CAP=cap,
            LOOSE_ADMISSION_TIGHT_GATE=0,
            LOOSE_ADMISSION_NORMAL_GATE=0,
            TARGET_FALLBACK_MAX_BATCH=0 if batch <= 16 else 4,
        )
    if batch <= 16:
        conf.update(WORKER_TIMEOUT_SECONDS=7200, RUN_TIMEOUT_SECONDS=14400)
    if profile != "r35":
        raise ValueError(profile)
    return conf


def compare(model, batch, label, profile):
    manifest = WORK / f"{label}.jsonl"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == read(manifest.with_suffix(".meta.json"))["sha256"]
    if label == "tight60-mt46":
        raise ValueError("Use reproduce.sh with a new label to preserve the archived measurements")
    stem = f"{model}-b{batch}-{label}"
    frozen = WORK / f"{stem}-frozen.json"
    if not frozen.exists():
        subprocess.run(["bash", WORK / "baseline.sh", model, str(batch), label], cwd=WORK, check=True)
    base = read(frozen)
    assert base["contract"]["physical_devices"] == [int(i) for i in DEVICES.split(",")]
    assert base["contract"]["manifest_sha256"] == read(manifest.with_suffix(".meta.json"))["sha256"]
    files = [r["path"] for r in base["runs"]]
    tag = f"{stem}-20261217-{profile}"
    mode = "on" if model == "qwen" else "off"
    result = LIVE / "results" / model / "runs" / f"candidate-{mode}-{tag}" / "result.json"
    out = WORK / f"{tag}-audit.json"
    env = os.environ | {
        "SPECSLO_REQUEST_MANIFEST": str(manifest),
        "SPECSLO_BATCH_SIZE": str(batch),
        "SPECSLO_VISIBLE_DEVICES": DEVICES,
    }
    conf = options(model, batch, profile)
    env.update({"SPECSLO_" + k: str(v) for k, v in conf.items()})
    if not result.is_file():
        print(f"Starting {tag}, frozen native mean {base['baseline_goodput_mean']:.5f}", flush=True)
        share = label.split("-")[0].removeprefix("tight")
        subprocess.run(["bash", LIVE / f"run_{model}_candidate.sh", share, tag], cwd=LIVE, env=env, check=True)
    assert read(result.with_name("mechanism-gate.json"))["status"] == "pass"
    audit("audit_greedy_outputs.py", "--native", *files, "--candidate", result, "--output", WORK / f"{tag}-greedy.json")
    small_qwen = model == "qwen" and batch in (8, 16) and all(r["attained"] == 463 for r in base["runs"])
    code = audit(
        "audit_three_run_baseline.py",
        "--manifest",
        manifest,
        "--batch",
        batch,
        "--candidate",
        result,
        "--baseline",
        *files,
        "--frozen",
        frozen,
        "--min-ratio",
        1.5,
        *(["--saturated-slo-exception"] if small_qwen else []),
        "--output",
        out,
        allow_miss=True,
    )
    report = read(out)
    assert (code == 0) == (report["status"] == "pass")
    assert report["candidate"]["path"] == str(result)
    print(
        tag, report["status"], report["candidate_to_mean_ratio"], report["candidate"]["attained_by_class"], flush=True
    )
    return report


def pair(batch, label, profiles):
    reports = {m: compare(m, batch, label, profiles[m]) for m in ("qwen", "llama")}
    proof = WORK / f"pair-b{batch}-{label}-{profiles['qwen']}-{profiles['llama']}.json"
    audit(
        "audit_cross_model.py",
        "--manifest",
        WORK / f"{label}.jsonl",
        "--batch",
        batch,
        "--qwen",
        reports["qwen"]["candidate"]["path"],
        "--llama",
        reports["llama"]["candidate"]["path"],
        "--output",
        proof,
    )
    if not all(rep["status"] == "pass" for rep in reports.values()):
        raise SystemExit(f"Needs further optimization: b{batch}, {label}")
    print(f"Verified both models for b{batch}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--batch", type=int, choices=(32, 64, 16, 8), default=32)
    parser.add_argument("--model", choices=("qwen", "llama", "both"), default="both")
    parser.add_argument("--qwen", default="r35")
    parser.add_argument("--llama", default="r35")
    args = parser.parse_args()
    profiles = {"qwen": args.qwen, "llama": args.llama}
    if args.model == "both":
        pair(args.batch, args.label, profiles)
    else:
        result = compare(args.model, args.batch, args.label, profiles[args.model])
        sys.exit(0 if result["status"] == "pass" else 1)
