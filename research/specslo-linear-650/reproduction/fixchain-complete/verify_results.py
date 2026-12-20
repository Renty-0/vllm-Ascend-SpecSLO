"""Recompute all archived fixed-gamma measurements from TPOT records, offline."""

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABEL = "tight60-mt46"


def read(name):
    return json.loads((ROOT / name).read_bytes())


def verify():
    manifest = (ROOT / f"{LABEL}.jsonl").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    assert digest == read(f"{LABEL}.meta.json")["sha256"]
    data = list(map(json.loads, manifest.splitlines()))
    assert len(data) == 463 and len({r["request_id"] for r in data}) == 463
    assert all(r["per_request_gamma"] == 4 and r["max_tokens"] == 256 for r in data)
    grouped = defaultdict(list)
    with (ROOT / f"requests-{LABEL}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            grouped[row["model"], int(row["batch"]), row["run"]].append(row)
    with (ROOT / f"runs-{LABEL}.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    assert len(grouped) == len(runs) == len({r["result_sha256"] for r in runs}) == 32
    measured = {}
    for run in runs:
        key = run["model"], int(run["batch"]), run["run"]
        hits = 0
        for req, obs in zip(data, grouped[key], strict=True):
            assert req["request_id"] == obs["request_id"]
            assert req["source_dataset"] == obs["dataset"] + ".jsonl"
            assert float(obs["arrival_offset_s"]) == req["arrival_offset_sec"]
            assert int(obs["output_tokens"]) == 256 and req["slo_class"] == obs["slo_class"]
            limit = {"tight": 40, "normal": 50, "loose": 150}[obs["slo_class"]]
            assert limit == req["slo_tpot_ms"] == float(obs["limit_ms"])
            tpot = float(obs["paper_tpot_ms"])
            assert math.isfinite(tpot) and tpot >= 0
            assert (tpot <= limit) == bool(int(obs["attained"]))
            hits += int(tpot <= limit)
        assert hits == int(run["attained"])
        rate = hits * 256 / float(run["seconds"])
        assert math.isclose(rate, float(run["goodput_tps"]), rel_tol=1e-12)
        measured[key] = rate, hits, run["result_sha256"]
    for batch in (32, 64, 16, 8):
        pair = read(f"pair-b{batch}-{LABEL}-r35-r35.json")
        assert pair["same_production_source"] and pair["same_spec_code_commit"] and pair["same_manifest"]
        assert pair["qwen_gamma"] == pair["llama_gamma"] == 4
        for model in ("qwen", "llama"):
            stem = f"{model}-b{batch}-{LABEL}"
            base = read(f"{stem}-frozen.json")
            audit = read(f"{stem}-20261217-r35-audit.json")
            assert digest == audit["manifest_sha256"] == pair["manifest_sha256"] == base["contract"]["manifest_sha256"]
            assert base["baseline_decode_graph_fallback_verified_zero"] and len(base["graph_audits"]) == 3
            native = [measured[model, batch, f"native-r{i}"] for i in (1, 2, 3)]
            assert [v[2] for v in native] == [r["sha256"] for r in base["runs"]]
            mean = statistics.mean(v[0] for v in native)
            assert math.isclose(mean, base["baseline_goodput_mean"])
            gp, hits, sha = measured[model, batch, "r35"]
            assert sha == audit["candidate"]["sha256"] == pair[model]["sha256"]
            ratio = gp / mean
            assert math.isclose(ratio, audit["candidate_to_mean_ratio"])
            small = model == "qwen" and batch in (8, 16)
            assert (all(r[1] == 463 for r in native) and hits == 463 and gp > mean) if small else ratio >= 1.5
            print(f"{model} b{batch}: {gp:.2f}/{mean:.2f} = {ratio:.4f}x, {hits}/463")
    print("Verified 32 runs and 14,816 request records.")


if __name__ == "__main__":
    verify()
