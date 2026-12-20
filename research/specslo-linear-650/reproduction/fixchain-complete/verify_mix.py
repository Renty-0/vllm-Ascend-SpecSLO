"""Re-check the workload independently of the sampler, before any comparisons."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path


def verify(path):
    meta = json.loads(path.with_suffix(".meta.json").read_text())

    def records(file, checksum):
        raw = Path(file).read_bytes()
        if sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch: {file}")
        return list(map(json.loads, raw.splitlines()))

    requests = records(path, meta["sha256"])
    original = records(
        Path(__file__).resolve().parent.parent / "mix-sweep-20261207" / "manifests" / Path(meta["source"]).name,
        meta["source_sha256"],
    )
    questions = {q["question_id"]: q for q in records(meta["mt_source"], meta["mt_sha256"])}
    categories = Counter()
    ids = set()
    assert len(requests) == 463 and len({r["request_id"] for r in requests}) == 463
    assert list(sorted(r["arrival_offset_sec"] for r in original)) == [r["arrival_offset_sec"] for r in requests]
    for a, b in zip(original, requests, strict=True):
        assert b["slo_tpot_ms"] == dict(tight=40, normal=50, loose=150)[b["slo_class"]]
        assert (b["per_request_gamma"], b["max_tokens"]) == (4, 256)
        if b["source_dataset"] != "MT-Bench.jsonl":
            assert a == b
            continue
        assert a.keys() == b.keys()
        assert {k for k in a if a[k] != b[k]} <= {"source_index", "prompt", "source_dataset"}
        assert a["slo_class"] == "normal" and a["source_dataset"] == "GSM8K.jsonl"
        i = b["source_index"]
        assert i not in ids and questions[i]["turns"][0] == b["prompt"]
        ids.add(i)
        categories[questions[i]["category"]] += 1
    assert categories == meta["mt_categories"] and max(categories.values()) - min(categories.values()) <= 1
    assert Counter(r["source_dataset"] for r in requests) == meta["datasets"]
    assert Counter(r["slo_class"] for r in requests) == meta["classes"]
    print(
        f"{path.name}: verified {len(requests)} slots, {len(ids)} MT first turns "
        f"({len(categories)} categories), last arrival {requests[-1]['arrival_offset_sec']:.3f}s"
    )
    return requests


if __name__ == "__main__":
    for file in sys.argv[1:]:
        verify(Path(file))
