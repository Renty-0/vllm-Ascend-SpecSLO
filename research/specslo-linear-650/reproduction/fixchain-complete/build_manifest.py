"""Add balanced first-turn MT-Bench prompts to existing normal slots."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SUITE = Path(__file__).resolve().parent.parent / "mix-sweep-20261207"
MT = Path("/data/shared_upload/SpecSLO/datasets/MT-Bench/question-b494d0c6b4e7.jsonl")
OUT = Path(__file__).resolve().parent
SEED = 20261217


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, content):
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Different manifest or provenance already exists at {path}")
    path.write_text(content)


def build(share, count):
    source = SUITE / "manifests" / f"mix-tight-{share}.jsonl"
    records = list(map(json.loads, source.read_text().splitlines()))
    original = list(map(json.loads, (SUITE / "manifests/original.jsonl").read_text().splitlines()))
    assert len(records) == len(original) == 463
    assert [r["arrival_offset_sec"] for r in records] == [r["arrival_offset_sec"] for r in original]
    slots = [i for i, r in enumerate(records) if r["slo_class"] == "normal"]
    assert all(records[i]["source_dataset"] == "GSM8K.jsonl" for i in slots)
    rng = random.Random(SEED)
    rng.shuffle(slots)
    pools = defaultdict(list)
    assert digest(MT) == "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"
    for q in map(json.loads, MT.read_text().splitlines()):
        pools[q["category"]].append(q)
    assert len(pools) == 8 and all(len(v) == 10 for v in pools.values())
    rng = random.Random(SEED)
    for values in pools.values():
        rng.shuffle(values)
    categories = sorted(pools)
    questions = []
    for i in range(10):
        rng.shuffle(categories)
        questions.extend(pools[c][i] for c in categories)
    if count is None:
        count = len(slots) // 2
    if not 0 < count <= min(len(slots), len(questions)):
        raise ValueError("MT request count exceeds the available normal slots or distinct questions")
    selected = questions[:count]
    assert len(set(q["question_id"] for q in selected)) == count
    for index, q in zip(slots[:count], selected, strict=True):
        row = records[index]
        assert row["category"] == "chat" and row["slo_tpot_ms"] == 50
        row.update(source_dataset="MT-Bench.jsonl", source_index=q["question_id"], prompt=q["turns"][0])
    assert all(r["max_tokens"] == 256 and r["per_request_gamma"] == 4 for r in records)
    assert len({r["request_id"] for r in records}) == len(records)
    output = OUT / f"tight{share}-mt{count}.jsonl"
    save(output, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    metadata = dict(
        source="../mix-sweep-20261207/manifests/" + source.name,
        source_sha256=digest(source),
        mt_source=str(MT),
        mt_sha256=digest(MT),
        seed=SEED,
        mt_turn=1,
        source_index="MT-Bench question_id",
        sha256=digest(output),
        classes=Counter(r["slo_class"] for r in records),
        datasets=Counter(r["source_dataset"] for r in records),
        mt_categories=Counter(q["category"] for q in selected),
        mt_share=count / len(records),
    )
    save(output.with_suffix(".meta.json"), json.dumps(metadata, indent=2) + "\n")
    print(output, metadata["datasets"], metadata["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tight", type=int, choices=(40, 50, 60, 70), default=60)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    build(args.tight, args.count)
