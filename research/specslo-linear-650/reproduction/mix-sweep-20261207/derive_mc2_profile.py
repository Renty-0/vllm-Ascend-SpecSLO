"""Rebind existing Qwen MC2 measurements across the Llama-only RoPE patch.

The profile's source guard hashes the entire native_model.py file. The two
commits differ only in Llama RoPE/cache construction; the MC2 implementation,
adapter, binary and Qwen projection path are unchanged. This script accepts
exactly that reviewed diff and records the provenance instead of silently
editing the original qualification artifact.
"""

from __future__ import annotations

import hashlib
import difflib
import json
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[4]
OLD = "8fd4c4ad"
NEW = "2950e0d3"
MODEL = "vllm_ascend/spec_decode/pearl/native_model.py"
EXPECTED_MODEL_DIFF_SHA256 = "cfd8f86318424bd87f2cb0ac79ed8efe391b187892399d0294ff8626592a5284"
OLD_WORKTREE = Path("/root/SpecSLO/qwen-mix-20261207-worktree")
EXPECTED_OLD_MODEL_SHA256 = "e0d9efe4572c7e87ad860b014ef146394ca44f53ac8d87d12edfed2b572422a1"
EXPECTED_EQUIVALENCE_DIFF_SHA256 = "69d659a2af02d56e566e1096ea5ba8066a6ba279e12d1b9751c73c7ff4637e98"
SOURCE_PROFILE = Path("/root/data/specslo-baselines/nano-pearl-ascend-v1/runtime/mc2-profile.json")
DESTINATION = Path(__file__).resolve().parent / "profiles/mc2-profile-qwen-llama-rope-rebind.json"


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def source_digest(model_bytes: bytes) -> str:
    source_names = [
        "vllm_ascend/spec_decode/pearl/mc2.py",
        MODEL,
        *(str(p.relative_to(REPO)) for p in sorted(p for p in (REPO / "csrc/mc2").rglob("*") if p.is_file())),
        "csrc/aclnn_torch_adapter/op_api_common.h",
    ]
    digest = hashlib.sha256()
    for name in source_names:
        data = model_bytes if name == MODEL else (REPO / name).read_bytes()
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> None:
    changed = git("diff", "--name-only", OLD, NEW, "--", "vllm_ascend/spec_decode/pearl/mc2.py",
                  MODEL, "csrc/mc2", "csrc/aclnn_torch_adapter/op_api_common.h").decode().splitlines()
    assert changed == [MODEL], changed
    diff = git("diff", OLD, NEW, "--", MODEL)
    assert hashlib.sha256(diff).hexdigest() == EXPECTED_MODEL_DIFF_SHA256
    assert git("rev-parse", "HEAD").decode().strip().startswith(NEW)
    assert not git("diff", "--", MODEL).strip(), "native_model.py has uncommitted changes"

    old_model = (OLD_WORKTREE / MODEL).read_bytes()
    assert hashlib.sha256(old_model).hexdigest() == EXPECTED_OLD_MODEL_SHA256
    new_model = (REPO / MODEL).read_bytes()
    equivalence_diff = "".join(difflib.unified_diff(
        old_model.decode().splitlines(keepends=True), new_model.decode().splitlines(keepends=True),
        fromfile="old", tofile="new",
    )).encode()
    assert hashlib.sha256(equivalence_diff).hexdigest() == EXPECTED_EQUIVALENCE_DIFF_SHA256
    old_hash = source_digest(old_model)
    new_hash = source_digest(new_model)
    original_bytes = SOURCE_PROFILE.read_bytes()
    profile = json.loads(original_bytes)
    assert profile["metadata"]["source_sha256"] == old_hash
    assert old_hash != new_hash
    profile["metadata"]["source_sha256"] = new_hash
    profile["metadata"]["source_rebind_provenance"] = {
        "kind": "equivalent_mc2_wiring_after_llama_rope_change",
        "original_profile_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "old_commit": git("rev-parse", OLD).decode().strip(),
        "new_commit": git("rev-parse", NEW).decode().strip(),
        "reviewed_model_diff_sha256": EXPECTED_MODEL_DIFF_SHA256,
        "reviewed_equivalence_diff_sha256": EXPECTED_EQUIVALENCE_DIFF_SHA256,
        "old_model_sha256": EXPECTED_OLD_MODEL_SHA256,
        "old_source_sha256": old_hash,
        "new_source_sha256": new_hash,
        "fresh_device_measurement": False,
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(profile, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"profile": str(DESTINATION), "old_source_sha256": old_hash,
                      "new_source_sha256": new_hash, "measurements": len(profile["measurements"])}))


if __name__ == "__main__":
    main()
