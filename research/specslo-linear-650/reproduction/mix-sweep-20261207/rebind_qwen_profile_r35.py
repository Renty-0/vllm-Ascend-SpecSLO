"""Carry forward Qwen's measured MC2 profile across the reviewed Llama theta fix."""

import hashlib
import json
from pathlib import Path

from derive_mc2_profile import DESTINATION, MODEL, REPO, git, source_digest

old = "d23cee57"
new = "d8539a81"
watched = [MODEL, "vllm_ascend/spec_decode/pearl/mc2.py", "csrc/mc2", "csrc/aclnn_torch_adapter/op_api_common.h"]
assert git("diff", "--name-only", old, new, "--", *watched).decode().splitlines() == [MODEL]
diff_sha = hashlib.sha256(git("diff", old, new, "--", MODEL)).hexdigest()
assert diff_sha == "6914464fb7230fa930d35b373b78a24fbafb48e5a235c32f359b12ce9350cd20"
assert not git("diff", new, "--", *watched)
# In both deployed Qwen configs the default rotary path uses the same numeric theta.
for model in ("Qwen3-32B", "Qwen3-0.6B"):
    raw = json.loads((Path("/root/data/shared-models") / model / "config.json").read_bytes())
    assert raw["rope_theta"] == 1_000_000 and not raw.get("rope_scaling")
source = git("show", f"{old}:{DESTINATION.relative_to(REPO)}")
profile = json.loads(source)
previous = source_digest(git("show", f"{old}:{MODEL}"))
current = source_digest(git("show", f"{new}:{MODEL}"))
assert profile["metadata"]["source_sha256"] == previous
profile["metadata"].update(
    source_sha256=current,
    source_rebind_provenance={
        "kind": "same_qwen_default_rotary_base_after_scaled_llama_fix",
        "old_commit": old,
        "new_commit": new,
        "original_profile_sha256": hashlib.sha256(source).hexdigest(),
        "previous_rebind": profile["metadata"].get("source_rebind_provenance"),
        "reviewed_model_diff_sha256": diff_sha,
        "old_source_sha256": previous,
        "new_source_sha256": current,
        "fresh_device_measurement": False,
    },
)
DESTINATION.write_text(json.dumps(profile, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
print("Qwen MC2 source rebind:", len(profile["measurements"]), "existing measurements")
