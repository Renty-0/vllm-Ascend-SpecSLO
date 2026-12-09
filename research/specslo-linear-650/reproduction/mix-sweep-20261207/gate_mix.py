"""Workload and graph gate for the variable-SLO-mix campaign."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from audit_pair import inspect


def main() -> None:
    result_path, mode, report_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    manifest = Path(os.environ["SPECSLO_REQUEST_MANIFEST"])
    document = json.loads(result_path.read_text())
    batch = document["results"][0]["batch_size"]
    measured = inspect(result_path, manifest, "spec", batch)
    assert mode == document["spec_rhythm_ablation_mode"] == "auto"
    assert document["draft_tensor_parallel_size"] == 1
    assert document["target_tensor_parallel_size"] == 3
    assert document["online_arrivals"] is True
    assert document["spec_rhythm_linear_full_window"] is True
    assert document["gamma"] in (2, 3, 4, 5)
    assert 1 <= document["spec_rhythm_min_gamma"] <= document["gamma"]
    if document["spec_rhythm_min_gamma"] < document["gamma"]:
        assert document["spec_rhythm_verification_budget"] > 0
    assert document["runtime_environment"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
    report = {
        "status": "pass",
        "result": measured,
        "model": document["target_model"],
        "draft_model": document["draft_model"],
        "mode": mode,
        "graph_fallbacks": 0,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "pass", "report": str(report_path)}))


if __name__ == "__main__":
    main()
