"""Publish a local best-candidate CSV only after an independent passing audit."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from foodclass.config import load_config, project_path
from foodclass.data import load_tables
from foodclass.inference import write_submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    evaluation = load_config(project_path(config["evaluation_config"]))
    output = project_path(config["output_dir"])
    if not output.resolve().is_relative_to(project_path("outputs/round10").resolve()):
        raise ValueError("Decision artifacts must stay under outputs/round10")
    reports = output / "reports"
    result = json.loads((reports / "candidate_diagnostics.json").read_text())
    audit_path = reports / "independent_audit.json"
    audits = json.loads(audit_path.read_text()) if audit_path.is_file() else {}
    train, test, _ = load_tables(project_path(evaluation["data_zip"]))
    selected = None
    status = {}
    for key, record in result["candidates"].items():
        audit = audits.get(key, {})
        path = project_path(record["file"])
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        passed_audit = audit.get("status") == "PASS" and audit.get("sha256") == digest
        unchanged_since_analysis = digest == record["sha256"]
        passed = (record["strict_oof_gain"] and record["majority_support"]
                  and record["history"]["possible_perfect"] and passed_audit and unchanged_since_analysis)
        status[key] = {"gate_passed": passed, "audit_passed": passed_audit,
                       "matches_diagnostics": unchanged_since_analysis}
        if passed and selected is None:
            frame = pd.read_csv(path, dtype={"id": str})
            if frame.columns.tolist() != ["id", "label"] or frame.id.tolist() != test.id.tolist():
                raise ValueError("Audited submission schema or ID order differs")
            write_submission(output / "submissions" / "best_candidate.csv",
                             test.id, frame.label, np.unique(train.label))
            selected = key
    decision = "Go" if selected else "No-Go"
    summary = (reports / "round9_round10_summary.md").read_text(encoding="utf-8")
    reason = f"策略 `{selected}` 通过所有提交门控。" if selected else "暂不消耗 Kaggle 提交次数。"
    audit_line = "；".join(f"{key} {'PASS' if row['audit_passed'] else '未通过'}" for key, row in status.items())
    combined = f"# {decision}\n\n{reason}\n\n独立审计 {audit_line}。\n\n{summary}"
    (reports / "round9_final_decision.md").write_text(combined, encoding="utf-8")
    print(json.dumps({"decision": decision, "strategy": selected, "audit": status}, ensure_ascii=False))


if __name__ == "__main__":
    main()
