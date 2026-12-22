"""Generate and diagnose three submission policies without publishing to Kaggle."""
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from foodclass.config import ROOT, load_config, project_path
from foodclass.data import load_tables
from foodclass.evaluation import prior_adjust, validate_probabilities
from foodclass.features import atomic_json
from foodclass.inference import postprocess, validate_submission, write_submission


def best_predictor(metrics, names):
    return max(names, key=lambda name: (metrics[name]["balanced_accuracy"],
                                        metrics[name]["micro_accuracy"]))


def results_table(metrics):
    rows = ["| 方案 | Micro Accuracy | Balanced Accuracy |",
            "|---|---:|---:|"]
    for name, result in metrics.items():
        rows.append(f"| {name} | {result['micro_accuracy']:.3%} | {result['balanced_accuracy']:.3%} |")
    return rows


def diagnose(config, archive_path, output):
    reports, submissions = output / "reports", output / "submissions"
    evaluation = json.loads(archive_path.with_suffix(".json").read_text())
    metrics = evaluation["metrics"].copy()
    trains, tests, _ = load_tables(project_path(config["data_zip"]))
    history_path = project_path(config["history_config"])
    history = load_config(history_path)["history"]
    classes = np.unique(trains.label)
    refs = {
        key: pd.read_csv(project_path(history[key]["path"]), dtype={"id": str})
        for key in ("round5", "round7")
    }
    for reference in refs.values():
        validate_submission(reference, tests.id, classes)
    for folder in (reports, submissions):
        folder.mkdir(parents=True, exist_ok=True)
    with np.load(archive_path, allow_pickle=False) as cache:
        for key, expected in (("ids", trains.id), ("test_ids", tests.id), ("classes", classes)):
            np.testing.assert_array_equal(cache[key], expected)
        names = [name for name in metrics if name not in ("round5", "round8", "round8_fold_anchor")]
        if not evaluation["pseudo_complete"]:
            names = [name for name in names if not name.startswith("pseudo_")]
        else:
            student = metrics["pseudo_student_supervised"]
            names = [name for name in names if not name.startswith("pseudo_weight_")
                     or (all(metrics[name][key] > student[key]
                             for key in ("micro_accuracy", "balanced_accuracy"))
                         and all(p["balanced_accuracy"] >= b["balanced_accuracy"]
                                 for p, b in zip(metrics[name]["fold_metrics"], student["fold_metrics"])))]
        probabilities = {name: validate_probabilities(cache[f"{name}_test"]) for name in names}
        families = evaluation["features"]
        family_predictions = {
            name: validate_probabilities(cache[f"{name}_selected_test"]) for name in families
        }

    finetuning = {}
    for name in families:
        path = reports / f"{name}_finetune.json"
        if not path.is_file():
            continue
        document = json.loads(path.read_text())
        finetuning[name] = document
        if document.get("status") != "complete":
            continue
        tag = f"{name}_finetuned"
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], trains.id)
            np.testing.assert_array_equal(data["test_ids"], tests.id)
            probabilities[tag] = validate_probabilities(data["test"])
            metrics[tag] = document["metrics"]

    baseline = metrics["round8"]
    stronger_options = [name for name in probabilities
                        if all(metrics[name][key] > baseline[key]
                               for key in ("micro_accuracy", "balanced_accuracy"))]
    name = best_predictor(metrics, stronger_options or probabilities)
    best = probabilities[name]
    counts = trains.label.value_counts().loc[classes].to_numpy()
    if not name.endswith(("_prior", "_logit_adjustment", "_finetuned")):
        best = prior_adjust(best, counts, config["training"]["prior_tau"])
    stronger = all(metrics[name][key] > baseline[key] for key in ("micro_accuracy", "balanced_accuracy"))

    independent = {}
    for family, spec in families.items():
        independent.setdefault(spec["lineage"], []).append(family)
    for lineage, group in independent.items():
        independent[lineage] = best_predictor(metrics, [f"{family}_selected" for family in group]).removesuffix("_selected")

    records, boundary = {}, []
    focus = "sf_61f094d9a9332a7f.jpg"
    consensus = np.stack([family_predictions[family].argmax(1) for family in independent.values()])
    low_confidence = np.argsort(best.max(1))[:10]
    disputed = np.flatnonzero(np.any(consensus != consensus[0], axis=0))
    disagreement = sorted(disputed.tolist(), key=lambda row: best[row].max())[:10]
    relevant = set(low_confidence.tolist()) | set(disagreement) | set(np.flatnonzero(tests.id == focus))
    for strategy in ("argmax", "soft", "hard"):
        predicted = postprocess(best, strategy)
        filename = submissions / f"{strategy}.csv"
        frame = write_submission(filename, tests.id, classes[predicted], classes)
        audit_file = reports / f"history_{strategy}.json"
        subprocess.run([sys.executable, str(ROOT / "scripts/audit_history.py"),
                        "--config", str(history_path), "--candidate", str(filename),
                        "--output", str(audit_file)], check=True)
        checks = json.loads(audit_file.read_text())["candidate_check"]
        differences = {key: frame.id[frame.label != ref.label].tolist() for key, ref in refs.items()}
        changed = np.flatnonzero(np.any([frame.label != ref.label for ref in refs.values()], axis=0))
        support = (consensus[:, changed] == predicted[changed]).sum(0)
        relevant.update(changed.tolist())
        changed_support = dict(zip(frame.id.iloc[changed], support.tolist()))
        majority = bool(len(independent) >= 3 and changed_support
                        and min(changed_support.values()) > len(independent) / 2)
        with filename.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        records[strategy] = {"file": str(filename.relative_to(ROOT)), "sha256": digest,
                             "distribution": frame.label.value_counts().sort_index().to_dict(),
                             "differences": differences, "history": checks,
                             "changed_sample_votes": dict(zip(frame.id.iloc[changed], support.tolist())),
                             "majority_support": majority, "strict_oof_gain": stronger}
    for row in sorted(relevant, key=lambda row: (tests.id.iloc[row] != focus, best[row].max())):
        entry = {"id": tests.id.iloc[row], "confidence": float(best[row].max()),
                 "round5": refs["round5"].label.iloc[row], "round7": refs["round7"].label.iloc[row],
                 "families": {}}
        for family, probability in family_predictions.items():
            top = np.argsort(-probability[row])[:2]
            entry["families"][family] = [(classes[i], float(probability[row, i])) for i in top]
        boundary.append(entry)
    result = {"selected": name, "stronger_than_round8": stronger, "metrics": metrics,
              "finetuning": finetuning, "distinct_lineage_votes": independent,
              "candidates": records, "boundary_samples": boundary, "evaluation": evaluation,
              "selection_scope": "All-model maximum computed on these outer OOF outputs is exploratory."}
    atomic_json(reports / "candidate_diagnostics.json", result)

    summary = ["# Round 9 / 10 分类实验", "", "## 同折 5-Fold OOF", "", *results_table(metrics),
               "", f"候选概率源为 `{name}`。跨方案择优在这批外层 OOF 上完成，存在选择偏差。",
               "", "## 微调 Fold 0", ""]
    for family, data in finetuning.items():
        if data.get("folds"):
            fold = data["folds"][0]
            before, after = fold["frozen"], fold["finetuned"]
            summary.append(f"- {family} 冻结特征 {before['micro_accuracy']:.3%} / "
                           f"{before['balanced_accuracy']:.3%}，微调 {after['micro_accuracy']:.3%} / "
                           f"{after['balanced_accuracy']:.3%}，状态 `{data['status']}`。")
        else:
            summary.append(f"- {family} 状态 `{data.get('status')}`。{data.get('error', '')}")
    summary.extend(["", "## 测试集候选", "",
                    "| 策略 | 与 Round 5 / 7 差异数 | 等权满分必要条件 | 谱系多数支持 |",
                    "|---|---:|---|---|"])
    for strategy, record in records.items():
        sizes = [len(record["differences"][key]) for key in refs]
        summary.append(f"| {strategy} | {sizes[0]} / {sizes[1]} | "
                       f"{record['history']['possible_perfect']} | {record['majority_support']} |")
    for strategy, record in records.items():
        distribution = ", ".join(f"{key} {count}" for key, count in record["distribution"].items())
        summary.extend(["", f"- **{strategy}** 类别分布为 {distribution}。"])
        for key, ids in record["differences"].items():
            summary.append(f"  - {key} 差异 ID：" + (", ".join(ids) if ids else "无"))
    summary.extend(["", "## 边界样本", "",
                    "| ID | Round 5 / 7 | 集成置信度 | " + " | ".join(families) + " |",
                    "|---|---|---:|" + "---|" * len(families)])
    for item in boundary:
        cells = [" / ".join(f"{label} {p:.1%}" for label, p in item["families"][family])
                 for family in families]
        summary.append(f"| {item['id']} | {item['round5']} / {item['round7']} | "
                       f"{item['confidence']:.1%} | " + " | ".join(cells) + " |")
    if not evaluation["pseudo_complete"]:
        summary.extend(["", "严格伪标签门槛未达到。每折仅允许至少四个独立谱系一致、高置信度 "
                        "且排除 Round 5/7 分歧样本后，才能加入训练。"])
    summary.extend(["", "历史距离检验以 608 行等权计分和 0.97532 的五位截断为条件。",
                    "", "每份候选的类别分布、差异 ID、全部历史距离，以及 Top-2 校准概率"
                    "见同目录 `candidate_diagnostics.json`。"])
    (reports / "round9_round10_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return result
