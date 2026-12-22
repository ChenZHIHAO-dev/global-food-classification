# 历史实验归档

| 路径 | 来源 |
| --- | --- |
| `experiments/` | DINOv2 + SVM 基线与 Round 3–8 实验 |
| `requirements/` | 上述实验的历史依赖 |
| `round9/` | Round 9 初版特征提取、融合、伪标签、候选诊断和审计 |
| `recovered/round9/` | 从项目父目录收回的独立提取脚本，保留原始快照 |
| [README.original.md](README.original.md) | 各轮实验方法及原始命令 |

阅读原始命令时，请在脚本路径前加上 `legacy/experiments/`，并在依赖文件路径前加上 `legacy/requirements/`。旧脚本需从项目根目录运行，历史输出仍使用 `outputs/`。例如，可用下列命令确认基线入口可用。

```bash
.venv/bin/python legacy/experiments/train_dinov2_svm.py --help
```

归档代码保留了当时的选模与设备策略，部分提取脚本允许回退到 CPU。当前实验应从根目录的 `scripts/` 进入，历史结果审计使用 `scripts/audit_history.py`。归档报告中的脚本路径可能仍是迁移前的位置。
