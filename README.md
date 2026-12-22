# Global Food Classification

全球特色美食图像分类。数据包括 912 张带标签训练图和 608 张测试图，共 10 类。当前最高 Kaggle 公开分数为 **0.99671**，来自 Round 5 和 Round 7。Round 8 同折本地基线为 Micro Accuracy **98.794%**、Balanced Accuracy **98.763%**。

| 目录 | 内容 |
| --- | --- |
| `src/foodclass/` | 数据、MPS 运行时、模型适配、特征缓存、训练、评估与推理 |
| `scripts/` | 环境诊断、特征提取、训练评估、预测和历史提交审计的命令入口 |
| `configs/` | YAML 实验配置和历史分数清单 |
| `tests/` | 设备门控、数据与缓存、验证折隔离和提交格式回归测试 |
| `docs/` | PyTorch 与 Apple Silicon 推理学习笔记 |
| `legacy/` | 旧实验代码、依赖及复现说明 |
| `outputs/` | 本地实验缓存、报告和提交文件，Git 忽略此目录 |

## 本地检查

在项目根目录执行。已有 `.venv-mps` 时，可以直接运行测试与诊断。新检出使用原生 arm64 Python 3.11 建环境。

```bash
python3.11 -m venv .venv-mps
.venv-mps/bin/python -m pip install -e '.[dev]'
.venv-mps/bin/python -m pytest tests/
.venv-mps/bin/python scripts/check_runtime.py --context host --zip /path/to/competition.zip
```

带 `--config configs/round9_extract.yaml --model-key siglip2_naflex` 可用实际骨干测速。若有本地 safetensors 权重，可附加 `--checkpoint` 指定路径。YAML 中的 `data_zip` 指向比赛 ZIP，换机器时需要修改。对应模型的 32 张四视图测速、MPS 验证和测试均通过后，全量流程仍需用户确认并通过代码门控。

## Round 9 / 10 复现

在启用 MPS 的 Mac 主机终端依次执行。全量提取按模型串行运行，缓存支持从已验证的图像前缀继续。评估和微调分别在 MPS 上完成 32 张图的训练基准后才进入全量阶段。

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
.venv-mps/bin/python -u scripts/run_extraction.py --config configs/round9_extract.yaml
.venv-mps/bin/python -u scripts/train_eval.py --config configs/round9_eval.yaml --require-mps
.venv-mps/bin/python -u scripts/run_finetune.py --config configs/round10_finetune.yaml --require-mps
.venv-mps/bin/python -u scripts/predict.py --config configs/round10_predict.yaml
.venv-mps/bin/python -u scripts/gate_decision.py --config configs/round10_predict.yaml
```

先看 `outputs/round9_hetero/reports/framework/evaluation.json` 的外折指标和内层选择明细，再看 `outputs/round10/reports/round9_final_decision.md`。Fold 0 必须同时超过对应冻结特征的两项准确率，微调才继续其余折。最终导出要求独立审计报告为具体候选记录 `PASS` 和 SHA-256，且候选通过其余提交门控。

## 历史结果核对

```bash
.venv-mps/bin/python scripts/audit_history.py --config configs/history.yaml
```

可附加 `--candidate 路径` 核对某份候选 CSV。入口读取比赛 ID 顺序、历史 CSV 与公开成绩，调用 `foodclass.evaluation.history` 检查候选与历史文件的汉明距离。结论依赖所有 608 个测试 ID 等权计分这一假设，通过检查只代表满足满分必要条件。

历史记录中的 `0.97532` 在 608 张等权计分的前提下，按五位小数截断对应 15 张错误。原始分数的显示规则尚未核实，审计报告会明确列出该假设。

最高分 CSV 位于 `outputs/round5/submission_so400m_uniform_assumption.csv` 和 `outputs/round7/submission_so400m_knn_uniform.csv`。归档脚本见 [历史实验说明](legacy/README.md)，代码阅读顺序见 [PyTorch 与 MPS 笔记](docs/pytorch_apple_mps_guide.md)。
