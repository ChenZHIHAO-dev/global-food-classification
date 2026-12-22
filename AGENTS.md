# 项目开发约定

- 代码统一放在 `src/foodclass/`，命令入口放在 `scripts/`，实验参数使用 `configs/*.yaml`。
- 新实验产物统一写入 `outputs/round9_hetero/`，缓存、日志、报告和提交文件按子目录存放。保护历史 Round 5、7、8 的文件与有效缓存。
- 历史脚本归档在 `legacy/experiments/`，ROOT 继续指向项目根目录。历史路径与迁移命令见 `legacy/README.md`。新功能复用模块，避免复制轮次脚本。
- Round 9 早期脚本位于 `legacy/round9/`，误写到父目录的独有脚本保存在 `legacy/recovered/`。`outputs/` 仅保存产物，禁止存放新的可执行脚本。历史校验统一复用 `foodclass.evaluation.history`，入口为 `scripts/audit_history.py`。
- 仅维护 `main` 和 `refactor/modular-mps-framework` 两个分支。只有主控执行提交、切换分支与推送，子智能体不得新建分支。
- 深度学习默认要求 MPS，设备不可用时立即退出并打印诊断。CPU 仅用于显式基准对比、传统分类头与优化器。
- 全量提取或训练必须先通过真实 MPS 算子检查、对应配置的 32 张图测速和 `pytest tests/`，且需要用户放行。Round 9/10 已获授权。
- 大模型下载与推理串行执行，结束后释放模型、执行垃圾回收并清空 MPS 缓存。
- 固定 seed 为 42。交叉验证的变换、参数选择、伪标签教师和融合拟合均只能使用各训练折。
- 提交文件严格校验训练类别词表、608 个测试 ID 及其顺序。禁止自动提交 Kaggle，禁止人工修改测试标签。
- 回归测试覆盖设备 fail-fast、缓存恢复与来源校验、折内隔离、输出维度和提交格式。
