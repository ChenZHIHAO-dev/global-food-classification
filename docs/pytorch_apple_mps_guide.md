# PyTorch 与 Apple Silicon 推理学习笔记

## 数据视图与折划分

在 `src/foodclass/data/` 中可以看到，一张图会生成四个视图，分别为原图、翻转、中心裁剪以及裁剪后翻转。验证折按原始图像 ID 划分，同一张图的各视图始终留在同一折，避免同一来源的图片跨越训练与验证。

## 设备、模式与精度

在 `src/foodclass/models/` 中，输入张量与骨干网络会被移到同一设备。`model.eval()` 负责切换 Dropout 等模块的行为。`torch.inference_mode()` 负责关闭梯度记录。`autocast` 负责按算子选择运行精度。提取特征后转回 float32，再进行归一化。

## MPS 检查与同步计时

`src/foodclass/runtime/` 和 `scripts/check_runtime.py` 展示 MPS 的设备检查与计时方式。MPS 前向可能异步执行，只有在计时边界调用 `torch.mps.synchronize()`，才能测到实际的前向耗时。图像加载、预处理和前向应分别观察，避免把不同阶段混在一起。

## 特征缓存与断点续跑

在 `src/foodclass/features/` 中，四个归一化视图向量先取平均，再做 L2 归一化。每张图保存一行特征。缓存通过 ID 与缓存来源进行校验，以支持断点续跑。

## 经典分类头与微调

`src/foodclass/training/` 中的经典分类头在 CPU 上使用缓存特征。标准化器与超参数选择都在训练折内拟合，验证折只用于预测和评估。学习 PyTorch 微调可阅读 `legacy/experiments/round5_finetune.py`，重点关注冻结骨干、解冻末块、AdamW 参数组，以及验证时切回 `eval()` 的区别。

`training/finetune.py` 使用 `requires_grad_(False)` 冻结参数，再分别打开最后两个 Transformer 模块的梯度。训练时冻结前缀保持 `eval()`，解冻块和分类头切回训练模式。AdamW 的两个参数组分别设置骨干和分类头的学习率。`loss.backward()` 之后先裁剪梯度，再更新参数，最后更新可训练参数的 EMA。评估时使用 EMA 权重和四视图平均概率。

`training/residual.py` 在缓存特征上演示 LayerNorm、残差投影和 Feature Mixup。训练期 Logit Adjustment 在交叉熵前添加当前训练折的类别对数先验。推理期先验校准从已经训练好的类别对数概率中扣除训练先验。两种方法分别评估。

## 真机基准

重命名前的真机基准使用 32 张比赛图片和 128 个视图。SigLIP2 NaFlex 在 MPS FP16 下约 6.69 秒，EVA02-448 约 12.97 秒。报告保存于 `outputs/round9_hetero/reports/framework/`。
