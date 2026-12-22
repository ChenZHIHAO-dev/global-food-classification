# 全球特色美食图像分类 · DINOv2 + SVM

## 实验方法

- 使用公开的 DINOv2-Base 权重 `facebook/dinov2-base`（版本 `f9e44c814b77203eaa57a6bdbbd535f21ede1415`），冻结全部参数。
- 将 RGB 图像按原比例缩放并填充到 224 × 224，使用模型的默认均值和标准差进行归一化。
- 提取最后一层 CLS token（768 维），在 SVM 中进行 L2 归一化。
- 使用嵌套分层交叉验证。外层五折评估，内层三折选择 SVM 核函数、C 和 gamma，随机种子 42。
- 选择最终超参数后，使用全部 912 张带标签训练图像拟合 SVM，再预测 608 张测试图像。

## 复现

Python 3.11，依赖版本见 `requirements.txt`。在项目目录执行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_dinov2_svm.py --data-zip "/path/to/全球特色美食图像分类.zip"
```

首次运行会从 Hugging Face 获取指定版本的 DINOv2 权重，也可以将对应版本的 `config.json`、`preprocessor_config.json`、`model.safetensors` 放入 `.cache/dinov2-base/` 以离线运行。脚本自动选择 CUDA、Apple MPS 或 CPU，必要时使用 `--device cpu` 或调整 `--batch-size`。

## 输出

| 文件 | 内容 |
|---|---|
| `outputs/metrics.json` | 五折验证准确率、混淆矩阵、各类指标和最终 SVM 参数 |
| `outputs/oof_predictions.csv` | 每个训练样本在外层验证折上的预测 |
| `outputs/submission.csv` | Kaggle 测试集预测，按官方模板排列 |
| `outputs/svm.joblib` | 全部训练数据拟合的 SVM |
| `outputs/features_train.npz`、`outputs/features_test.npz` | 提取的特征及对应图像 ID，可用于重复训练 SVM |

## 模型来源

- [DINOv2 官方仓库](https://github.com/facebookresearch/dinov2)
- [DINOv2-Base 模型及权重](https://huggingface.co/facebook/dinov2-base)

## 优化实验

在同一训练集的分层外层五折、内层三折上，比较三种 DINOv2 特征组合：

- 三个视角为 224 × 224 等比填充、224 × 224 拉伸并翻转、336 × 336 等比填充。
- 多视角 CLS、有效图像区域的平均 Patch Token，以及最后四层中的三个中间 CLS Token。
- L2 归一化特征后使用相似度矩阵融合，以线性或 RBF 核 SVM 分类。

同时比较 OpenAI CLIP ViT-B/16 的图像特征、十类食品名称及通用描述的文本特征，以及它们和 DINOv2 的组合。分类和超参数搜索只使用训练标签。

```bash
pip install -r requirements-optimization.txt
python optimize_food_svm.py --data-zip "/path/to/全球特色美食图像分类.zip"
python optimize_food_svm.py --data-zip "/path/to/全球特色美食图像分类.zip" --with-clip
python optimize_food_svm.py --data-zip "/path/to/全球特色美食图像分类.zip" --with-large-clip
python optimize_food_svm.py --data-zip "/path/to/全球特色美食图像分类.zip" --soft-vote
python select_optimized_submission.py
```

官方 CLIP 代码提交为 `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`，ViT-B/16 权重 SHA-256 为 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。下载来源为 [OpenAI CLIP 官方仓库](https://github.com/openai/CLIP) 提供的公开模型文件。

进一步的模型为 OpenAI CLIP ViT-L/14@336px，权重 SHA-256 为 `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`。在 MPS 或 CUDA 上使用官方 CLIP 的选择性 FP16 权重转换，并将输出转为 float32 特征。

优化结果在 `outputs/optimization/dino/`、`outputs/optimization/ensemble/`、`outputs/optimization/large_ensemble/` 及 `outputs/optimization/soft_ensemble/` 中分别保存，含嵌套交叉验证指标和各方案预测。软投票将五个 SVM 在各自训练折内校准为类别概率，再平均或加权。根据分层交叉验证的预测比较各方案及投票组合，最终生成 `outputs/optimization/submission_optimized.csv`，大型 CLIP 软投票候选另存 `outputs/optimization/submission_large_soft.csv`。该过程使用训练集标签；最终选模准确率仍需通过独立测试集验证。原始实验输出仍可单独复现。

## 第三轮实验

在前述特征缓存基础上，加入 CLIP ViT-L/14@336px 的全图缩放并水平翻转视角、SigLIP 2 Base 视觉特征，以及带 Dropout 和标签平滑的 MLP 融合分类器。

新增视觉模型为 [timm/vit_base_patch16_siglip_224.v2_webli](https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli)，版本 `4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82`。将对应版本的 `model.safetensors`（SHA-256 `9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494`）保存到 `.cache/siglip2-base/`。

```bash
pip install -r requirements-round3.txt
python round3_food.py --data-zip "/path/to/全球特色美食图像分类.zip"
python round3_finetune.py --data-zip "/path/to/全球特色美食图像分类.zip"
python round3_select.py
```

微调实验冻结 SigLIP 2 的前 11 个 Transformer block，缓存两个图像视角的中间 token，只训练末端 block、注意力池化及十分类头。每折固定训练 8 个 epoch，使用 AdamW、标签平滑和 Dropout，且折内验证图片的标签不参与训练。最终测试预测结合五折模型和全量训练模型的概率。

本轮特征、验证指标和新的提交文件单独保存至 `outputs/round3/`。此前提交过的预测文件保留，以便复现实验和比较分数。

## 第四轮实验：自动语义复核

先从缓存的 SigLIP 2 patch token 提取区域与纹理描述子，再根据多模型预测分歧、五折训练集近邻分类的间隔筛选不确定样本。使用 [Qwen3-VL-2B-Instruct-4bit (MLX)](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit) 对筛出的图像自动执行十分类选择题；若初步语义预测与原分类结果不同，再用二选一提示复核。比较不同自动决策规则的训练集验证准确率，生成测试预测。

视觉语言模型版本为 `9c4f5209e57b31f4b9dfba735de3fb983739c9cc`，模型文件 SHA-256 为 `4750d95a2162829e127a94e83ac350d498d02070aab216c4687da48804a06ffb`。对应的公开 MLX 模型文件和配置保存至 `.cache/qwen3-vl-2b/`。VLM 环境与原机器学习环境独立。

```bash
# 原机器学习环境
python round4_spatial.py --data-zip "/path/to/全球特色美食图像分类.zip"
python round4_gate.py --data-zip "/path/to/全球特色美食图像分类.zip"

python3.11 -m venv .venv-vlm
.venv-vlm/bin/pip install -r requirements-round4-vlm.txt
.venv-vlm/bin/python round4_vlm.py --data-zip "/path/to/全球特色美食图像分类.zip"
.venv-vlm/bin/python round4_reference_vlm.py --data-zip "/path/to/全球特色美食图像分类.zip"

# 原机器学习环境
python round4_patch_match.py --data-zip "/path/to/全球特色美食图像分类.zip"
python round4_highres.py --data-zip "/path/to/全球特色美食图像分类.zip"
python round4_convnext.py --data-zip "/path/to/全球特色美食图像分类.zip"
python round4_final.py
python round4_stack.py
```

分类和复核在本机执行，提示词仅包含类别名称及通用食物描述。候选筛选不使用测试标签，规则选择通过训练集的验证预测完成。

参考图来自每个训练验证折之外的带标签训练样本；测试图的参考图从官方训练集选择。局部匹配使用冻结 SigLIP 2 的空间 token 双向相似度。另比较 [SigLIP 2 Base-384](https://huggingface.co/timm/vit_base_patch16_siglip_384.v2_webli) 公开预训练模型（版本 `748b797aa2da9351ccdf9858fdb99c754da0dad0`，权重 SHA-256 `92db1d58d0e06c2b4b788ee4ce7dc42de3264d51b08707511c2aa66737f75503`），将权重保存于 `.cache/siglip2-384/model.safetensors`。所有提交候选及比较指标保存在 `outputs/round4/`。

独立卷积特征实验使用 [ConvNeXt V2 Base](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k)（版本 `9e250ed8f88b436472d2b24af26f82a8aa8c719d`，权重 SHA-256 `3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81`，本地路径 `.cache/convnextv2-base/model.safetensors`）。同时比较在训练集折外预测上学习的逻辑回归堆叠与类别可靠性投票。

## 第五轮实验：SigLIP 2 SO400M

模型为 [timm/vit_so400m_patch14_siglip_224.v2_webli](https://huggingface.co/timm/vit_so400m_patch14_siglip_224.v2_webli)，版本 `897c2e2e04a678247ec4d1c12cd267c5f9073395`，公开权重 SHA-256 `1c079ddc4d7fc5875c3e0dcc8f7f33bdd00453d7e1c6362a3787e5c24121b454`。将权重保存至 `.cache/siglip2-so400m/model.safetensors`。

提取三个视角下的 1152 维全局与局部 patch 表征，比较多视角平均后的 SVM 分类、按图像分组的增强视角 SVM、前轮视觉特征融合，以及在冻结 SO400M patch token 上学习注意力池化的分类头。验证使用分层外五折，SVM 参数使用内三折选择。所有增强视角属于同一图像的同一验证折。

```bash
python round5_so400m.py --data-zip "/path/to/全球特色美食图像分类.zip" --device auto
```

结果保存至 `outputs/round5/`。原有 Kaggle 提交文件独立保留。

### SO400M 最后一个 Transformer 块微调

先完成上面的特征提取。下面的命令复用两种视角的倒数第二层缓存，并校验数据集、图像 ID 和预训练权重。

```bash
python round5_finetune.py --data-zip "/path/to/全球特色美食图像分类.zip" --device mps
python round5_compare.py
```

前面的块保持冻结，最后一个 Transformer 块、归一化层和注意力池化层使用学习率 2e-5，线性分类头使用 1e-3。AdamW 训练 5 轮，批量大小为 32，标签平滑系数为 0.05，Dropout 为 0.2。每次训练随机使用等比填充或水平翻转拉伸视角，推理时平均两个视角的概率。

以种子 42 做分层五折。每个训练样本的验证预测只来自未见过该样本的模型。测试时，五个折模型的平均概率与全量模型的概率各占一半。已完成折的概率保存在 `finetune_cache/`，可复用。全量微调部分的参数保存在 `so400m_finetuned_head.pt`，折外及测试概率保存在 `finetune_probabilities.npz`。

在相同的验证折上比较微调、校准 SVM、按余弦相似度加权的近邻分类以及概率融合。近邻数和温度在每个训练折内部再用三折选择。选模用过的验证成绩只适合方案比较。输出位于 `outputs/round5/`。

- `submission_so400m_finetuned.csv` 为末层微调的直接预测，`submission_so400m_cv.csv` 为包含微调模型且折外准确率最高的方案。
- `finetune_comparison.json` 汇总验证准确数、相对第三轮的纠错和新增错误数、测试预测变化数。`finetune_review.csv` 记录第一、第二候选及各折一致性。
- `submission_so400m_uniform_assumption.csv` 是单独的分布假设实验。假设同一批次中各类别数量最多相差 1，通过线性分配最小化负对数概率总和。没有指定哪个类别应多一张。微调直接预测应用相同约束后若结果不同，另存 `submission_so400m_tuned_uniform.csv`。仅在近均衡模拟中有收益时导出相应实验文件。

测试集的真实类别数量未知。为检验该假设的风险，在原始验证折上强制均衡，并另外从每个验证折随机抽取 40 批近均衡样本做配对比较。每批有两个随机类别少一张，其他类别数量相同。模拟抽样使用验证标签来构造分布，分配算法只接收概率。批次存在重叠，模拟均值仅表示假设成立时的表现，不能替代原始五折准确率或 Kaggle 分数。

## 第六轮易混类别复核

沿用第五轮缓存和分层划分，运行以下命令。

```bash
python round6_crops.py --data-zip "/path/to/全球特色美食图像分类.zip" --device mps
python round6_review.py
python round6_simulate.py
```

- 复用公开 CLIP ViT-L/14@336px 权重，在图像四角截取边长为短边 74% 的正方形，在中心截取短边 56% 的正方形，五个视角合并为单张图的特征。训练部分使用 falafel、shawarma、tacos 三类共 276 张，测试部分由第五轮未约束融合预测自动筛选。
- 在 179 张 falafel 和 shawarma 训练图上做 10 次重复分层五折。使用类别权重平衡的线性 SVM（C=1），训练折内校准。SO400M 和 SigLIP 384 为一组，CLIP 全图和局部为一组，DINOv2 和 ConvNeXt 各为一组，四组等权。各次划分训练集有重叠，预测一致性只衡量稳定性。
- 三分类实验仅在原模型前两名都属于这三类时启用。保留三类总分，组内融合原分类器和三分类专项模型，两者各占 50%。原模型、专项模型各自轮换五折版本，分别检查均衡分配结果。诊断行由第五轮预测差异和支持数定位，图像 ID 不参与分类。反事实比较仅用于分析。新提交文件由统一模型规则生成，不手工修改标签。
- `outputs/round6/review.json` 保存专项分类结果及权重敏感性。`simulation.json` 使用训练集折外预测，每种场景重复抽取 300 组 608 张图，模拟近均衡及少量偏离均衡的情况。quarter 对应专项权重 25%。样本跨批次复用，不是独立测试。所有均衡约束均为待验证的分布假设。

## 第七轮提交前核对

```bash
python round7_validate.py --data-zip "/path/to/全球特色美食图像分类.zip"
```

复用第五轮已有的六组折外和测试概率，对每组执行相同的近均衡线性分配。候选文件 `outputs/round7/submission_so400m_knn_uniform.csv` 使用第五轮已定义的 70% 末层微调与 30% 加权近邻组合。每张图的分数来自模型，整批预测沿用每类 60 或 61 张的假设。没有手工指定某张图的标签。

脚本在生成文件后，比较上述六组完整预测及第六轮专项版本与历史提交的整表差异。假设每份提交评测相同的 608 张图片、每张权重相等且截图对应本地同名文件。历史版本错 e 张，新版本与它有 d 处不同，则新版本至少错 |d−e| 张。这个界限只能排除不可能的成绩，不能证明新版本正确。历史成绩用于提交前筛选，不用于训练、计算概率或分配类别。

`outputs/round7/validation.json` 记录核对结果、权重变化、轮换微调折模型的稳定性和训练集模拟。原始五折指标在施加类别数量约束前统计。模拟使用彼此重叠的 608 张折外预测子集，仅用于检验分布假设，不能当作独立测试成绩。

## 第八轮局部纹理和核岭回归

第七轮和第五轮均衡版本的实际公开成绩均为 0.99671。以下实验只使用训练标签进行模型拟合、选参及本地验证。复用第五轮冻结的图像特征和两层 patch 缓存。

```bash
python round8_features.py
python round8_evaluate.py
python round8_check.py --data-zip "/path/to/全球特色美食图像分类.zip"
```

- 对每个视角的 256 个局部特征做归一化，计算均值、标准差以及投影到 96 维后的协方差。投影由种子 42 生成，对训练集和测试集使用相同的正交矩阵。对协方差上三角使用带符号的平方根变换。
- 比较线性 SVM 和核岭回归。组合核由 50% 全局特征、25% 局部均值和 25% 纹理组成。核岭回归在外层每个训练折内用三折选择正则化参数和分数缩放系数。五折原始分类结果和基于折外预测的近均衡模拟记录在 `outputs/round8/validation.json`。
- 另做 50 次先留出 158 张近均衡图片再训练的配对验证。每次只用另外 754 张训练和选参。五个子模型共享该次训练部分选择的参数，先平均概率，再做分配。不同留出批次有重叠。测试集稳定性另按 10 个种子、每个种子五折评估。固定参数的实验复用完整训练集选择的参数，重新选参的实验仅在各子集内选择。结果见 `outputs/round8/holdout.json`。
- `outputs/round8/submission_global_local_ridge.csv` 是尚未提交的实验文件。它与固定参数下 50 个子模型的概率均值分配结果相同。均衡假设未经确认，重复留出验证没有显示明确的准确率优势。
