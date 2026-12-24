# 实验三：长尾图像分类

本实验在 378 张 32×32 RGB 训练图上完成 10 类长尾图像分类，测试集为 378 张图片，主评价指标是 Macro-F1。正式路线只保留三个带来提升的版本：V1 三模型并行比较、V2 优化冻结 ResNet18、V3 微调 CIFAR-10 预训练 RepVGG-A0 并使用 TTA。

未进入正式路线的对照和负结果单独保存在 `experiments/`，不使用版本编号。DenseNet121 是 V1 内部的候选模型，冻结 ResNet18 上的 TTA、翻转特征增强和 layer4 微调是 V2 相关尝试；它们都没有带来超过各自基线的改进，因此只记录为尝试。

## 目录、数据与环境

```text
lab03-long-tail-image-classification/
├── README.md
├── requirements.txt
├── data/
│   ├── student_package/          # train.csv、classes.csv、样例与图像
│   └── 实验三长尾图像分类.pptx
├── iterations/
│   ├── iteration-01-three-model-comparison/
│   ├── iteration-02-resnet18-optimized/
│   └── iteration-03-repvgg-finetuned/
├── experiments/
│   ├── traditional-and-cnn-exploration/
│   └── densenet121-backbone-attempt/
└── results/
    ├── iterations.json
    ├── iteration-01-three-model-comparison/
    ├── iteration-02-resnet18-optimized/
    ├── iteration-03-repvgg-finetuned/
    └── experiments/
        ├── traditional-and-cnn-exploration/
        └── densenet121-backbone-attempt/
```

教师数据位于 [data/student_package/](data/student_package/)，其中 [train.csv](data/student_package/train.csv)、[classes.csv](data/student_package/classes.csv)、[sample_submission.csv](data/student_package/sample_submission.csv) 和图片由 `data.py` 用相对路径读取。课程说明是 [实验三课件](data/实验三长尾图像分类.pptx)，依赖见 [requirements.txt](requirements.txt)。

报告记录的运行环境为 Python 3.13，以及 NumPy、pandas、scikit-learn、matplotlib、PyTorch、torchvision、reportlab、python-docx。训练脚本在本机 CPU 上运行。分层 5 折切分固定 `cv_seed=42`；V1 与 V3 每折使用种子 0、1、2 并平均概率，V2 每折使用种子 0、1、2、3、4。

在实验主目录（仓库根目录下的 `code/lab03-long-tail-image-classification`）安装：

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`.venv/` 已被仓库忽略。首次运行迁移学习会下载 ImageNet 权重；首次运行 CIFAR-10 对照会下载数据和预训练权重。后两类缓存默认放在 `data/cifar10/`、`data/pretrained/cifar_models/`，也已被忽略，可用环境变量改到其他目录：

```bash
export CIFAR_MODELS_DIR="$PWD/data/pretrained/cifar_models"
export CIFAR10_DATA_DIR="$PWD/data/cifar10"
```

## 正式版本与工程目录的对应关系

| 正式版本 | 核心改动 | OOF Macro-F1 | 对应代码与结果 |
| --- | --- | ---: | --- |
| V1 三模型并行比较 | 比较自定义 CNN、冻结 ResNet18、冻结 DenseNet121，按 Macro-F1 选择 ResNet18 | 0.4893 | `iterations/iteration-01-three-model-comparison/compare_models.py`；`results/iteration-01-three-model-comparison/` |
| V2 优化冻结 ResNet18 | seed 从 3 增至 5，分类头训练上限从 150 增至 250 epochs | 0.4925 | `iterations/iteration-02-resnet18-optimized/final_predict.py`；`results/iteration-02-resnet18-optimized/` |
| V3 RepVGG-A0 微调 + TTA | 筛选 CIFAR-10 预训练骨干，冻结浅层并微调 stage3、stage4 与分类头 | 0.6602 | `iterations/iteration-03-repvgg-finetuned/`；`results/iteration-03-repvgg-finetuned/` |

版本名称与指标同时汇集在 [results/iterations.json](results/iterations.json)。该文件只列出 V1、V2、V3；零训练直接预测和未采用尝试另列字段，不参与版本编号。

## 三个正式版本

### V1：三模型并行比较

`iterations/iteration-01-three-model-comparison/compare_models.py` 让自定义 CNN、冻结 ImageNet ResNet18 与冻结 ImageNet DenseNet121 使用同一分层 5 折切分，每折平均 3 个 seed 的概率，再以 OOF Macro-F1 选择模型。自定义 CNN 的结果为 Macro-F1 0.4125、Accuracy 0.5265；ResNet18 为 0.4893、0.6190；DenseNet121 为 0.4748、0.6217。

虽然 DenseNet121 的 Accuracy 略高于 ResNet18，但主指标 Macro-F1 低 0.0145，因此未采用。它是 V1 内的第三个候选，不单独构成新版本。运行入口：

```bash
python iterations/iteration-01-three-model-comparison/compare_models.py
```

输出写入 `results/iteration-01-three-model-comparison/`，包括 `model_comparison.json`、混淆矩阵和模型对比图。

### V2：优化冻结 ResNet18

`iterations/iteration-02-resnet18-optimized/final_predict.py` 保留冻结 ResNet18 特征和 MLP 分类头，将 seed 数由 3 增至 5，把训练上限由 150 增至 250 epochs，仍使用类别加权交叉熵、AdamW、余弦退火和按验证 Macro-F1 早停。OOF Macro-F1 从 0.4893 提高到 0.4925，Accuracy 保持 0.6190，折间 F1 均值与标准差改善为 0.4812 ± 0.0561。

```bash
python iterations/iteration-02-resnet18-optimized/final_predict.py
```

脚本提取全部训练与测试特征，用 5 个 seed 训练分类头并平均测试概率，输出到 `results/iteration-02-resnet18-optimized/`。

同一版本目录的 `finetune.py` 记录 layer4 微调的失败尝试：解冻 ResNet18 layer4、使用随机裁剪翻转、类别权重和标签平滑后，OOF Macro-F1 仅为 0.3631。它是供对照实验使用的函数库，不单独生成正式版本。

### V3：CIFAR-10 预训练 RepVGG-A0 微调与 TTA

V2 的增益只有 0.0032，说明继续增加 seed 或训练分类头的收益有限。V3 先对 `chenyaofo/pytorch-cifar-models` 的 ResNet56、ResNet32、RepVGG-A0 做零训练直接预测，其 Macro-F1 分别为 0.4056、0.3980、0.4449，选择 RepVGG-A0 后再微调。

微调时冻结 stage0 至 stage2，只更新 stage3、stage4 与 linear 分类头；使用分层学习率、类别加权交叉熵、标签平滑 0.1、RandomCrop(32, padding=4)、水平翻转、2 epochs、每折 3 个 seed 平均与水平翻转 TTA。部分层微调但不用 TTA 时，OOF Macro-F1 为 0.6267；加入 TTA 后提高到 0.6602，OOF Accuracy 为 0.7751，较 V2 的 Macro-F1 提高 0.1677。

按顺序运行：

```bash
python iterations/iteration-03-repvgg-finetuned/evaluate_pretrained_cifar.py
python iterations/iteration-03-repvgg-finetuned/finetune_repvgg.py
python iterations/iteration-03-repvgg-finetuned/final_predict_repvgg.py
```

三个脚本分别输出零训练筛选、五折微调评估和最终全量重训提交，文件均平铺在 `results/iteration-03-repvgg-finetuned/`。`final_predict_repvgg.py` 在全部训练图上重训 3 个 seed，测试时对原图和水平翻转图求 logits 平均。

## 未采用尝试与对照实验

`experiments/traditional-and-cnn-exploration/` 保存早期传统机器学习基线与自定义 CNN 探索，入口为 `run_analysis.py`。它用于数据处理与基线探索，没有形成新的正式版本。

`experiments/densenet121-backbone-attempt/` 保存 DenseNet121 候选的支撑代码。DenseNet121 的严格结果已包含在 V1 的三模型比较中，该目录不再设置独立入口，也不占用版本编号。

以下尝试均未超过相应正式基线，因此只保留为负结果：

| 方案 | OOF Macro-F1 | 结论 |
| --- | ---: | --- |
| 冻结 ResNet18 + 水平翻转 TTA（3 seed） | 0.4689 | 低于 0.4893 |
| 冻结 ResNet18 + 水平翻转 TTA（5 seed） | 0.4805 | 低于 V2 的 0.4925 |
| 冻结 ResNet18 + 翻转特征增强与 TTA | 0.4422 | 特征加倍后下降 |
| 微调 ResNet18 layer4 | 0.3631 | 极小样本下过拟合明显 |
| CIFAR-10 少数类补充 | 0.4442 | 域差异导致下降 |

## 重建图表与简版报告

已有结果时可运行：

```bash
python iterations/iteration-03-repvgg-finetuned/plot_extra.py
python iterations/iteration-03-repvgg-finetuned/plot_iterations.py
python iterations/iteration-03-repvgg-finetuned/generate_report.py
python iterations/iteration-03-repvgg-finetuned/generate_word_report.py
```

前两个脚本在 V3 结果目录生成逐类 F1、正式版本 Macro-F1 对比等图表。后两个脚本读取 `results/iterations.json` 和已有 JSON 结果，在 `results/` 根层生成简版 PDF/Word 报告。整合后的完整报告及本 README 是版本口径的主要依据。

## 评价口径与完整报告

主指标为 OOF Macro-F1，即 10 个类别 F1 的算术平均；Accuracy 为辅助指标，另外记录折间均值、标准差、逐类 F1 和混淆矩阵。所有正式版本均以分层 5 折形成 OOF，测试标签不参与训练或版本选择。

完整数据长尾分析、三版动机、失败尝试、逐类误差与表格见仓库根目录的 [实验三完整报告](../../实验三完整报告.docx)。
