# 数据分析方法实验代码仓库

本目录包含《数据分析方法》课程的四个完整实验，覆盖表格分类、图像分类和多步时序回归三类任务。四个实验彼此独立，均采用“实验目录—迭代源码—对应结果—独立 README”的组织方式，既保留可复现代码，也保留已落盘的实际运行结果。

如果只需要运行某个实验，请先进入对应目录阅读其独立 README；本文档用于说明整个仓库的结构、实验关系、公共约定和推荐入口。

## 实验总览

| 实验目录 | 任务 | 数据类型 | 主要指标 | 正式迭代数 | 最终代表结果 |
| --- | --- | --- | --- | ---: | --- |
| `lab01-titanic-logistic-regression` | Titanic 数据清洗与生存预测 | 表格二分类 | Accuracy、F1 | 2 | CV Accuracy 0.8348；教师端 Accuracy 82.29% |
| `lab02-titanic-knn-and-ann` | Titanic KNN 与手写神经网络 | 表格二分类 | Accuracy、F1 | 2 | 类别加权 ANN Accuracy 0.8139、F1 0.7279 |
| `lab03-long-tail-image-classification` | 长尾图像分类 | 32×32 RGB 图像 | OOF Macro-F1 | 3 | RepVGG-A0 微调 + TTA，OOF Macro-F1 0.6602 |
| `lab04-transformer-oil-temperature-forecast` | 未来 96 小时油温预测 | 多变量时序回归 | MSE、RMSE、MAE | 4 | v4 元 MLP 嵌套 OOF MSE 0.642397；教师端正式成绩仅到 v2 |

## 仓库结构

```text
code/
├── README.md                              # 仓库总览
├── lab01-titanic-logistic-regression/
│   ├── README.md
│   ├── requirements.txt
│   ├── data/
│   ├── iterations/
│   └── results/
├── lab02-titanic-knn-and-ann/
│   ├── README.md
│   ├── requirements.txt
│   ├── data/
│   ├── iterations/
│   └── results/
├── lab03-long-tail-image-classification/
│   ├── README.md
│   ├── requirements.txt
│   ├── data/
│   ├── iterations/
│   ├── experiments/
│   └── results/
└── lab04-transformer-oil-temperature-forecast/
    ├── README.md
    ├── requirements.txt
    ├── data/
    ├── iterations/
    └── results/
```

各实验目录用途一致：

- `data/`：教师提供的原始数据、样例、说明文件或课件。实验过程不修改原始数据。
- `iterations/`：按 `iteration-XX-说明/` 命名的正式迭代源码，编号越大表示越新的正式方案。
- `results/`：与正式迭代同名的结果目录，保存指标、图表、预测、模型或提交文件。
- `requirements.txt`：该实验可独立安装的 Python 依赖。
- `README.md`：该实验的数据、方法、复现命令和结果说明。

实验三额外保留 `experiments/`。该目录只放未进入正式迭代路线的基线探索和未采用尝试，不与 `iterations/` 混用编号。

## 环境安装

四个实验使用了不同阶段的 Python 与深度学习依赖，建议每个实验使用独立虚拟环境，不在公共环境混装依赖。Linux/macOS 的命令如下，Windows PowerShell 可使用 `.venv\Scripts\Activate.ps1` 激活：

```bash
cd code/lab01-titanic-logistic-regression
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

更换实验时，只需将 `cd` 后的目录替换为 `lab02-titanic-knn-and-ann`、`lab03-long-tail-image-classification` 或 `lab04-transformer-oil-temperature-forecast`，再重复建环境和安装依赖。

归档运行环境分别为：

| 实验 | 存档环境摘要 |
| --- | --- |
| 实验一 | Python 3.10.21、NumPy 2.2.6、scikit-learn 1.7.2 |
| 实验二 | 第一迭代使用 Python 3.10.21；第二迭代使用 Python 3.13.14、NumPy 2.5.5、scikit-learn 1.9.1 |
| 实验三 | Python 3.13.14、PyTorch、torchvision，主要在本机 CPU 运行 |
| 实验四 | Python 3.10、NumPy、SciPy、LightGBM、PyTorch；强主干训练使用 Apple MPS，也可指定 CPU |

仓库根目录的 `.gitignore` 已排除 `.venv`、`__pycache__`、系统文件，以及实验三下载的 CIFAR-10 和预训练权重缓存。这些缓存不应作为源码上传。

## 公共复现约定

1. **结果目录与源码迭代一一对应。** `iterations/iteration-XX-name/` 的正式输出写入 `results/iteration-XX-name/`，不在结果目录中另造一套版本编号。
2. **正式迭代与尝试分开。** 只有进入后续正式路线的方案才占用 `iteration` 编号。实验三的 DenseNet121 支撑目录、传统基线探索和未采用方案的负结果放在 `experiments/`。
3. **测试标签不参与训练或选择。** 实验一、二、三的标准化、填补、超参数和阈值选择均在训练集或折内完成；实验四以固定折分计算严格 OOF。
4. **存档结果优先。** 仓库已经包含实际运行的 JSON、CSV、图表、预测矩阵或模型检查点。完整重训会覆盖相应输出，且耗时可能较长；只检查结果或重建提交时应先阅读对应 README 中的快速入口。
5. **区分本地验证与教师端成绩。** OOF、CV、留出集与教师端测试成绩分别标注，不把本地验证值写成正式测试成绩。

## 实验一：Titanic 数据处理与逻辑回归

完整说明见 [实验一 README](lab01-titanic-logistic-regression/README.md)。

### 任务与数据

根据教师提供的污染版 Titanic 数据预测乘客是否幸存。训练集 445 条、测试集 446 条；原始字段包含格式不统一、异常值、极端值和缺失值。实验先逐列清洗，再用训练集统计量完成分组中位数或众数填补，构造家庭规模、是否独行、人均票价、客舱甲板等特征，并对类别变量做 One-Hot、数值变量做标准化。

逻辑回归及 BGD、SGD、Mini-batch GD 的训练过程使用 NumPy 实现；评价指标为 Accuracy、Precision、Recall 和 F1，模型选择以交叉验证 Accuracy 为主。

### 两个正式迭代

| 迭代 | 核心改动 | 关键结果 |
| --- | --- | --- |
| `iteration-01-fixed-threshold-baseline` | 固定学习率、固定轮数和统一 0.5 阈值；比较 BGD、SGD、Mini-batch GD 并等权平均提交 | 训练集 Accuracy 约 0.802–0.807，F1 约 0.730–0.736 |
| `iteration-02-cv-threshold-optimized` | 扩展特征与清洗；重复分层交叉验证；搜索学习率、轮数、正则化、批量大小和衰减；折内搜索阈值；1-SE 规则选模 | BGD 阈值 0.55；CV Accuracy 0.8348；教师端 Accuracy 82.29% |

运行入口：

```bash
cd code/lab01-titanic-logistic-regression
python iterations/iteration-01-fixed-threshold-baseline/train_logistic_regression_baseline.py
python iterations/iteration-02-cv-threshold-optimized/train_logistic_regression.py
```

结果位于 `results/iteration-01-fixed-threshold-baseline/` 与 `results/iteration-02-cv-threshold-optimized/`，包括清洗数据、损失曲线、参数搜索表、训练指标、预测摘要及 `submit*.txt`。最终提交是 `results/iteration-02-cv-threshold-optimized/submit.txt`。

## 实验二：Titanic KNN 与手写神经网络

完整说明见 [实验二 README](lab02-titanic-knn-and-ann/README.md)。

### 任务与数据

在同一套清洗和特征工程下比较 K 近邻与纯 NumPy 手写前馈神经网络。KNN 只比较 `k=3、5、7、11`，使用欧氏距离与 uniform 权重；ANN 结构固定为输入层、16 个 ReLU 隐单元、8 个 ReLU 隐单元和 1 个 Sigmoid 输出，未调用 `MLPClassifier`。两种模型均记录 Accuracy、Precision、Recall、F1 与必要耗时。

### 两个正式迭代

| 迭代 | 核心改动 | 关键结果 |
| --- | --- | --- |
| `iteration-01-baseline` | 普通二元交叉熵，正负类权重均为 1；完成 KNN 与 ANN 基线对照 | 最佳 KNN：`k=11`，Accuracy 0.8049、F1 0.7238；最佳 ANN：`lr=0.1`，Accuracy 0.8072、F1 0.7226 |
| `iteration-02-class-weighted-ann` | 只加权 ANN 的正类损失，权重 1.30；其余结构、初始化、学习率网格、KNN 和评价流程保持不变 | 最佳 ANN 仍为 `lr=0.1`，Accuracy 0.8139、Precision 0.8284、Recall 0.6491、F1 0.7279 |

运行入口：

```bash
cd code/lab02-titanic-knn-and-ann
python iterations/iteration-01-baseline/train_knn_ann.py
python iterations/iteration-02-class-weighted-ann/train_knn_ann.py
```

第一迭代结果保存损失曲线与 KNN、ANN 混淆矩阵；第二迭代结果额外保存 `ann_results.csv`、`knn_results.csv`、`v2_summary.json`、`report_v2.md` 和对应图表，均在 `results/` 下与迭代同名的目录中。

## 实验三：长尾图像分类

完整说明见 [实验三 README](lab03-long-tail-image-classification/README.md)。

### 任务与数据

根据 32×32 RGB 图像完成 10 类分类，训练集和测试集各 378 张。训练集呈明显长尾分布，最大类 automobile 有 100 张，最小类 horse 仅 8 张，因此主指标为类别等权的 OOF Macro-F1，而非只偏向大类别的 Accuracy。所有正式方案采用分层 5 折交叉验证、固定 `cv_seed=42`，并区分多随机种子平均与集成预测。

### 三个正式迭代

| 迭代 | 核心改动 | OOF Macro-F1 | 对应正式版本 |
| --- | --- | ---: | --- |
| `iteration-01-three-model-comparison` | 并行比较自定义 CNN、冻结 ImageNet ResNet18 和冻结 ImageNet DenseNet121，按 Macro-F1 选择主干 | 0.4893 | V1 初版基线 |
| `iteration-02-resnet18-optimized` | 保留冻结 ResNet18 特征与 MLP 头；seed 从 3 增至 5，分类头训练上限从 150 增至 250 epochs | 0.4925 | V2 优化冻结 ResNet18 |
| `iteration-03-repvgg-finetuned` | 筛选 CIFAR-10 预训练骨干；冻结 RepVGG-A0 浅层，微调 stage3、stage4 与分类头，并加入水平翻转 TTA | 0.6602 | V3 最终方案 |

三个正式迭代的主要入口：

```bash
cd code/lab03-long-tail-image-classification

# V1：三模型比较
python iterations/iteration-01-three-model-comparison/compare_models.py

# V2：冻结 ResNet18 全量重训与预测
python iterations/iteration-02-resnet18-optimized/final_predict.py

# V3：骨干直接评测 → 五折微调 → 全量重训提交
python iterations/iteration-03-repvgg-finetuned/evaluate_pretrained_cifar.py
python iterations/iteration-03-repvgg-finetuned/finetune_repvgg.py
python iterations/iteration-03-repvgg-finetuned/final_predict_repvgg.py
```

主要结果和提交：

- 三个版本的完整指标汇总在 `results/iterations.json`。
- V1 结果在 `results/iteration-01-three-model-comparison/`，含三模型比较 JSON、混淆矩阵和对比图。
- V2 结果在 `results/iteration-02-resnet18-optimized/`。
- V3 最终提交为 `results/iteration-03-repvgg-finetuned/submission.csv`；同目录还保存零训练筛选、微调前后指标、逐类 F1、混淆矩阵和测试概率。
- `experiments/traditional-and-cnn-exploration/` 与 `experiments/densenet121-backbone-attempt/` 只保存探索和支撑代码，不是正式迭代。

首次运行迁移学习会下载 ImageNet 权重；运行 V3 还会下载 `chenyaofo/pytorch-cifar-models` 的 CIFAR-10 预训练缓存。相关缓存默认位于 `data/` 下并被版本控制忽略，也可以用 `CIFAR_MODELS_DIR` 与 `CIFAR10_DATA_DIR` 改写位置。完整数据和模型说明见实验三独立 README。

## 实验四：未来 96 小时油温预测

完整说明见 [实验四 README](lab04-transformer-oil-temperature-forecast/README.md)。

### 任务与数据

每条样本给出过去 168 小时、6 个变量的调度计划，要求预测未来 96 小时油温。输入不包含历史油温，模式字段中的 0 表示沿用上一有效模式，因此模型需要先做因果模式解码，再学习热惯性与多尺度动态。训练集形状为 `(13673, 168, 6) → (13673, 96)`，测试集为 3389 条。正式评分指标为 MSE，RMSE、MAE、残差自相关和逐折误差用于诊断。

### 四个正式迭代

| 迭代 | 核心方法 | 验证结果 | 正式状态 |
| --- | --- | --- | --- |
| `iteration-01-baseline` | 模式前向填充、多尺度 EMA、GRU-A、GRU-B、完整滞后核及固定权重融合 | 本地留出 RMSE 0.8289；教师端正式 MSE 0.6485 | 已有教师端成绩 |
| `iteration-02-oof-framework` | 固定随机 5 折 OOF 框架；线性滞后核、LightGBM、TCN、残差状态模型、宽 GRU、双主干状态模型及 MSE 元融合 | 教师端正式 MSE 0.6293 | 已有教师端成绩 |
| `iteration-03-state-models` | `state_on_w96` 与双主干 `state_dual` 残差状态模型，并逐折计算严格 OOF 元融合 | 版本级 OOF MSE 0.644156；`state_dual` 单模型 OOF MSE 0.657513 | 已保存候选提交，尚无教师端反馈 |
| `iteration-04-adaptive-meta-mlp` | 在线性元融合上加入受限的零初始化残差 MLP，使用嵌套外层 5 折拟合 | 嵌套 OOF MSE 从 0.644156 降至 0.642397 | 最终候选，尚无教师端反馈 |

实验四的完整重训通常需要较长时间。第一版和最终提交重建入口为：

```bash
cd code/lab04-transformer-oil-temperature-forecast

# 从零重训 v1；Apple MPS 环境按独立 README 选择设备参数
python iterations/iteration-01-baseline/oil_temperature_forecast.py

# 已有元模型检查点时，直接重建最终候选提交
python iterations/iteration-04-adaptive-meta-mlp/make_submission.py
```

第二至第四迭代完整的“固定折分—逐折训练—OOF 聚合—全量训练—元模型”命令见实验四独立 README。主要交付文件如下：

- `results/iteration-01-baseline/submission.csv`：v1 提交。
- `results/iteration-02-oof-framework/submission_v2_mse.csv`：v2 候选提交。
- `results/iteration-03-state-models/submission_v3_mse.csv`：v3 候选提交。
- `results/iteration-04-adaptive-meta-mlp/submission_v4_mse.csv`：v4 最终候选提交。
- `results/iteration-04-adaptive-meta-mlp/meta_summary.json`：嵌套 OOF、逐折指标和最终权重。

不要把 v3、v4 的本地 OOF MSE 写成教师端正式成绩；目前有教师端正式成绩的仍只有 v1 和 v2。

## 结果口径速查

| 实验 | 主要对照 | 最终本地指标 | 教师端正式指标 |
| --- | --- | --- | --- |
| 实验一 | 固定阈值 BGD/SGD/Mini-batch 基线 → 交叉验证、参数和阈值优化 | 最终 BGD CV Accuracy 0.8348 | Accuracy 82.29% |
| 实验二 | 未加权 ANN/KNN → 正类权重 1.30 的 ANN | ANN Accuracy 0.8139、F1 0.7279 | 实验报告记录为测试集评价 |
| 实验三 | 自定义 CNN → 冻结 ResNet18 → RepVGG-A0 微调与 TTA | OOF Macro-F1 0.6602、Accuracy 0.7751 | 测试标签未公开，只有提交文件 |
| 实验四 | 固定权重 GRU/滞后核 → OOF 融合 → 状态模型 → 元 MLP | v4 嵌套 OOF MSE 0.642397 | v1 0.6485、v2 0.6293；v3/v4 待反馈 |

## 建议阅读顺序

1. 先看本页“实验总览”确定要复现的实验。
2. 进入对应实验目录阅读独立 README，核对数据文件、运行环境和命令。
3. 打开 `results/iterations.json`（实验三）或对应迭代目录下的 `summary.json`、`v2_summary.json` 等文件核对指标。
4. 只有需要重新生成结果时才运行训练脚本；如果只是展示或验证提交格式，优先使用已有结果或 README 中的快速入口。

工作区根目录中的整合报告为 `../数据分析方法期末实验报告.docx`；实验三和实验四还分别保留了 `../实验三完整报告.docx` 与 `../实验四.docx`。报告用于解释方法与实验结论，实际指标和提交路径以本代码仓库中的存档结果为准。
