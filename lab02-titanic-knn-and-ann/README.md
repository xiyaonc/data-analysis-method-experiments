# 实验二：Titanic KNN 与手写神经网络

本实验在同一套数据清洗和特征工程下比较 KNN 与纯 NumPy 手写的前馈神经网络。保留两个正式迭代：第一版为未加权 KNN/ANN 基线；第二版只对 ANN 的二元交叉熵加入温和正类权重，用于对照类别不平衡的影响。KNN、网络结构、学习率网格和评价流程保持不变。

## 目录与输入

```text
lab02-titanic-knn-and-ann/
├── README.md
├── requirements.txt
├── data/
│   ├── titanic_student_train_polluted.csv
│   ├── titanic_student_test_polluted.csv
│   ├── titanic_teacher_test_ground_truth.csv
│   └── 数据分析方法20261102-实验二_titanic的KNN与神经网络.pptx
├── iterations/
│   ├── iteration-01-baseline/train_knn_ann.py
│   └── iteration-02-class-weighted-ann/train_knn_ann.py
└── results/
    ├── iteration-01-baseline/
    └── iteration-02-class-weighted-ann/
```

脚本从 `data/` 读取 [训练集](data/titanic_student_train_polluted.csv)、[污染测试集](data/titanic_student_test_polluted.csv) 和仅用于最终评价的 [教师测试真值](data/titanic_teacher_test_ground_truth.csv)。依赖见 [requirements.txt](requirements.txt)，课程说明见 [实验二课件](data/数据分析方法20261102-实验二_titanic的KNN与神经网络.pptx)。

## 环境与安装

报告记录第一迭代的运行环境为 Python 3.10.21、NumPy 2.2.6、scikit-learn 1.7.2；第二迭代为 Python 3.13.14、NumPy 2.5.5、scikit-learn 1.9.1。两个版本均固定 `SEED=42`。

在实验主目录（仓库根目录下的 `code/lab02-titanic-knn-and-ann`）执行：

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 数据流程

两个迭代共享相同流程：解析 Pclass、Sex、Embarked、Age、Fare、Cabin 的污染值；数值列只在训练集拟合填补统计量；派生 FamilySize、IsAlone，提取 Deck 与 HasCabin；对类别列做 One-Hot，对数值列用 StandardScaler。测试标签不参与清洗、填补、标准化或参数更新。

ANN 的输入层、16 个 ReLU 隐单元、8 个 ReLU 隐单元和 1 个 Sigmoid 输出均由 NumPy 手写；前向传播、二元交叉熵和反向传播没有调用 `MLPClassifier`。两个版本都只运行教师要求的 `lr=0.1、0.01、0.001、0.0001`，KNN 都只运行 `k=3、5、7、11`、欧氏距离和 uniform 权重。

## 迭代与运行

### Iteration 01 — 未加权基线

运行 [第一版脚本](iterations/iteration-01-baseline/train_knn_ann.py)：

```bash
python iterations/iteration-01-baseline/train_knn_ann.py
```

基线 ANN 使用正负类权重均为 1 的二元交叉熵。按 Accuracy 优先，最佳 KNN 为 `k=11`，Accuracy 0.8049、F1 0.7238；最佳 ANN 为 `lr=0.1`，Accuracy 0.8072、F1 0.7226。

输出平铺在 [results/iteration-01-baseline/](results/iteration-01-baseline/)：`loss_curves.png`、`knn_confusion_matrix.png`、`ann_confusion_matrix.png`，以及重新运行时生成的 `report.md`、`knn-and-ann-report.pdf`。Markdown 中的损失曲线使用同目录相对地址 `loss_curves.png`。

### Iteration 02 — 类别加权手写 ANN

第二版面对训练集中正类 171 条、负类 274 条的轻微不平衡，仅把 ANN 的正类损失权重设为

```text
w_pos = round(1 + 0.5 * (274 / 171 - 1), 2) = 1.30
```

负类权重仍为 1.0，反向传播梯度按同一权重缩放。网络、初始化规则、2000 轮全批量梯度下降、梯度裁剪、0.5 阈值、四组学习率、KNN 和数据流程全部不变。

运行 [第二版脚本](iterations/iteration-02-class-weighted-ann/train_knn_ann.py)：

```bash
python iterations/iteration-02-class-weighted-ann/train_knn_ann.py
```

按 Accuracy 优先，最佳 ANN 仍为 `lr=0.1`：Accuracy 0.8139、Precision 0.8284、Recall 0.6491、F1 0.7279，比第一迭代最佳 ANN 分别提高 Accuracy 0.67 个百分点、F1 0.53 个百分点。未改动的 KNN 对照仍为 `k=11`、Accuracy 0.8049、F1 0.7238。

输出平铺在 [results/iteration-02-class-weighted-ann/](results/iteration-02-class-weighted-ann/)：`ann_results.csv`、`knn_results.csv`、`v2_summary.json`、`report_v2.md`、`loss_curves.png` 和两个混淆矩阵图片。`report_v2.md` 中的图片也使用同目录相对地址。

## 评价指标与报告

主要指标为 Accuracy，同时记录 Precision、Recall、F1-Score 和 KNN 预测耗时。两个版本按 Accuracy 选择最佳配置，并对少数类表现作辅助解释。加权 Loss 与未加权 Loss 的尺度不同，不直接跨版本比较。
