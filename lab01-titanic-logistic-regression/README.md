# 实验一：Titanic 数据清洗与逻辑回归

本实验对教师提供的污染版 Titanic 数据进行清洗、特征构造和生存预测。报告保留两个正式版本：固定阈值逻辑回归基线，以及采用交叉验证、参数搜索和折内阈值选择的优化版。源码直接放在两个迭代目录中，结果按迭代平铺。

## 目录与输入

```text
lab01-titanic-logistic-regression/
├── README.md
├── requirements.txt
├── data/
│   ├── titanic_student_train_polluted.csv
│   ├── titanic_student_test_polluted.csv
│   ├── submit_sample.txt
│   └── 数据分析方法20261012-实验_titanic数据处理与逻辑回归.pptx
├── iterations/
│   ├── iteration-01-fixed-threshold-baseline/
│   │   └── train_logistic_regression_baseline.py
│   └── iteration-02-cv-threshold-optimized/
│       └── train_logistic_regression.py
└── results/
    ├── iteration-01-fixed-threshold-baseline/
    └── iteration-02-cv-threshold-optimized/
```

输入为 [训练集](data/titanic_student_train_polluted.csv)、[测试集](data/titanic_student_test_polluted.csv) 和 [提交样例](data/submit_sample.txt)。课程说明为 [实验一课件](data/数据分析方法20261012-实验_titanic数据处理与逻辑回归.pptx)，依赖见 [requirements.txt](requirements.txt)。

## 环境与安装

归档报告记录的两个版本运行环境为 Python 3.10.21、NumPy 2.2.6、scikit-learn 1.7.2；当前 `requirements.txt` 给出可安装的最低版本。随机种子固定为 `42`。

以下命令均在实验主目录执行（在仓库根目录先执行 `cd code/lab01-titanic-logistic-regression`）：

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 迭代与运行

### Iteration 01 — 固定阈值逻辑回归基线

[训练脚本](iterations/iteration-01-fixed-threshold-baseline/train_logistic_regression_baseline.py)完成列名与异常值清洗、分组中位数填补、FamilySize/IsAlone/FarePerPerson 等派生特征、One-Hot 编码和训练集标准化的 StandardScaler。模型以 NumPy 实现逻辑回归，并比较 BGD、SGD 和 Mini-batch GD；三者使用固定 0.5 阈值，再对概率等权平均生成 `submit.txt`。

运行：

```bash
python iterations/iteration-01-fixed-threshold-baseline/train_logistic_regression_baseline.py
```

实际结果的指标在训练日志与报告中给出：BGD 训练集 Accuracy 0.8022、F1 0.7301；SGD 为 0.8067、0.7362；Mini-batch GD 为 0.8022、0.7333。该版本尚未在交叉验证内选择超参数和阈值。

输出直接写入 [results/iteration-01-fixed-threshold-baseline/](results/iteration-01-fixed-threshold-baseline/)：清洗后的 CSV、损失曲线 `loss_curves.png`、各优化器的 `submit_*.txt` 和融合提交 `submit.txt`。

### Iteration 02 — 交叉验证与阈值优化版

[训练脚本](iterations/iteration-02-cv-threshold-optimized/train_logistic_regression.py)在相同任务上加入参数网格和重复分层 5 折交叉验证。BGD 与 Mini-batch GD 重复 2 次，SGD 重复 1 次；每个验证折在 0.30–0.70 内按 0.01 搜索 Accuracy 最优阈值，以各次折内阈值的中位数作为推荐阈值。模型选择同时使用 1-SE 规则，并在多个候选并列时按 BGD、Mini-batch GD、SGD 的优先级选择。

运行：

```bash
python iterations/iteration-02-cv-threshold-optimized/train_logistic_regression.py
```

实际结果中，最佳 CV Accuracy 为 Mini-batch GD 0.8360、BGD 0.8348、SGD 0.8270。依据 1-SE 和优先级规则，最终提交选择 BGD 及阈值 0.55；最终归档的教师端测试集 Accuracy 为 82.29%，BGD 的 CV Accuracy 为 83.48%。

输出直接写入 [results/iteration-02-cv-threshold-optimized/](results/iteration-02-cv-threshold-optimized/)：`param_search_results.csv` 保存 440 组参数搜索，`train_metrics_summary.csv` 保存训练指标，`test_predict_summary.csv` 保存阈值与预测正例数，`loss_curves.png` 保存训练曲线，四个 `submit*.txt` 为测试预测，`submit.txt` 为最终 BGD 提交。

## 评价指标与报告

分类指标为 Accuracy、Precision、Recall 和 F1-Score；模型选择以交叉验证 Accuracy 为主。两个版本均固定 `np.random.seed(42)`，交叉验证切分使用 `random_state=42`。训练集评价、CV 指标和教师端测试成绩分别报告，不能将训练集提升直接解释为测试集提升。

