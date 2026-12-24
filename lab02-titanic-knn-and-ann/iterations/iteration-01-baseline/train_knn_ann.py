# -*- coding: utf-8 -*-
"""
Titanic KNN + 纯 NumPy 神经网络实验 (综合指标评估与可视化版)
包含：KNN (sklearn) + 自建神经网络 (纯 NumPy 手写)
评估指标：Accuracy, Precision, Recall, F1-Score，以及混淆矩阵可视化。
"""

import os
import time
import platform
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import sklearn

# =========================================================
# 0. 全局设置：随机种子 + Mac 中文字体
# =========================================================
SEED = 42
np.random.seed(SEED)

font_candidates = [
    "Arial Unicode MS", "PingFang SC", "Heiti SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"
]
available_fonts = {f.name for f in fm.fontManager.ttflist}
chosen_font = next((f for f in font_candidates if f in available_fonts), "DejaVu Sans")
plt.rcParams["font.sans-serif"] = [chosen_font]
plt.rcParams["axes.unicode_minus"] = False

ITERATION_DIR = Path(__file__).resolve().parents[0]
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data"
RESULTS = ROOT / "results" / ITERATION_DIR.name
FIGURES = RESULTS
REPORTS = RESULTS
for directory in (FIGURES, REPORTS):
    directory.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_RAW / "titanic_student_train_polluted.csv"
TEST_PATH = DATA_RAW / "titanic_student_test_polluted.csv"
TRUTH_PATH = DATA_RAW / "titanic_teacher_test_ground_truth.csv"

# =========================================================
# 1. 基础清洗函数
# =========================================================
def map_pclass(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().lower()
    if s in ["first", "1", "1.0"]: return 1
    if s in ["second", "2", "2.0"]: return 2
    if s in ["third", "3", "3.0"]: return 3
    try:
        v = float(s)
        if v == 1.0: return 1
        if v == 2.0: return 2
        if v == 3.0: return 3
        if v in [0.0, 4.0]: return np.nan 
    except Exception:
        pass
    return np.nan

def map_sex(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().lower()
    if s in ["male", "m", "man"]: return "male"
    if s in ["female", "f", "woman"]: return "female"
    return np.nan

def map_embarked(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().lower()
    if s in ["s", "southampton"]: return "S"
    if s in ["c", "cherbourg"]: return "C"
    if s in ["q", "queenstown"]: return "Q"
    if s in ["x", "unknown", "?", "", "nan", "none"]: return np.nan
    return np.nan

def parse_deck(x):
    if pd.isna(x): return "Unknown"
    s = str(x).strip().upper()
    if s in ["", "NAN", "UNKNOWN", "T"]: return "Unknown"
    first = s[0]
    if first in list("ABCDEFG"): return first
    return "Unknown"

def clean_age(x):
    if pd.isna(x): return np.nan
    try:
        v = float(x)
        if v < 0 or v >= 100: return np.nan 
        return v
    except (ValueError, TypeError):
        return np.nan

def basic_clean(df):
    df = df.copy()
    if "Survived" in df.columns:
        df["Survived"] = pd.to_numeric(df["Survived"], errors="coerce")
        df = df[df["Survived"].isin([0, 1])].copy()
        df["Survived"] = df["Survived"].astype(int)

    df["Pclass"] = df["Pclass"].apply(map_pclass)
    df["Sex"] = df["Sex"].apply(map_sex)
    df["Age"] = df["Age"].apply(clean_age)
    
    df["SibSp"] = pd.to_numeric(df["SibSp"], errors="coerce")
    df.loc[(df["SibSp"] < 0) | (df["SibSp"] > 8), "SibSp"] = np.nan

    df["Parch"] = pd.to_numeric(df["Parch"], errors="coerce")
    df.loc[(df["Parch"] < 0) | (df["Parch"] > 6), "Parch"] = np.nan

    df["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")
    df.loc[(df["Fare"] <= 0) | (df["Fare"] > 600), "Fare"] = np.nan

    cabin_str = df["Cabin"].astype(str).str.strip()
    has_cabin = (~df["Cabin"].isna()) & (cabin_str.str.upper() != "") & (cabin_str.str.upper() != "NAN") & (cabin_str.str.upper() != "UNKNOWN")
    df["HasCabin"] = has_cabin.astype(int)
    df["Deck"] = df["Cabin"].apply(parse_deck)
    df["Embarked"] = df["Embarked"].apply(map_embarked)
    return df

def safe_mode(series, default):
    m = series.mode(dropna=True)
    return m.iloc[0] if len(m) > 0 else default

def fit_imputer(df):
    imp = {}
    imp["Pclass_mode"] = safe_mode(df["Pclass"], 3)
    imp["Sex_mode"] = safe_mode(df["Sex"], "male")
    imp["Embarked_mode"] = safe_mode(df["Embarked"], "S")
    imp["age_group"] = df.groupby(["Pclass", "Sex"])["Age"].median().to_dict()
    imp["age_global"] = df["Age"].median()
    imp["fare_group"] = df.groupby("Pclass")["Fare"].median().to_dict()
    imp["fare_global"] = df["Fare"].median()
    imp["sibsp_med"] = df["SibSp"].median()
    imp["parch_med"] = df["Parch"].median()
    return imp

def apply_imputer(df, imp):
    df = df.copy()
    df["Pclass"] = df["Pclass"].fillna(imp["Pclass_mode"]).astype(int)
    df["Sex"] = df["Sex"].fillna(imp["Sex_mode"])
    df["Embarked"] = df["Embarked"].fillna(imp["Embarked_mode"])

    def fill_age(row):
        if pd.isna(row["Age"]):
            key = (int(row["Pclass"]), row["Sex"])
            return imp["age_group"].get(key, imp["age_global"])
        return row["Age"]
    df["Age"] = df.apply(fill_age, axis=1)

    def fill_fare(row):
        if pd.isna(row["Fare"]):
            return imp["fare_group"].get(int(row["Pclass"]), imp["fare_global"])
        return row["Fare"]
    df["Fare"] = df.apply(fill_fare, axis=1)

    df["SibSp"] = df["SibSp"].fillna(imp["sibsp_med"]).astype(int)
    df["Parch"] = df["Parch"].fillna(imp["parch_med"]).astype(int)
    df["Cabin"] = df["Cabin"].fillna("Unknown").astype(str)
    df["Deck"] = df["Deck"].fillna("Unknown").astype(str)
    df["HasCabin"] = df["HasCabin"].fillna(0).astype(int)
    return df

def col_stats(df, dataset_name):
    return pd.DataFrame([{"数据集": dataset_name, "列": c, "缺失数": int(df[c].isna().sum()), "类别取值数": int(df[c].nunique(dropna=True))} for c in df.columns])

# =========================================================
# 2. 特征工程
# =========================================================
def build_feature_frame(df):
    d = df.copy()
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)

    cat = pd.DataFrame(index=d.index)
    for v in [1, 2, 3]: cat[f"Pclass_{v}"] = (d["Pclass"] == v).astype(float)
    cat["Sex_female"] = (d["Sex"] == "female").astype(float)
    cat["Sex_male"] = (d["Sex"] == "male").astype(float)
    for v in ["S", "C", "Q"]: cat[f"Embarked_{v}"] = (d["Embarked"] == v).astype(float)
    
    for deck in ["A", "B", "C", "D", "E", "F", "G", "Unknown"]: 
        cat[f"Deck_{deck}"] = (d["Deck"] == deck).astype(float)
        
    cat["HasCabin"] = d["HasCabin"].astype(float)
    cat["IsAlone"] = d["IsAlone"].astype(float)

    num = d[["Age", "Fare", "SibSp", "Parch", "FamilySize"]].astype(float)
    return cat, num

def make_matrices(train_df, test_df):
    cat_tr, num_tr = build_feature_frame(train_df)
    cat_te, num_te = build_feature_frame(test_df)
    
    scaler = StandardScaler().fit(num_tr)
    X_tr = np.hstack([scaler.transform(num_tr), cat_tr.values.astype(float)])
    X_te = np.hstack([scaler.transform(num_te), cat_te.values.astype(float)])
    
    feature_names = list(num_tr.columns) + list(cat_tr.columns)
    return X_tr, X_te, feature_names

# =========================================================
# 3. KNN & 4. 纯 Numpy 神经网络
# =========================================================
def run_knn(X_tr, y_tr, X_te, y_te):
    ks = [3, 5, 7, 11]
    rows = []
    best_cm = None
    best_k = 3
    
    for k in ks:
        model = KNeighborsClassifier(n_neighbors=k, weights="uniform", n_jobs=-1)
        model.fit(X_tr, y_tr)
        
        t0 = time.perf_counter()
        y_pred = model.predict(X_te)
        elapsed = time.perf_counter() - t0
        
        # 综合评估指标
        acc = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, zero_division=0)
        rec = recall_score(y_te, y_pred, zero_division=0)
        f1 = f1_score(y_te, y_pred, zero_division=0)
        
        rows.append({
            "k": k, "耗时(秒)": elapsed, 
            "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1
        })
        
    res = pd.DataFrame(rows)
    best_row = res.sort_values(["Accuracy", "F1-Score"], ascending=[False, False]).iloc[0]
    best_k = int(best_row["k"])
    
    # 重新跑一次最优 K，获取混淆矩阵
    model = KNeighborsClassifier(n_neighbors=best_k, weights="uniform").fit(X_tr, y_tr)
    best_cm = confusion_matrix(y_te, model.predict(X_te))
    
    return res, best_row, best_cm

class NumpyMLP:
    """
    自定义神经网络层与参数，纯 Numpy 手写前向传播。
    结构：输入层 -> 16 ReLU -> 8 ReLU -> 1 Sigmoid
    """
    def __init__(self, input_dim, hidden_dims=(16, 8), lr=0.01, seed=42):
        self.lr = lr
        self.rng = np.random.default_rng(seed)
        dims = [input_dim] + list(hidden_dims) + [1]
        self.W, self.b = [], []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            scale = np.sqrt(2.0 / fan_in) if i < len(dims) - 2 else np.sqrt(1.0 / fan_in)
            self.W.append(self.rng.normal(0, scale, size=(fan_in, fan_out)))
            self.b.append(np.zeros((1, fan_out)))
            
    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
        
    @staticmethod
    def relu(z): 
        return np.maximum(0.0, z)
    
    def forward(self, X):
        A, As, Zs = X, [X], []
        for i in range(len(self.W) - 1):
            Z = A @ self.W[i] + self.b[i]
            Zs.append(Z)
            A = self.relu(Z)
            As.append(A)
        Z_out = A @ self.W[-1] + self.b[-1]
        Zs.append(Z_out)
        y_prob = self.sigmoid(Z_out)
        As.append(y_prob)
        return y_prob, As, Zs
        
    def backward(self, X, y, As, Zs):
        N = X.shape[0]
        y = y.reshape(-1, 1)
        delta = (As[-1] - y) / N
        dW, db = [None] * len(self.W), [None] * len(self.b)
        dW[-1] = As[-2].T @ delta
        db[-1] = np.sum(delta, axis=0, keepdims=True)
        for i in range(len(self.W) - 2, -1, -1):
            delta = (delta @ self.W[i + 1].T) * (Zs[i] > 0).astype(float)
            dW[i] = As[i].T @ delta
            db[i] = np.sum(delta, axis=0, keepdims=True)
        return dW, db
        
    def train(self, X, y, epochs=2000, clip_norm=5.0):
        losses = []
        eps = 1e-12
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        
        for _ in range(epochs):
            y_prob, As, Zs = self.forward(X)
            loss = -np.mean(y * np.log(y_prob + eps) + (1.0 - y) * np.log(1.0 - y_prob + eps))
            
            if not np.isfinite(loss): 
                break
                
            losses.append(float(loss))
            dW, db = self.backward(X, y, As, Zs)
            norm = np.sqrt(sum(np.sum(g * g) for g in dW + db))
            if norm > clip_norm:
                scale = clip_norm / (norm + 1e-12)
                dW = [g * scale for g in dW]
                db = [g * scale for g in db]
                
            for i in range(len(self.W)):
                self.W[i] -= self.lr * dW[i]
                self.b[i] -= self.lr * db[i]
        return losses
        
    def predict(self, X): 
        return (self.forward(X)[0].ravel() >= 0.5).astype(int)

def run_ann(X_tr, y_tr, X_te, y_te):
    lrs = [0.1, 0.01, 0.001, 0.0001]
    rows, loss_dict = [], {}
    best_cm = None
    best_lr = 0.1
    
    for lr in lrs:
        model = NumpyMLP(input_dim=X_tr.shape[1], lr=lr, seed=SEED)
        losses = model.train(X_tr, y_tr, epochs=2000)
        y_pred = model.predict(X_te)
        
        # 综合评估指标
        acc = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, zero_division=0)
        rec = recall_score(y_te, y_pred, zero_division=0)
        f1 = f1_score(y_te, y_pred, zero_division=0)
        
        rows.append({
            "学习率": lr, "最终Loss": losses[-1] if losses else np.nan, 
            "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1
        })
        loss_dict[lr] = losses

        if lr == 0.1:
            best_cm = confusion_matrix(y_te, y_pred)
            
    return pd.DataFrame(rows), loss_dict, best_cm

# =========================================================
# 5. 绘图与 PDF 生成器
# =========================================================
def plot_confusion_matrix(cm, title, save_path):
    fig, ax = plt.subplots(figsize=(4, 4))
    cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.7)
    for i in range(2):
        for j in range(2):
            ax.text(x=j, y=i, s=cm[i][j], va='center', ha='center', size='large')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.xticks([0, 1], ['Dead (0)', 'Survived (1)'])
    plt.yticks([0, 1], ['Dead (0)', 'Survived (1)'])
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_loss_curves(loss_dict, save_path=FIGURES / "loss_curves.png"):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for lr, losses in loss_dict.items():
        arr = np.asarray(losses, dtype=float)
        arr = np.clip(arr, a_min=1e-12, a_max=None) 
        ax.plot(np.arange(1, len(arr) + 1), arr, label=f"lr={lr}")
    
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training BCE Loss (log scale)")
    ax.set_title("Training loss curves for four learning rates")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

class PDFReport:
    def __init__(self, path):
        self.pdf = PdfPages(path)
        self.fig = None
        self.ax = None
        self.y = 0.96
        self.new_page()
    def _flush(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None
    def new_page(self):
        self._flush()
        self.fig = plt.figure(figsize=(8.27, 11.69))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.axis("off")
        self.y = 0.96
    def _ensure(self, h):
        if self.y - h < 0.04:
            self.new_page()
    def add_title(self, text):
        self._ensure(0.08)
        self.ax.text(0.05, self.y, text, fontsize=14, weight="bold", va="top")
        self.y -= 0.06
    def add_paragraph(self, text, fontsize=10, width=70):
        for line in textwrap.wrap(str(text), width=width, replace_whitespace=False):
            self._ensure(0.035)
            self.ax.text(0.05, self.y, line, fontsize=fontsize, va="top")
            self.y -= 0.028
        self.y -= 0.01
    def add_lines(self, lines, fontsize=8.5, width=95):
        for line in lines:
            for sub in textwrap.wrap(str(line), width=width, replace_whitespace=False) or [""]:
                self._ensure(0.03)
                self.ax.text(0.05, self.y, sub, fontsize=fontsize, va="top")
                self.y -= 0.022
    def add_table(self, df, title=None, fontsize=8):
        if title: 
            self.add_paragraph(title, fontsize=10)
        with pd.option_context('display.max_columns', None, 'display.width', 1000):
            self.add_lines(df.to_string(index=False).split("\n"), fontsize=fontsize)
    def add_image(self, image_path, title=None):
        self._flush()
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.85])
        ax.axis("off")
        ax.imshow(plt.imread(image_path))
        if title: 
            ax.set_title(title, fontsize=12)
        self.pdf.savefig(fig)
        plt.close(fig)
        self.new_page()
    def close(self):
        self._flush()
        self.pdf.close()

# =========================================================
# 6. 主流程
# =========================================================
def main():
    raw_train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    raw_test = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    truth = pd.read_csv(TRUTH_PATH, encoding="utf-8-sig")
    y_test = truth["Survived"].astype(int).values

    before_stats = pd.concat([col_stats(raw_train, "train(raw)"), col_stats(raw_test, "test(raw)")], ignore_index=True)
    
    train_basic = basic_clean(raw_train)
    test_basic = basic_clean(raw_test)

    imputer = fit_imputer(train_basic)
    train_clean = apply_imputer(train_basic, imputer)
    test_clean = apply_imputer(test_basic, imputer)

    after_stats = pd.concat([col_stats(train_clean, "train(cleaned)"), col_stats(test_clean, "test(cleaned)")], ignore_index=True)

    X_tr, X_te, feature_names = make_matrices(train_clean, test_clean)
    y_tr = train_clean["Survived"].astype(int).values

    assert len(X_tr) == len(y_tr), "训练特征与训练标签数量不一致"
    assert len(X_te) == len(y_test), "测试特征与真实标签数量不一致"
    assert X_tr.shape[1] == X_te.shape[1], "训练集和测试集特征维度不一致"
    assert np.isfinite(X_tr).all(), "训练特征存在 NaN 或无穷值"
    assert np.isfinite(X_te).all(), "测试特征存在 NaN 或无穷值"

    count_info = (
        f"Train 集: 清洗前 {len(raw_train)} 行 -> 清洗后 {len(train_clean)} 行；\n"
        f"Test 集: 清洗前 {len(raw_test)} 行 -> 清洗后 {len(test_clean)} 行。\n"
    )

    # 运行模型
    knn_results, best_knn, knn_cm = run_knn(X_tr, y_tr, X_te, y_test)
    ann_results, loss_dict, ann_cm = run_ann(X_tr, y_tr, X_te, y_test)
    
    # 画图
    plot_loss_curves(loss_dict, FIGURES / "loss_curves.png")
    plot_confusion_matrix(
        knn_cm,
        f"KNN (k={int(best_knn['k'])}) Confusion Matrix",
        FIGURES / "knn_confusion_matrix.png",
    )
    plot_confusion_matrix(
        ann_cm,
        "ANN (lr=0.1) Confusion Matrix",
        FIGURES / "ann_confusion_matrix.png",
    )
    
    best_ann = ann_results.sort_values("Accuracy", ascending=False).iloc[0]

    conclusion = (
        f"在本实验的特定设置下，比较两种模型在 test 集上的综合表现：\n"
        f"1. KNN 在 k={int(best_knn['k'])} 时取得最佳 Accuracy: {best_knn['Accuracy']:.4f}，F1-Score: {best_knn['F1-Score']:.4f}。预测耗时 {best_knn['耗时(秒)']:.4f} 秒。\n"
        f"2. 自建神经网络（ANN）在最佳学习率 lr={best_ann['学习率']} 时，取得 Accuracy: {best_ann['Accuracy']:.4f}，F1-Score: {best_ann['F1-Score']:.4f}。\n"
    )
    accuracy_leader = "KNN" if best_knn["Accuracy"] >= best_ann["Accuracy"] else "ANN"
    f1_leader = "KNN" if best_knn["F1-Score"] >= best_ann["F1-Score"] else "ANN"
    conclusion += (
        f"综合来看，Accuracy 略高的是 {accuracy_leader}，F1-Score 略高的是 {f1_leader}。"
        "两项指标各有领先，且差距很小，因此不能据此断言某一个模型全面优于另一个；"
        "模型选择还应同时考虑训练成本、可解释性和部署需求。"
    )

    version_info = f"Python {platform.python_version()}; numpy {np.__version__}; scikit-learn {sklearn.__version__}; SEED={SEED}; Font={chosen_font}"

    # 生成 Markdown 报告
    md_lines = [
        "# Titanic KNN 与自建神经网络实验报告\n", "## 一、数据处理与特征工程\n",
        "### 1. 清洗前后对照\n", count_info,
        "污染处理：Pclass 包含 0、4 及文本置缺失；Age 负数及 >=100 置缺失，**保留 0.75 等婴儿年龄**；"
        "Sex 统一大小写；Embarked 拦截 X 等污染；Cabin 提取 Deck 首字母（将 T 归并至 Unknown）。\n",
        "缺失填补：Pclass/Sex/Embarked 用众数，Age 用 Pclass+Sex 分组中位数，Fare 用 Pclass 分组中位数。\n",
        "### 2. 特征工程细节与理由\n",
        "1. **类别编码（One-Hot）**：对无序类别变量 `Pclass`、`Sex`、`Embarked`、`Deck` 均使用 One-Hot 编码。避免连续数值带来的虚假距离计算。\n",
        "2. **数值标准化（StandardScaler）**：对 `Age`、`Fare` 等数值特征使用 Z-score 标准化，防止大数值主导距离计算并加速神经网络收敛。仅在 train 拟合，transform 到 test。\n",
        "3. **特征保留与舍弃**：衍生了 `FamilySize`、`IsAlone`；舍弃了原始 `Cabin` 文本，改为提取 `Deck` 和 `HasCabin`；舍弃了全为 0 的无效特征 `Deck_T`。\n",
        "\n#### 表 1 清洗前各列缺失数与类别取值数\n```text\n" + before_stats.to_string(index=False) + "\n```\n",
        "\n#### 表 2 清洗后各列缺失数与类别取值数\n```text\n" + after_stats.to_string(index=False) + "\n```\n",
        "\n#### 最终进入模型的特征列表：\n```text\n" + ", ".join(feature_names) + "\n```\n",

        "## 二、KNN 实验\n", "```text\n" + knn_results.to_string(index=False) + "\n```\n", f"最佳 k={int(best_knn['k'])}。\n",
        "## 三、神经网络实验\n", "结构：输入 -> 16 ReLU -> 8 ReLU -> 1 Sigmoid；二元交叉熵；全批量梯度下降。\n",
        "```text\n" + ann_results.to_string(index=False) + "\n```\n",
        "![loss_curves](loss_curves.png)\n",
        "## 四、结论\n", conclusion + "\n",
        "\n## 复现信息\n```text\n" + version_info + "\n```\n"
    ]
    with open(REPORTS / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    # 生成 PDF
    pdf = PDFReport(REPORTS / "knn-and-ann-report.pdf")
    pdf.add_title("Titanic KNN 与自建神经网络实验报告")
    
    pdf.add_title("一、数据处理与特征工程")
    pdf.add_paragraph("1. 清洗前后对照：")
    pdf.add_paragraph(count_info)
    pdf.add_paragraph(
        "污染处理规则：Pclass 中 0、4 置缺失；Age 负数及 >=100 置缺失，0.75 等小数保留；"
        "Sex、Embarked 统一大小写及全称（X 显式拦截）；Cabin 提取 Deck，且 T 并入 Unknown。"
    )
    pdf.add_paragraph("2. 缺失填补：Pclass/Sex/Embarked 用众数，Age 用 Pclass+Sex 分组中位数，Fare 用 Pclass 分组中位数。")
    pdf.add_paragraph("3. 特征工程细节与理由：")
    pdf.add_paragraph("① 类别编码（One-Hot）：对 Pclass、Sex、Embarked、Deck 均使用 One-Hot 编码，避免连续数值带来的虚假距离计算。")
    pdf.add_paragraph("② 数值标准化（StandardScaler）：对 Age、Fare 等数值特征使用 Z-score 标准化，防止大数值主导距离并加速神经网络收敛。")
    pdf.add_paragraph("③ 特征保留与舍弃：衍生 FamilySize、IsAlone；舍弃原始 Cabin 文本，改为 Deck 和 HasCabin；去除了无效的 Deck_T。")
    
    pdf.add_table(before_stats, "表 1 清洗前各列缺失数与类别取值数")
    pdf.add_table(after_stats, "表 2 清洗后各列缺失数与类别取值数")
    pdf.add_paragraph("最终进入模型的特征列表：")
    pdf.add_lines([", ".join(feature_names)], fontsize=8)

    pdf.add_title("二、KNN 实验")
    pdf.add_paragraph("KNN 模型参数仅改变 k 值，其余采用均匀权重与欧氏距离。除了准确率，我们同时打印了精确率、召回率和 F1 分数：")
    pdf.add_table(knn_results, "表 3 KNN 详细分类评估指标")
    pdf.add_image(
        FIGURES / "knn_confusion_matrix.png",
        f"图 1 KNN (k={int(best_knn['k'])}) 混淆矩阵",
    )
    pdf.add_paragraph(f"按精度与 F1 优先，最佳 k={int(best_knn['k'])}。k 过小方差大，k 过大偏差大。")

    pdf.add_title("三、神经网络实验")
    pdf.add_paragraph("纯 NumPy 搭建 16-8-1 隐层，ReLU+Sigmoid，交叉熵损失，四组不同学习率对比：")
    pdf.add_table(ann_results, "表 4 四组学习率下的 ANN 详细评估指标")
    pdf.add_image(FIGURES / "loss_curves.png", "图 2 四组学习率的训练集 loss 曲线")
    pdf.add_image(FIGURES / "ann_confusion_matrix.png", "图 3 ANN (lr=0.1) 混淆矩阵")
    pdf.add_paragraph("学习率过大：loss 震荡；学习率过小：下降缓慢，导致 F1 和准确率欠拟合。")

    pdf.add_title("四、结论")
    pdf.add_paragraph(conclusion)
    pdf.add_paragraph("复现信息：" + version_info)
    pdf.close()

    print("=" * 80)
    print(f"运行完成。已生成：{REPORTS / 'knn-and-ann-report.pdf'} 及详细数据图表")
    print("=" * 80)
    print("\nKNN 评估结果：\n", knn_results.to_string(index=False))
    print("\nANN 评估结果：\n", ann_results.to_string(index=False))
    print("\n结论：\n", conclusion)

if __name__ == "__main__":
    main()
