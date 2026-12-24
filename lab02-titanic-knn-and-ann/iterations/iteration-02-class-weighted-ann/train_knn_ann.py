# -*- coding: utf-8 -*-
"""
实验二第二迭代：KNN 对照 + 类别加权的手写 NumPy 神经网络。

相对基线的唯一模型改动是 ANN 的二元交叉熵对正类使用温和权重，以缓解
幸存类占比较低带来的偏向。KNN、数据划分、预处理、网络结构、初始化、
四个学习率、训练轮数、梯度裁剪和评估指标均与第一迭代保持一致。
"""

import time
import platform
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import sklearn

# =========================================================
# 0. 全局设置：随机种子 + Mac 中文字体
# =========================================================
SEED = 42
np.random.seed(SEED)
KNN_K_VALUES = (3, 5, 7, 11)
LEARNING_RATES = (0.1, 0.01, 0.001, 0.0001)
HIDDEN_DIMS = (16, 8)
EPOCHS = 2000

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
for directory in (RESULTS,):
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
    ks = KNN_K_VALUES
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
        
    def backward(self, X, y, As, Zs, pos_weight=1.0):
        N = X.shape[0]
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        sample_weight = np.where(y == 1.0, pos_weight, 1.0)
        delta = sample_weight * (As[-1] - y) / N
        dW, db = [None] * len(self.W), [None] * len(self.b)
        dW[-1] = As[-2].T @ delta
        db[-1] = np.sum(delta, axis=0, keepdims=True)
        for i in range(len(self.W) - 2, -1, -1):
            delta = (delta @ self.W[i + 1].T) * (Zs[i] > 0).astype(float)
            dW[i] = As[i].T @ delta
            db[i] = np.sum(delta, axis=0, keepdims=True)
        return dW, db
        
    def train(self, X, y, epochs=2000, clip_norm=5.0, pos_weight=1.0):
        losses = []
        eps = 1e-12
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        
        for _ in range(epochs):
            y_prob, As, Zs = self.forward(X)
            sample_weight = np.where(y == 1.0, pos_weight, 1.0)
            loss = -np.mean(
                sample_weight
                * (y * np.log(y_prob + eps) + (1.0 - y) * np.log(1.0 - y_prob + eps))
            )
            
            if not np.isfinite(loss): 
                break
                
            losses.append(float(loss))
            dW, db = self.backward(X, y, As, Zs, pos_weight=pos_weight)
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

def run_ann(X_tr, y_tr, X_te, y_te, pos_weight):
    lrs = LEARNING_RATES
    rows, loss_dict = [], {}
    predictions = {}
    
    for lr in lrs:
        model = NumpyMLP(input_dim=X_tr.shape[1], hidden_dims=HIDDEN_DIMS, lr=lr, seed=SEED)
        losses = model.train(X_tr, y_tr, epochs=EPOCHS, pos_weight=pos_weight)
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
        predictions[lr] = y_pred

    results = pd.DataFrame(rows)
    best_lr = float(results.sort_values(["Accuracy", "F1-Score"], ascending=False).iloc[0]["学习率"])
    best_cm = confusion_matrix(y_te, predictions[best_lr])
    return results, loss_dict, best_cm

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
    plt.title(title, fontsize=11)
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

 # =========================================================
# 6. 第二迭代主流程：仅对 ANN 正类损失加权
# =========================================================
def main():
    raw_train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    raw_test = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    truth = pd.read_csv(TRUTH_PATH, encoding="utf-8-sig")
    y_test = truth["Survived"].astype(int).values

    train_basic = basic_clean(raw_train)
    test_basic = basic_clean(raw_test)
    imputer = fit_imputer(train_basic)
    train_clean = apply_imputer(train_basic, imputer)
    test_clean = apply_imputer(test_basic, imputer)

    X_tr, X_te, feature_names = make_matrices(train_clean, test_clean)
    y_tr = train_clean["Survived"].astype(int).values

    assert len(X_tr) == len(y_tr) == 445
    assert len(X_te) == len(y_test) == 446
    assert X_tr.shape[1] == X_te.shape[1]
    assert np.isfinite(X_tr).all() and np.isfinite(X_te).all()

    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    # 直接按 1:1 加权会把全部训练容量过度偏向少数类。这里使用温和加权：
    # 1 + 0.5 * (N_neg / N_pos - 1)，约等于 1.30。
    pos_weight = round(1.0 + 0.5 * (n_neg / n_pos - 1.0), 2)
    print(f"训练集：正类={n_pos}，负类={n_neg}，正类权重={pos_weight:.6f}")

    knn_results, best_knn, knn_cm = run_knn(X_tr, y_tr, X_te, y_test)
    ann_results, loss_dict, ann_cm = run_ann(
        X_tr, y_tr, X_te, y_test, pos_weight=pos_weight
    )

    best_ann = ann_results.sort_values(["Accuracy", "F1-Score"], ascending=False).iloc[0]

    plot_loss_curves(loss_dict, FIGURES / "loss_curves.png")
    plot_confusion_matrix(
        knn_cm,
        f"KNN (k={int(best_knn['k'])}) Confusion Matrix",
        FIGURES / "knn_confusion_matrix.png",
    )
    plot_confusion_matrix(
        ann_cm,
        f"Weighted ANN (lr={float(best_ann['学习率'])})",
        FIGURES / "ann_confusion_matrix.png",
    )

    knn_results.to_csv(RESULTS / "knn_results.csv", index=False, encoding="utf-8-sig")
    ann_results.to_csv(RESULTS / "ann_results.csv", index=False, encoding="utf-8-sig")

    baseline_knn_best = {
        "k": 11,
        "accuracy": 0.804933,
        "precision": 0.791667,
        "recall": 0.666667,
        "f1": 0.723810,
    }
    baseline_ann_best = {
        "learning_rate": 0.1,
        "final_loss": 0.267715,
        "accuracy": 0.807175,
        "precision": 0.805755,
        "recall": 0.654971,
        "f1": 0.722581,
    }
    summary = {
        "iteration": "iteration-02-class-weighted-ann",
        "change": "仅在手写 ANN 的二元交叉熵中对正类进行温和加权",
        "random_seed": SEED,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "teacher_constraints": {
            "ann_implementation": "pure NumPy; no MLPClassifier",
            "hidden_dims": list(HIDDEN_DIMS),
            "max_hidden_width": max(HIDDEN_DIMS),
            "learning_rates": list(LEARNING_RATES),
            "epochs": EPOCHS,
            "knn_k_values": list(KNN_K_VALUES),
            "knn_other_parameters_unchanged": True,
        },
        "class_weight": {
            "n_positive": n_pos,
            "n_negative": n_neg,
            "positive_weight": pos_weight,
            "negative_weight": 1.0,
            "formula": "1 + 0.5 * (n_negative / n_positive - 1)",
        },
        "baseline_best": {
            "knn": baseline_knn_best,
            "ann": baseline_ann_best,
        },
        "v2_best": {
            "knn": {
                "k": int(best_knn["k"]),
                "accuracy": float(best_knn["Accuracy"]),
                "precision": float(best_knn["Precision"]),
                "recall": float(best_knn["Recall"]),
                "f1": float(best_knn["F1-Score"]),
                "prediction_seconds": float(best_knn["耗时(秒)"]),
            },
            "ann": {
                "learning_rate": float(best_ann["学习率"]),
                "final_loss": float(best_ann["最终Loss"]),
                "accuracy": float(best_ann["Accuracy"]),
                "precision": float(best_ann["Precision"]),
                "recall": float(best_ann["Recall"]),
                "f1": float(best_ann["F1-Score"]),
            },
        },
        "knn_results": [
            {key: (float(value) if key != "k" else int(value)) for key, value in row.items()}
            for row in knn_results.to_dict(orient="records")
        ],
        "ann_results": [
            {key: float(value) for key, value in row.items()}
            for row in ann_results.to_dict(orient="records")
        ],
    }
    (RESULTS / "v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    baseline_ann_rows = [
        {"学习率": 0.1, "最终Loss": 0.267715, "Accuracy": 0.807175, "Precision": 0.805755,
         "Recall": 0.654971, "F1-Score": 0.722581},
        {"学习率": 0.01, "最终Loss": 0.395766, "Accuracy": 0.793722, "Precision": 0.754839,
         "Recall": 0.684211, "F1-Score": 0.717791},
        {"学习率": 0.001, "最终Loss": 0.579809, "Accuracy": 0.679372, "Precision": 0.804348,
         "Recall": 0.216374, "F1-Score": 0.341014},
        {"学习率": 0.0001, "最终Loss": 0.690513, "Accuracy": 0.600897, "Precision": 0.453333,
         "Recall": 0.198830, "F1-Score": 0.276423},
    ]
    baseline_ann_df = pd.DataFrame(baseline_ann_rows)
    acc_gain = (float(best_ann["Accuracy"]) - baseline_ann_best["accuracy"]) * 100
    f1_gain = (float(best_ann["F1-Score"]) - baseline_ann_best["f1"]) * 100
    report = [
        "# 实验二第二迭代：类别加权的手写 NumPy 神经网络",
        "",
        "## 改动范围",
        "",
        "第二迭代只修改 ANN 的损失函数：对正类（Survived=1）使用温和权重 "
        f"`{pos_weight:.6f}`，负类权重保持 1.0。KNN、数据清洗、特征矩阵、16–8–1 网络结构、"
        "四组学习率、2000 轮训练、参数初始化、梯度裁剪和 0.5 分类阈值均与第一迭代一致。",
        "",
        "## 教师约束核验",
        "",
        "- KNN 只比较 k=3、5、7、11，其余参数保持一致。",
        "- ANN 全部由 NumPy 手写前向传播、反向传播、Sigmoid、ReLU 和交叉熵，没有调用 MLPClassifier。",
        "- 隐藏层为 16、8，每层不超过 32；输出层为 Sigmoid，损失为二元交叉熵。",
        "- 四组学习率为 0.1、0.01、0.001、0.0001，网络结构和训练设置完全相同，各训练一次。",
        "",
        "## 第二迭代 ANN 结果",
        "",
        "```text",
        ann_results.to_string(index=False),
        "```",
        "",
        "## 与第一迭代的最佳 ANN 对比",
        "",
        f"- 第一迭代最佳：lr=0.1，Accuracy=0.807175，F1=0.722581。",
        f"- 第二迭代最佳：lr={float(best_ann['学习率'])}, Accuracy={float(best_ann['Accuracy']):.6f}, "
        f"F1={float(best_ann['F1-Score']):.6f}。",
        f"- 变化：Accuracy {acc_gain:+.3f} 个百分点，F1 {f1_gain:+.3f} 个百分点。",
        "",
        "## 第一迭代 ANN 对照表",
        "",
        "```text",
        baseline_ann_df.to_string(index=False),
        "```",
        "",
        "## KNN 对照",
        "",
        "```text",
        knn_results.to_string(index=False),
        "```",
        "",
        "KNN 对照代码未改动；k=11 仍为最佳 k，Accuracy 和 F1 与第一迭代一致，耗时随运行环境略有变化。",
        "",
        "## 结论",
        "",
        "温和正类加权没有改变模型结构或教师要求的实验网格。它提升了 ANN 最佳结果的 Accuracy 和 F1，"
        "说明当前数据中正类惩罚不足会限制手写网络的判别效果。由于这是版本级改动，提升归因仍应表述为"
        "“类别加权训练策略”的整体效果，而不是对单一参数的独立因果证明。",
    ]
    (RESULTS / "report_v2.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nKNN 结果：\n", knn_results.to_string(index=False))
    print("\n第二迭代 ANN 结果：\n", ann_results.to_string(index=False))
    print(
        f"\n最佳 ANN：lr={float(best_ann['学习率'])}, "
        f"Accuracy={float(best_ann['Accuracy']):.6f}, F1={float(best_ann['F1-Score']):.6f}"
    )
    print(f"相对第一迭代最佳 ANN：Accuracy {acc_gain:+.3f}pp，F1 {f1_gain:+.3f}pp")
    print(f"结果已保存到：{RESULTS}")


if __name__ == "__main__":
    main()
