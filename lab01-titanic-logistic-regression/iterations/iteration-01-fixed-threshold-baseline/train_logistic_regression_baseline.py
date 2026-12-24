import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']   # Mac 自带
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

ITERATION_DIR = Path(__file__).resolve().parents[0]
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / 'data'
RESULTS = ROOT / 'results' / ITERATION_DIR.name
DATA_PROCESSED = RESULTS
FIGURES = RESULTS
PREDICTIONS = RESULTS
for directory in (DATA_PROCESSED, FIGURES, PREDICTIONS):
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. 读取数据
# ============================================================
train_raw = pd.read_csv(DATA_RAW / 'titanic_student_train_polluted.csv', encoding='utf-8-sig')
test_raw = pd.read_csv(DATA_RAW / 'titanic_student_test_polluted.csv', encoding='utf-8-sig')

train_raw.columns = [c.strip() for c in train_raw.columns]
test_raw.columns = [c.strip() for c in test_raw.columns]

y = train_raw['Survived'].astype(int).values
train_feat = train_raw.drop(columns=['Survived']).copy()
test_feat = test_raw.copy()

print('训练集原始形状：', train_raw.shape)
print('测试集原始形状：', test_raw.shape)


# ============================================================
# 2. 列清洗（解析 + 异常值转 NaN，不做填充）
# ============================================================
def clean_columns(df):

    df = df.copy()

    # ---------- Pclass ----------
    pclass_map = {
        '1': 1, '2': 2, '3': 3,
        'first': 1, 'second': 2, 'third': 3
    }
    df['Pclass'] = (
        df['Pclass'].astype(str).str.strip().str.lower()
        .map(pclass_map)
    )  

    # ---------- Sex ----------
    sex_map = {
        'male': 0, 'man': 0, 'm': 0,
        'female': 1, 'woman': 1, 'f': 1
    }
    df['Sex'] = (
        df['Sex'].astype(str).str.strip().str.lower()
        .map(sex_map)
    )  # 非法值 → NaN

    # ---------- Age ----------
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df.loc[(df['Age'] < 0) | (df['Age'] > 100), 'Age'] = np.nan

    # ---------- SibSp / Parch ----------
    for col in ['SibSp', 'Parch']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df.loc[(df[col] < 0) | (df[col] >=99), col] = np.nan

    # ---------- Fare ----------
    df['Fare'] = pd.to_numeric(df['Fare'], errors='coerce')
    df.loc[(df['Fare'] <=0) | (df['Fare'] == 9999), 'Fare'] = np.nan

    # ---------- Cabin：只保留 HasCabin ----------
    df['Cabin'] = df['Cabin'].astype(str).str.strip().str.upper()
    df.loc[df['Cabin'].isin(['', 'NAN', 'UNKNOWN', 'NONE']), 'Cabin'] = 'U'
    df['HasCabin'] = (df['Cabin'] != 'U').astype(int)
    df = df.drop(columns=['Cabin'])

    # ---------- Embarked ----------
    emb_map = {
        's': 'S', 'southampton': 'S',
        'c': 'C', 'cherbourg': 'C',
        'q': 'Q', 'queenstown': 'Q',
        'x': 'Q'
    }
    df['Embarked'] = (
        df['Embarked'].astype(str).str.strip().str.lower()
        .map(emb_map)
    )

    return df


# ============================================================
# 3. 缺失值填充
# ============================================================
def fit_stats(df_clean):
    """
    从清洗后的训练集计算填充统计量：
      - 类别列：众数
      - 数值列：中位数
    """
    stats = {}

    # 类别列：众数
    for col, default in [('Pclass', 3), ('Sex', 0), ('Embarked', 'S')]:
        mode_vals = df_clean[col].mode(dropna=True)
        stats[f'{col}_mode'] = mode_vals.iloc[0] if len(mode_vals) > 0 else default

    # 数值列：中位数（统一方式）
    for col in ['Age', 'SibSp', 'Parch', 'Fare']:
        stats[f'{col}_median'] = df_clean[col].median()

    return stats


def apply_fill(df_clean, stats):
    """用训练集统计量填充缺失（训练/测试共用同一套 stats）"""
    df = df_clean.copy()

    # 类别列：众数填充
    df['Pclass'] = df['Pclass'].fillna(stats['Pclass_mode']).astype(int)
    df['Sex'] = df['Sex'].fillna(stats['Sex_mode']).astype(int)
    df['Embarked'] = df['Embarked'].fillna(stats['Embarked_mode'])

    # 数值列：中位数填充
    for col in ['Age', 'SibSp', 'Parch', 'Fare']:
        df[col] = df[col].fillna(stats[f'{col}_median'])

    # 整数化（本来应该是整数的列）
    df['SibSp'] = df['SibSp'].astype(int)
    df['Parch'] = df['Parch'].astype(int)

    return df


# ============================================================
# 4. 特征工程（派生特征）
# ============================================================
def add_features(df):
    df = df.copy()
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    return df


# ============================================================
# 5. 编码 + 标准化（训练/测试共用同一套编码）
# ============================================================
def encode_and_scale(train_df, test_df, cat_cols, num_cols):
    """
    - 类别列：先合并再 one-hot，保证列对齐
    - 数值列：训练集 fit，测试集 transform
    """
    n_train = len(train_df)

    # --- one-hot ---
    all_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    all_df = pd.get_dummies(
        all_df, columns=cat_cols, drop_first=False, dtype=float
    )

    X_train = all_df.iloc[:n_train].copy().reset_index(drop=True)
    X_test = all_df.iloc[n_train:].copy().reset_index(drop=True)

    # --- 标准化：训练集 fit，测试集 transform ---
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # --- 转 numpy + 加偏置项 ---
    X_train_arr = np.c_[np.ones(len(X_train)), X_train.values.astype(float)]
    X_test_arr = np.c_[np.ones(len(X_test)), X_test.values.astype(float)]

    feature_names = ['bias'] + list(X_train.columns)
    return X_train_arr, X_test_arr, feature_names


# ============================================================
# 6. 主流程：清洗 → 统计 → 填充 → 派生 → 编码
# ============================================================
# 6.1 清洗（解析、异常值转 NaN）
train_clean = clean_columns(train_feat)
test_clean = clean_columns(test_feat)

# 6.2 从训练集拟合填充统计量
stats = fit_stats(train_clean)
print('填充统计量：', stats)

# 6.3 填充（训练/测试都用训练集统计量）
train_filled = apply_fill(train_clean, stats)
test_filled = apply_fill(test_clean, stats)

# 6.4 增加派生特征
train_feat_eng = add_features(train_filled)
test_feat_eng = add_features(test_filled)

# 6.5 编码 + 标准化
cat_cols = ['Pclass', 'Sex', 'Embarked']
num_cols = ['Age', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'IsAlone']

X_train, X_test, feature_names = encode_and_scale(
    train_feat_eng, test_feat_eng, cat_cols, num_cols
)

print('X_train 形状：', X_train.shape)
print('X_test 形状：', X_test.shape)
print('特征列：', feature_names)

# 6.6 保存清洗结果
cleaned_train = train_feat_eng.copy()
cleaned_train.insert(0, 'Survived', y)
cleaned_train.to_csv(
    DATA_PROCESSED / 'baseline_cleaned_train.csv', index=False, encoding='utf-8-sig'
)
test_feat_eng.to_csv(
    DATA_PROCESSED / 'baseline_cleaned_test.csv', index=False, encoding='utf-8-sig'
)
print('已保存 baseline_cleaned_train.csv / baseline_cleaned_test.csv')


# ============================================================
# ============================================================
# 7. 逻辑回归 + 三种梯度下降（含梯度裁剪与 NaN 保护）
# ============================================================
def sigmoid(z):
    z = np.clip(z, -30, 30)          # 用 30，防止 exp 溢出
    return 1.0 / (1.0 + np.exp(-z))


def clip_grad(grad, max_norm=5.0):
    norm = np.linalg.norm(grad)
    if norm > max_norm:
        grad = grad * (max_norm / norm)
    return grad


def compute_loss(w, X, y, l2=0.0):
    m = len(y)
    p = sigmoid(X @ w)
    eps = 1e-12
    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    if l2 > 0:
        loss += (l2 / (2 * m)) * np.sum(w[1:] ** 2)
    return loss


def bgd(X, y, lr=0.05, epochs=1000, l2=0.001):
    m, n = X.shape
    w = np.zeros(n)
    losses = []
    for _ in range(epochs):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) / m
        if l2 > 0:
            grad[1:] += (l2 / m) * w[1:]
        grad = clip_grad(grad)
        w -= lr * grad
        losses.append(compute_loss(w, X, y, l2))
    return w, losses


def sgd(X, y, lr=0.005, epochs=300, l2=0.001):
    m, n = X.shape
    w = np.zeros(n)
    losses = []
    for _ in range(epochs):
        idx = np.random.permutation(m)
        for i in idx:
            xi, yi = X[i], y[i]
            p = sigmoid(xi @ w)
            grad = xi * (p - yi)
            if l2 > 0:
                grad[1:] += (l2 / m) * w[1:]
            grad = clip_grad(grad)
            w -= lr * grad
        losses.append(compute_loss(w, X, y, l2))
    return w, losses


def minibatch_gd(X, y, lr=0.02, epochs=300, batch_size=32, l2=0.001):
    m, n = X.shape
    w = np.zeros(n)
    losses = []
    for _ in range(epochs):
        idx = np.random.permutation(m)
        for start in range(0, m, batch_size):
            bidx = idx[start:start + batch_size]
            xi, yi = X[bidx], y[bidx]
            p = sigmoid(xi @ w)
            grad = xi.T @ (p - yi) / len(bidx)
            if l2 > 0:
                grad[1:] += (l2 / m) * w[1:]
            grad = clip_grad(grad)
            w -= lr * grad
        losses.append(compute_loss(w, X, y, l2))
    return w, losses


w_bgd, loss_bgd = bgd(X_train, y, lr=0.05, epochs=1000, l2=0.001)
w_sgd, loss_sgd = sgd(X_train, y, lr=0.005, epochs=300, l2=0.001)
w_mb, loss_mb  = minibatch_gd(X_train, y, lr=0.02, epochs=300,
                              batch_size=32, l2=0.001)


def predict(w, X):
    return (sigmoid(X @ w) >= 0.5).astype(int)


# ============================================================
# 8. 训练集评估：混淆矩阵 + 指标
# ============================================================
from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, classification_report
)


def evaluate(name, w, X, y):
    y_pred = predict(w, X)
    cm   = confusion_matrix(y, y_pred)
    acc  = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec  = recall_score(y, y_pred, zero_division=0)
    f1   = f1_score(y, y_pred, zero_division=0)

    print(f'\n========== {name} 训练集评估 ==========')
    print('混淆矩阵 [ [TN FP], [FN TP] ]：')
    print(cm)
    print(f'Accuracy : {acc:.4f}')
    print(f'Precision: {prec:.4f}')
    print(f'Recall   : {rec:.4f}')
    print(f'F1 Score : {f1:.4f}')
    print('分类报告：')
    print(classification_report(y, y_pred, digits=4, zero_division=0))

    return {'cm': cm, 'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1}


results = {}
for name, w in [('BGD', w_bgd), ('SGD', w_sgd), ('Mini-batch GD', w_mb)]:
    results[name] = evaluate(name, w, X_train, y)


# ============================================================
# 9. 绘制 Loss 曲线（用英文标题避免字体警告）
# ============================================================
plt.figure(figsize=(10, 5))
plt.plot(loss_bgd, label='BGD', linewidth=1.8)
plt.plot(loss_sgd, label='SGD', linewidth=1.8)
plt.plot(loss_mb,  label='Mini-batch GD', linewidth=1.8)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curves: BGD vs SGD vs Mini-batch GD')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES / 'loss_curves.png', dpi=200)
plt.show()
print(f'已保存 {FIGURES / "loss_curves.png"}')


# ============================================================
# 10. 预测测试集并输出 submit.txt
# ============================================================
p_test = (
    sigmoid(X_test @ w_bgd) +
    sigmoid(X_test @ w_sgd) +
    sigmoid(X_test @ w_mb)
) / 3.0

pred_test = (p_test >= 0.5).astype(int)

pd.Series(pred_test).to_csv(PREDICTIONS / 'submit.txt', index=False, header=False)
pd.Series(predict(w_bgd, X_test)).to_csv(PREDICTIONS / 'submit_bgd.txt', index=False, header=False)
pd.Series(predict(w_sgd, X_test)).to_csv(PREDICTIONS / 'submit_sgd.txt', index=False, header=False)
pd.Series(predict(w_mb, X_test)).to_csv(PREDICTIONS / 'submit_minibatch.txt', index=False, header=False)

print('已保存 submit.txt')
print('submit.txt 行数：', len(pred_test))
print('预测为 1 的数量：', int(pred_test.sum()))
print('预测为 0 的数量：', int((pred_test == 0).sum()))
