# -*- coding: utf-8 -*-
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

ITERATION_DIR = Path(__file__).resolve().parents[0]
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / 'data'
RESULTS = ROOT / 'results' / ITERATION_DIR.name
DATA_PROCESSED = RESULTS
METRICS = RESULTS
PREDICTIONS = RESULTS
FIGURES = RESULTS
for directory in (DATA_PROCESSED, METRICS, PREDICTIONS, FIGURES):
    directory.mkdir(parents=True, exist_ok=True)

FIXED_THRESHOLD = 0.5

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
# 2. 清洗
# ============================================================
def clean_columns(df):
    df = df.copy()
    pclass_map = {'1': 1, '2': 2, '3': 3, 'first': 1, 'second': 2, 'third': 3}
    df['Pclass'] = df['Pclass'].astype(str).str.strip().str.lower().map(pclass_map)
    sex_map = {'male': 'male', 'man': 'male', 'm': 'male',
               'female': 'female', 'woman': 'female', 'f': 'female'}
    df['Sex'] = df['Sex'].astype(str).str.strip().str.lower().map(sex_map)
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df.loc[(df['Age'] <= 0) | (df['Age'] > 80), 'Age'] = np.nan
    for col in ['SibSp', 'Parch']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df.loc[(df[col] < 0) | (df[col] >= 20), col] = np.nan
    df['Fare'] = pd.to_numeric(df['Fare'], errors='coerce')
    df.loc[(df['Fare'] <= 0) | (df['Fare'] == 9999), 'Fare'] = np.nan
    df['Cabin'] = df['Cabin'].astype(str).str.strip().str.upper()
    df.loc[df['Cabin'].isin(['', 'NAN', 'UNKNOWN', 'NONE']), 'Cabin'] = 'U'
    df['Cabin'] = df['Cabin'].apply(
        lambda x: x[0] if isinstance(x, str) and len(x) > 0 and x[0].isalpha() else 'U'
    )
    emb_map = {'s': 'S', 'southampton': 'S', 'c': 'C', 'cherbourg': 'C',
               'q': 'Q', 'queenstown': 'Q', 'x': 'Q'}
    df['Embarked'] = df['Embarked'].astype(str).str.strip().str.lower().map(emb_map)
    return df


train_clean = clean_columns(train_feat)
test_clean = clean_columns(test_feat)

fare_hi = train_clean['Fare'].quantile(0.99)
print(f'Fare 99% 分位数上限：{fare_hi:.4f}')
train_clean.loc[train_clean['Fare'] > fare_hi, 'Fare'] = np.nan
test_clean.loc[test_clean['Fare'] > fare_hi, 'Fare'] = np.nan

# ============================================================
# 3. 缺失值填充
# ============================================================
def fit_stats(df_clean):
    stats = {}
    for col, default in [('Pclass', 3), ('Sex', 'male'), ('Embarked', 'S')]:
        mode_vals = df_clean[col].mode(dropna=True)
        stats[f'{col}_mode'] = mode_vals.iloc[0] if len(mode_vals) > 0 else default
    tmp = df_clean.copy()
    tmp['Pclass'] = tmp['Pclass'].fillna(stats['Pclass_mode'])
    tmp['Sex'] = tmp['Sex'].fillna(stats['Sex_mode'])
    stats['Age_median_by_pclass_sex'] = tmp.groupby(['Pclass', 'Sex'])['Age'].median().to_dict()
    stats['Age_median_all'] = tmp['Age'].median()
    stats['SibSp_median'] = tmp['SibSp'].median()
    stats['Parch_median'] = tmp['Parch'].median()
    stats['Fare_median_by_pclass'] = tmp.groupby('Pclass')['Fare'].median().to_dict()
    stats['Fare_median_all'] = tmp['Fare'].median()
    return stats


def apply_fill(df_clean, stats):
    df = df_clean.copy()
    df['Pclass'] = df['Pclass'].fillna(stats['Pclass_mode']).astype(int)
    df['Sex'] = df['Sex'].fillna(stats['Sex_mode'])
    df['Embarked'] = df['Embarked'].fillna(stats['Embarked_mode'])

    def fill_age(row):
        if pd.isna(row['Age']):
            key = (row['Pclass'], row['Sex'])
            val = stats['Age_median_by_pclass_sex'].get(key, stats['Age_median_all'])
            if pd.isna(val):
                val = stats['Age_median_all']
            return val
        return row['Age']

    df['Age'] = df.apply(fill_age, axis=1)
    df['SibSp'] = df['SibSp'].fillna(stats['SibSp_median']).astype(int)
    df['Parch'] = df['Parch'].fillna(stats['Parch_median']).astype(int)

    def fill_fare(row):
        if pd.isna(row['Fare']):
            return stats['Fare_median_by_pclass'].get(row['Pclass'], stats['Fare_median_all'])
        return row['Fare']

    df['Fare'] = df.apply(fill_fare, axis=1)
    return df


stats = fit_stats(train_clean)
train_filled = apply_fill(train_clean, stats)
test_filled = apply_fill(test_clean, stats)

cleaned_train = train_filled.copy()
cleaned_train.insert(0, 'Survived', y)
cleaned_train.to_csv(DATA_PROCESSED / 'cleaned_train.csv', index=False, encoding='utf-8-sig')
test_filled.to_csv(DATA_PROCESSED / 'cleaned_test.csv', index=False, encoding='utf-8-sig')
print('已保存 cleaned_train / cleaned_test')

# ============================================================
# 4. 特征工程
# ============================================================
def add_features(df):
    df = df.copy()
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['FarePerPerson'] = df['Fare'] / df['FamilySize'].replace(0, 1)
    df['HasCabin'] = (df['Cabin'] != 'U').astype(int)
    df['CabinDeck'] = df['Cabin']
    df = df.drop(columns=['Cabin'])

    df['AgeBin'] = pd.cut(df['Age'], bins=[-1, 12, 20, 40, 60, 100],
                          labels=['Child', 'Teen', 'Adult', 'MidAge', 'Senior']).astype(str)
    df['FareBin'] = pd.cut(df['Fare'], bins=[-1, 7.5, 15, 30, 60, 1000],
                           labels=['VeryLow', 'Low', 'Mid', 'High', 'VeryHigh']).astype(str)
    df['FamilyBin'] = pd.cut(df['FamilySize'], bins=[-1, 1, 4, 20],
                             labels=['Alone', 'Small', 'Large']).astype(str)
    return df


train_feat_eng = add_features(train_filled)
test_feat_eng = add_features(test_filled)

# ============================================================
# 5. 编码 + 标准化
# ============================================================
def encode_and_scale(train_df, test_df):
    n_train = len(train_df)
    all_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    cat_cols = ['Pclass', 'Embarked', 'CabinDeck', 'AgeBin', 'FareBin', 'FamilyBin']
    all_df = pd.get_dummies(all_df, columns=cat_cols, drop_first=False, dtype=float)

    X_train_df = all_df.iloc[:n_train].copy().reset_index(drop=True)
    X_test_df = all_df.iloc[n_train:].copy().reset_index(drop=True)

    num_cols = ['Age', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'FarePerPerson']
    scaler = StandardScaler()
    X_train_df[num_cols] = scaler.fit_transform(X_train_df[num_cols])
    X_test_df[num_cols] = scaler.transform(X_test_df[num_cols])

    X_train_df.insert(0, 'bias', 1.0)
    X_test_df.insert(0, 'bias', 1.0)
    return X_train_df, X_test_df


X_train_df, X_test_df = encode_and_scale(train_feat_eng, test_feat_eng)

X_train_df.to_csv(DATA_PROCESSED / 'processed_train_features.csv', index=False, encoding='utf-8-sig')
X_test_df.to_csv(DATA_PROCESSED / 'processed_test_features.csv', index=False, encoding='utf-8-sig')
print('模型输入 X_train 形状：', X_train_df.shape)
print('模型输入 X_test 形状：', X_test_df.shape)

X = X_train_df.values.astype(float)
X_test = X_test_df.values.astype(float)
print('X_train NaN/Inf:', np.isnan(X).sum(), np.isinf(X).sum())
print('X_test  NaN/Inf:', np.isnan(X_test).sum(), np.isinf(X_test).sum())

# ============================================================
# 6. 逻辑回归核心函数
# ============================================================
def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def clip_grad(grad, max_norm=10.0):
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


def _check_diverge(w, epoch):
    if np.isnan(w).any() or np.isinf(w).any():
        print(f'  [警告] 第 {epoch} 轮权重出现 NaN/Inf，提前停止')
        return True
    max_abs = np.max(np.abs(w))
    if max_abs > 100:
        print(f'  [警告] 第 {epoch} 轮 max|w| = {max_abs:.2f}，提前停止')
        return True
    return False


def bgd(X, y, lr=0.05, epochs=1500, l2=0.01):
    """批量梯度下降（固定 lr + 梯度裁剪）"""
    m, n = X.shape
    w = np.zeros(n)
    losses = []
    for epoch in range(epochs):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) / m
        if l2 > 0:
            grad[1:] += (l2 / m) * w[1:]
        grad = clip_grad(grad)
        w -= lr * grad
        if _check_diverge(w, epoch):
            break
        losses.append(compute_loss(w, X, y, l2))
    return w, losses


def sgd(X, y, lr=0.02, epochs=300, l2=0.01, loss_every=1,
        decay='inv', decay_rate=0.05):
    """
    随机梯度下降（带学习率衰减 + 单样本梯度裁剪）

    参数说明：
    - lr        : 初始学习率，按单样本梯度量级设置，建议 0.005 ~ 0.05
    - epochs    : 遍历全量数据的轮数
    - l2        : L2 正则系数
    - loss_every: 每多少个 epoch 记录一次 loss（建议 1，曲线更连续）
    - decay     : 学习率衰减方式
                  'inv'  -> lr / (1 + decay_rate * epoch)   反比例
                  'sqrt' -> lr / sqrt(1 + decay_rate * epoch)
                  'step' -> 每 50 epoch 减半
    - decay_rate: 衰减系数，配合 'inv' / 'sqrt' 使用
    """
    m, n = X.shape
    w = np.zeros(n)
    losses = []
    for epoch in range(epochs):
        # ---- 学习率衰减 ----
        if decay == 'inv':
            cur_lr = lr / (1.0 + decay_rate * epoch)
        elif decay == 'sqrt':
            cur_lr = lr / np.sqrt(1.0 + decay_rate * epoch)
        elif decay == 'step':
            cur_lr = lr * (0.5 ** (epoch // 50))
        else:
            cur_lr = lr

        idx = np.random.permutation(m)
        for i in idx:
            xi, yi = X[i], y[i]
            p = sigmoid(xi @ w)
            grad = xi * (p - yi)
            if l2 > 0:
                grad[1:] += (l2 / m) * w[1:]
            # 单样本梯度裁剪，防止个别样本把权重打飞
            grad = np.clip(grad, -5.0, 5.0)
            w -= cur_lr * grad

        if _check_diverge(w, epoch):
            break
        if epoch % loss_every == 0:
            losses.append(compute_loss(w, X, y, l2))
    return w, losses


def minibatch_gd(X, y, lr=0.001, epochs=1000, batch_size=32, l2=0.01):
    """
    小批量梯度下降（固定 lr + 梯度裁剪）
    - lr 默认 0.001（等效 lr = 0.001 × 891/32 ≈ 0.028，与 BGD 同量级）
    """
    m, n = X.shape
    w = np.zeros(n)
    losses = []
    for epoch in range(epochs):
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
        if _check_diverge(w, epoch):
            break
        losses.append(compute_loss(w, X, y, l2))
    return w, losses


def predict(w, X, thr=FIXED_THRESHOLD):
    return (sigmoid(X @ w) >= thr).astype(int)


# ============================================================
# 7. 模型配置 + 网格（SGD 已修正）
# ============================================================
MODEL_CONFIGS = {
    'BGD':           (bgd,          dict(lr=0.05,   epochs=1500, l2=0.01)),
    # SGD：lr 提到 1e-2 量级，反比例衰减，每轮记录 loss
    'SGD':           (sgd,          dict(lr=0.02,   epochs=300,  l2=0.01,
                                         decay='inv', decay_rate=0.05,
                                         loss_every=1)),
    'Mini-batch GD': (minibatch_gd, dict(lr=0.001,  epochs=1000, batch_size=32, l2=0.01)),
}

param_grid = {
    'BGD': {
        'lr': [0.001, 0.005, 0.01, 0.05, 0.1],
        'epochs': [500, 1000, 1500, 2000],
        'l2': [0.0001, 0.001, 0.01, 0.1]
    },
    'SGD': {
        # lr 提到 1e-2 量级，按单样本梯度量级设置
        'lr': [0.005, 0.01, 0.02, 0.05],
        'epochs': [200, 300, 500],
        'l2': [0.001, 0.01],
        'decay': ['inv', 'sqrt', 'step'],
        'decay_rate': [0.02, 0.05, 0.1],
    },
    'Mini-batch GD': {
        'lr': [0.0005, 0.001, 0.005, 0.01],
        'epochs': [500, 1000, 1500],
        'batch_size': [16, 32, 64],
        'l2': [0.0001, 0.001, 0.01, 0.1]
    }
}


# ============================================================
# 8. 交叉验证（CV 内搜最优阈值）
# ============================================================
def cross_validate(model_fn, X, y, k=5, n_repeats=2, **kwargs):
    rskf = RepeatedStratifiedKFold(n_splits=k, n_repeats=n_repeats, random_state=42)
    accs = []
    thresholds = []
    for train_idx, val_idx in rskf.split(X, y):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        w, _ = model_fn(X_tr, y_tr, **kwargs)
        p_val = sigmoid(X_val @ w)

        best_thr, best_acc = 0.5, 0
        for thr in np.arange(0.30, 0.71, 0.01):
            acc = accuracy_score(y_val, (p_val >= thr).astype(int))
            if acc > best_acc:
                best_acc, best_thr = acc, thr
        accs.append(best_acc)
        thresholds.append(best_thr)
    return accs, thresholds


# ============================================================
# 9. sklearn 对照
# ============================================================
print('\n' + '=' * 55)
print('sklearn LogisticRegression 对照实验')
print('=' * 55)

sk_clf = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs')
sk_scores = cross_val_score(sk_clf, X, y, cv=5, scoring='accuracy')
print(f'sklearn LR 5折 CV Accuracy: {sk_scores.mean():.4f} (±{sk_scores.std():.4f})')

# ============================================================
# 10. 网格搜索
# ============================================================
from itertools import product


def search_best_params(model_fn, X, y, grid, k=5, n_repeats=2):
    keys = list(grid.keys())
    values = list(grid.values())
    best_score = -1
    best_params = None
    results = []
    total = int(np.prod([len(v) for v in values]))
    done = 0
    for combo in product(*values):
        params = dict(zip(keys, combo))
        accs, thrs = cross_validate(model_fn, X, y, k=k, n_repeats=n_repeats, **params)
        mean_acc = np.mean(accs)
        std_acc = np.std(accs)
        median_thr = float(np.median(thrs))
        results.append({**params, 'mean_acc': mean_acc, 'std_acc': std_acc,
                        'median_thr': median_thr})
        if mean_acc > best_score:
            best_score = mean_acc
            best_params = params
        done += 1
        if done % 20 == 0 or done == total:
            print(f'    进度 {done}/{total}  当前最佳 CV Acc={best_score:.4f}')
    results_sorted = sorted(results, key=lambda r: -r['mean_acc'])
    return best_params, best_score, results_sorted


print('\n' + '=' * 55)
print('超参数网格搜索（CV 内搜最优阈值，目标：Accuracy）')
print('=' * 55)

best_params_dict = {}
best_thr_dict = {}
search_results_all = []

for name, (fn, _) in MODEL_CONFIGS.items():
    print(f'\n搜索 {name} 最佳参数...')
    # SGD 网格变大，n_repeats 用 1 提速；BGD / Mini-batch 用 2
    n_rep = 1 if name == 'SGD' else 2
    best_params, best_score, results = search_best_params(
        fn, X, y, param_grid[name], k=5, n_repeats=n_rep
    )
    best_params_dict[name] = best_params
    best_thr_dict[name] = results[0]['median_thr']
    print(f'  最佳参数: {best_params}')
    print(f'  最佳 CV 准确率: {best_score:.4f}')
    print(f'  CV 中位数阈值: {best_thr_dict[name]:.2f}')
    for i, r in enumerate(results[:5], 1):
        print(f'    #{i}: CV Acc={r["mean_acc"]:.4f} (±{r["std_acc"]:.4f}) '
              f'| thr={r["median_thr"]:.2f}')
    for r in results:
        r['model'] = name
        search_results_all.append(r)

search_df = pd.DataFrame(search_results_all)
search_df.to_csv(METRICS / 'param_search_results.csv', index=False, encoding='utf-8-sig')

best_scores = {}
for name in MODEL_CONFIGS.keys():
    model_results = [r for r in search_results_all if r['model'] == name]
    best_scores[name] = max(r['mean_acc'] for r in model_results)

best_name = max(best_scores, key=best_scores.get)
print(f'\nCV 准确率最佳：{best_name}，CV Acc = {best_scores[best_name]:.4f}')
print(f'对比 sklearn LR CV Accuracy: {sk_scores.mean():.4f}')

# ============================================================
# 11. 全量训练
# ============================================================
from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)

loss_curves = {}
final_models = {}
metrics_summary = []

for name, (fn, _) in MODEL_CONFIGS.items():
    params = best_params_dict[name]
    print(f'\n训练 {name} ...')
    w, losses = fn(X, y, **params)
    final_models[name] = w
    loss_curves[name] = losses

    max_w = np.max(np.abs(w))
    print(f'  最大 |w| = {max_w:.4f}')
    print(f'  记录 loss 点数 = {len(losses)}')

    y_pred_train = predict(w, X)
    acc = accuracy_score(y, y_pred_train)
    prec = precision_score(y, y_pred_train, zero_division=0)
    rec = recall_score(y, y_pred_train, zero_division=0)
    f1 = f1_score(y, y_pred_train, zero_division=0)

    print(f'  训练集 Accuracy={acc:.4f} Precision={prec:.4f} '
          f'Recall={rec:.4f} F1={f1:.4f}')

    metrics_summary.append({
        'model': name, 'accuracy': acc, 'precision': prec,
        'recall': rec, 'f1': f1,
        'cv_mean': best_scores[name],
        'cv_threshold': best_thr_dict[name],
        'max_abs_w': max_w,
    })

metrics_df = pd.DataFrame(metrics_summary)
metrics_df.to_csv(METRICS / 'train_metrics_summary.csv', index=False, encoding='utf-8-sig')
print('\n' + metrics_df.to_string(index=False))

# ============================================================
# 12. Loss 曲线
# ============================================================
plt.figure(figsize=(10, 5))
for name, losses in loss_curves.items():
    plt.plot(losses, label=name, linewidth=1.8)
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
# 13. 最终决策（1-SE 规则）
# ============================================================
print('\n' + '=' * 55)
print('最终提交决策（1-SE 规则）')
print('=' * 55)

for name, acc in sorted(best_scores.items(), key=lambda kv: -kv[1]):
    print(f'  {name}: CV Acc = {acc:.4f}  (阈值={best_thr_dict[name]:.2f})')

best_cv_single = max(best_scores, key=best_scores.get)
best_cv_acc = best_scores[best_cv_single]

best_model_rows = search_df[search_df['model'] == best_cv_single].sort_values(
    'mean_acc', ascending=False
)
se = best_model_rows.iloc[0]['std_acc'] / np.sqrt(10)
candidates = {n: s for n, s in best_scores.items() if s >= best_cv_acc - se}

print(f'\n1-SE 规则：best = {best_cv_acc:.4f}，SE = {se:.4f}')
print(f'候选：{candidates}')

priority = ['BGD', 'Mini-batch GD', 'SGD']
final_choice = next(n for n in priority if n in candidates)
final_threshold = best_thr_dict[final_choice]

print(f'\n→ 提交模型：{final_choice}（CV Acc = {best_scores[final_choice]:.4f}，'
      f'阈值 = {final_threshold:.2f}）')

# ============================================================
# 14. 测试集预测
# ============================================================
n_test = len(X_test)
submit_files = {
    'BGD':           PREDICTIONS / 'submit_bgd.txt',
    'SGD':           PREDICTIONS / 'submit_sgd.txt',
    'Mini-batch GD': PREDICTIONS / 'submit_minibatch.txt',
}
predict_summary = []

for name, w in final_models.items():
    thr = best_thr_dict[name]
    y_pred_test = predict(w, X_test, thr=thr)
    pd.Series(y_pred_test).to_csv(submit_files[name], index=False, header=False)
    n_pos = int(y_pred_test.sum())
    predict_summary.append({
        'model': name, 'threshold': thr,
        'n_pred_1': n_pos, 'ratio_1': n_pos / n_test
    })
    print(f'{name}: 阈值={thr:.2f}, 预测为1={n_pos} ({n_pos/n_test*100:.2f}%)')

# ============================================================
# 15. 最终提交文件
# ============================================================
w_best = final_models[final_choice]
pred_best = predict(w_best, X_test, thr=final_threshold)
pd.Series(pred_best).to_csv(PREDICTIONS / 'submit.txt', index=False, header=False)

print(f'\n{PREDICTIONS / "submit.txt"} ← {final_choice} (阈值={final_threshold:.2f})')
print(f'CV Accuracy = {best_scores[final_choice]:.4f}')
print(f'预测为 1 数量：{int(pred_best.sum())} / {n_test}')

pd.DataFrame(predict_summary).to_csv(
    METRICS / 'test_predict_summary.csv', index=False, encoding='utf-8-sig'
)
print('\n全部完成 ✓')
