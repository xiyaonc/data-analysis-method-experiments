"""传统机器学习基线（用于报告中的初版算法对比）。"""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def raw_features(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


def color_features(X: np.ndarray) -> np.ndarray:
    """每通道均值/标准差 + 8x8 缩略图 + 每通道 8bin 颜色直方图。"""
    x = X.astype(np.float32)
    feats = []
    # 通道统计
    feats.append(x.mean(axis=(1, 2)))
    feats.append(x.std(axis=(1, 2)))
    # 8x8 缩略图
    idx = np.linspace(0, 31, 8).astype(int)
    thumb = x[:, idx][:, :, idx, :].reshape(len(X), -1)
    feats.append(thumb / 255.0)
    # 每通道直方图
    hist = []
    for c in range(3):
        h = np.apply_along_axis(
            lambda v: np.histogram(v, bins=8, range=(0, 255))[0],
            1, x[:, :, :, c].reshape(len(X), -1),
        )
        hist.append(h)
    hist = np.concatenate(hist, axis=1) / 1024.0
    feats.append(hist)
    return np.concatenate(feats, axis=1).astype(np.float32)


def cv_score(estimator, X_features: np.ndarray, y: np.ndarray,
             n_splits: int = 5, seed: int = 42, scale: bool = True) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.empty_like(y)
    fold_f1s = []
    for tr, va in skf.split(X_features, y):
        Xtr, Xva = X_features[tr], X_features[va]
        if scale:
            scaler = StandardScaler().fit(Xtr)
            Xtr, Xva = scaler.transform(Xtr), scaler.transform(Xva)
        clf = make_pipeline(StandardScaler(), estimator) if scale else estimator
        if scale:
            clf = make_pipeline(StandardScaler(), estimator)
        clf.fit(Xtr, y[tr])
        preds = clf.predict(Xva)
        oof[va] = preds
        fold_f1s.append(f1_score(y[va], preds, average="macro", zero_division=0))
    return {
        "oof_macro_f1": float(f1_score(y, oof, average="macro", zero_division=0)),
        "mean_fold_f1": float(np.mean(fold_f1s)),
        "std_fold_f1": float(np.std(fold_f1s)),
    }


def run_baselines(X: np.ndarray, y: np.ndarray) -> dict[str, dict]:
    X_raw = raw_features(X)
    X_color = color_features(X)
    models: dict[str, tuple[object, np.ndarray, bool]] = {
        "dummy_stratified": (DummyClassifier(strategy="stratified", random_state=0), X_raw, False),
        "logreg_raw": (LogisticRegression(max_iter=2000, C=0.03), X_raw, True),
        "knn_raw": (KNeighborsClassifier(n_neighbors=3), X_raw, True),
        "extra_trees_raw": (ExtraTreesClassifier(n_estimators=500, random_state=0), X_raw, False),
        "rf_raw": (RandomForestClassifier(n_estimators=500, random_state=0), X_raw, False),
        "svc_color": (SVC(C=1.0, kernel="rbf", gamma="scale", random_state=0), X_color, True),
    }
    results = {}
    for name, (est, feats, scale) in models.items():
        if scale:
            clf = make_pipeline(StandardScaler(), est)
            results[name] = cv_score(clf, feats, y, scale=False)
        else:
            results[name] = cv_score(est, feats, y, scale=False)
        print(f"  {name}: OOF macro-F1 {results[name]['oof_macro_f1']:.4f} "
              f"(fold {results[name]['mean_fold_f1']:.4f} +/- {results[name]['std_fold_f1']:.4f})")
    return results
