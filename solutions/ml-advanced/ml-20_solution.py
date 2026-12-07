"""Lời giải tham khảo ML-20 (Dạng A, B, C, E): Imbalanced Learning, PR-AUC, Threshold và CV-safe SMOTE."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, fbeta_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_imbalanced_pipeline() -> dict[str, object]:
    return {
        "accuracy_trap": "Accuracy cao giả tạo do lớp âm chiếm đa số tuyệt đối",
        "ranking_metric": "PR-AUC (average_precision_score)",
        "smote_placement": "Chỉ chạy bên trong tập train của từng fold CV sau StandardScaler",
        "threshold_source": "Dự đoán Out-of-Fold (OOF) hoặc tập Validation giữ kín",
    }


def _make_churn_pipe(estimator) -> Pipeline:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    return Pipeline([("prep", prep), ("clf", estimator)])


def optimize_f2_threshold_churn(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int).to_numpy()
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    base = _make_churn_pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))
    oof = np.zeros(len(y_dev), dtype=float)
    for tr_i, val_i in cv.split(X_dev, y_dev):
        m = clone(base).fit(X_dev.iloc[tr_i], y_dev[tr_i])
        oof[val_i] = m.predict_proba(X_dev.iloc[val_i])[:, 1]

    best_f2, best_tau = -1.0, 0.5
    for tau in np.linspace(0.05, 0.95, 181):
        s = float(fbeta_score(y_dev, (oof >= tau).astype(int), beta=2.0, zero_division=0))
        if s > best_f2:
            best_f2, best_tau = s, float(tau)

    final_m = clone(base).fit(X_dev, y_dev)
    p_te = final_m.predict_proba(X_test)[:, 1]
    preds_te = (p_te >= best_tau).astype(int)
    return {
        "tau_f2": round(best_tau, 4),
        "test_f2": round(float(fbeta_score(y_test, preds_te, beta=2.0, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, preds_te, zero_division=0)), 4),
    }


def _smote_fold(X_arr: np.ndarray, y_arr: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    classes, counts = np.unique(y_arr, return_counts=True)
    min_c = classes[int(np.argmin(counts))]
    n_min, n_maj = int(np.min(counts)), int(np.max(counts))
    n_syn = n_maj - n_min
    X_min = X_arr[y_arr == min_c]
    k = min(5, n_min - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
    nbrs = nn.kneighbors(X_min, return_distance=False)[:, 1:]
    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, n_min, size=n_syn)
    p_idx = rng.integers(0, k, size=n_syn)
    lam = rng.random(size=(n_syn, 1))
    X_syn = X_min[b_idx] + lam * (X_min[nbrs[b_idx, p_idx]] - X_min[b_idx])
    return np.vstack([X_arr, X_syn]), np.concatenate([y_arr, np.full(n_syn, min_c, dtype=y_arr.dtype)])


def fixed_cv_safe_smote() -> dict[str, float]:
    X_syn, y_syn = make_classification(
        n_samples=1600, n_features=12, n_informative=7, n_redundant=2, weights=[0.95, 0.05], flip_y=0.01, random_state=SEED
    )
    X_dev, X_test, y_dev, y_test = train_test_split(X_syn, y_syn, test_size=0.25, stratify=y_syn, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    oof = np.zeros(len(y_dev), dtype=float)
    for idx, (tr_i, val_i) in enumerate(cv.split(X_dev, y_dev)):
        sc = StandardScaler()
        X_tr_sc = sc.fit_transform(X_dev[tr_i])
        X_va_sc = sc.transform(X_dev[val_i])
        X_res, y_res = _smote_fold(X_tr_sc, y_dev[tr_i], SEED + idx)
        clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=SEED)
        clf.fit(X_res, y_res)
        oof[val_i] = clf.predict_proba(X_va_sc)[:, 1]

    sc_f = StandardScaler()
    X_dev_sc = sc_f.fit_transform(X_dev)
    X_te_sc = sc_f.transform(X_test)
    X_res_f, y_res_f = _smote_fold(X_dev_sc, y_dev, SEED)
    final_clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=SEED).fit(X_res_f, y_res_f)
    return {
        "cv_pr_auc": round(float(average_precision_score(y_dev, oof)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, final_clf.predict_proba(X_te_sc)[:, 1])), 4),
    }


def improve_retention_cost_calibrated(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int).to_numpy()
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    base_pipe = _make_churn_pipe(
        HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=SEED)
    )
    cal_clf = CalibratedClassifierCV(base_pipe, method="sigmoid", cv=cv)

    oof = np.zeros(len(y_dev), dtype=float)
    for tr_i, val_i in cv.split(X_dev, y_dev):
        m = clone(cal_clf).fit(X_dev.iloc[tr_i], y_dev[tr_i])
        oof[val_i] = m.predict_proba(X_dev.iloc[val_i])[:, 1]

    best_cost, best_tau = float("inf"), 0.5
    for tau in np.linspace(0.05, 0.95, 181):
        _, fp, fn, _ = confusion_matrix(y_dev, (oof >= tau).astype(int), labels=[0, 1]).ravel()
        c = 1.0 * float(fp) + 6.0 * float(fn)
        if c < best_cost:
            best_cost, best_tau = c, float(tau)

    cal_clf.fit(X_dev, y_dev)
    p_te = cal_clf.predict_proba(X_test)[:, 1]
    _, fp05, fn05, _ = confusion_matrix(y_test, (p_te >= 0.5).astype(int), labels=[0, 1]).ravel()
    _, fp_opt, fn_opt, _ = confusion_matrix(y_test, (p_te >= best_tau).astype(int), labels=[0, 1]).ravel()
    return {
        "cost_at_0_5": round(float(1.0 * fp05 + 6.0 * fn05), 1),
        "cost_at_tau": round(float(1.0 * fp_opt + 6.0 * fn_opt), 1),
        "test_pr_auc": round(float(average_precision_score(y_test, p_te)), 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_imbalanced_pipeline())
    print("EX2:", optimize_f2_threshold_churn(df_churn))
    print("EX3:", fixed_cv_safe_smote())
    print("EX4:", improve_retention_cost_calibrated(df_churn))
