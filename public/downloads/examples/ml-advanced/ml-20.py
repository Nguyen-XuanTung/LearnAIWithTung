"""ML-20: Xử lý dữ liệu mất cân bằng (class_weight, Threshold Tuning, CV-safe SMOTE vs Calibration)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: metrics_trap | Bẫy Accuracy và sự khác biệt PR-AUC vs ROC-AUC ===
def demonstrate_accuracy_vs_pr_auc(seed: int = SEED) -> pd.DataFrame:
    """Minh họa DummyClassifier đạt 95% Accuracy nhưng vô dụng trên dữ liệu lệch 5%."""
    X_syn, y_syn = make_classification(
        n_samples=1600,
        n_features=12,
        n_informative=7,
        n_redundant=2,
        weights=[0.95, 0.05],
        flip_y=0.01,
        random_state=seed,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X_syn, y_syn, test_size=0.25, stratify=y_syn, random_state=seed)

    rows = []
    for name, est in [
        ("Dummy (most_frequent)", DummyClassifier(strategy="most_frequent")),
        ("LogReg (default)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))])),
        ("HistGB (default)", HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=seed)),
    ]:
        est.fit(X_tr, y_tr)
        probs = est.predict_proba(X_te)[:, 1]
        preds = (probs >= 0.5).astype(int)
        rows.append(
            {
                "model": name,
                "acc@0.5": round(float(accuracy_score(y_te, preds)), 4),
                "f1@0.5": round(float(f1_score(y_te, preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
                "pr_auc": round(float(average_precision_score(y_te, probs)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: cv_safe_smote | SMOTE nội suy thiểu số và bẫy rò rỉ khi chạy trước CV ===
def smote_in_fold(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    k_neighbors: int = 5,
    random_state: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh mẫu SMOTE cân bằng lớp thiểu số chỉ dùng dữ liệu của tập train fold."""
    classes, counts = np.unique(y_arr, return_counts=True)
    min_class = classes[int(np.argmin(counts))]
    n_min = int(np.min(counts))
    n_maj = int(np.max(counts))
    n_syn = n_maj - n_min
    if n_syn <= 0 or n_min < 2:
        return X_arr, y_arr

    X_min = X_arr[y_arr == min_class]
    k = min(k_neighbors, n_min - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X_min)
    nbr_indices = nn.kneighbors(X_min, return_distance=False)[:, 1:]

    rng = np.random.default_rng(random_state)
    base_idx = rng.integers(0, n_min, size=n_syn)
    picked = rng.integers(0, k, size=n_syn)
    lam = rng.random(size=(n_syn, 1))
    X_syn = X_min[base_idx] + lam * (X_min[nbr_indices[base_idx, picked]] - X_min[base_idx])

    X_res = np.vstack([X_arr, X_syn])
    y_res = np.concatenate([y_arr, np.full(n_syn, min_class, dtype=y_arr.dtype)])
    return X_res, y_res


def compare_leaky_vs_cv_safe_smote(seed: int = SEED) -> dict[str, dict[str, float]]:
    """Đối chiếu SMOTE sai (trước CV) và SMOTE đúng (chỉ trong từng train fold)."""
    X_syn, y_syn = make_classification(
        n_samples=1600,
        n_features=12,
        n_informative=7,
        n_redundant=2,
        weights=[0.95, 0.05],
        flip_y=0.01,
        random_state=seed,
    )
    X_dev, X_test, y_dev, y_test = train_test_split(X_syn, y_syn, test_size=0.25, stratify=y_syn, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # 1. SAI: Scale + SMOTE toàn bộ X_dev trước khi chia CV -> rò rỉ láng giềng sang val fold
    X_dev_sc = StandardScaler().fit_transform(X_dev)
    X_leaky, y_leaky = smote_in_fold(X_dev_sc, y_dev, random_state=seed)
    leaky_oof = np.zeros(len(y_leaky), dtype=float)
    for tr_i, val_i in cv.split(X_leaky, y_leaky):
        clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=seed)
        clf.fit(X_leaky[tr_i], y_leaky[tr_i])
        leaky_oof[val_i] = clf.predict_proba(X_leaky[val_i])[:, 1]

    # 2. ĐÚNG: Chỉ Scale + SMOTE trên từng train fold, giữ nguyên val fold và test gốc
    safe_oof = np.zeros(len(y_dev), dtype=float)
    for fold_idx, (tr_i, val_i) in enumerate(cv.split(X_dev, y_dev)):
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_dev[tr_i])
        X_val_sc = scaler.transform(X_dev[val_i])
        X_tr_res, y_tr_res = smote_in_fold(X_tr_sc, y_dev[tr_i], random_state=seed + fold_idx)
        clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=seed)
        clf.fit(X_tr_res, y_tr_res)
        safe_oof[val_i] = clf.predict_proba(X_val_sc)[:, 1]

    # Huấn luyện cuối trên toàn Dev để đo Test thực tế
    sc_full = StandardScaler()
    X_dev_full_sc = sc_full.fit_transform(X_dev)
    X_te_full_sc = sc_full.transform(X_test)
    X_res_full, y_res_full = smote_in_fold(X_dev_full_sc, y_dev, random_state=seed)
    final_clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=seed)
    final_clf.fit(X_res_full, y_res_full)
    p_test = final_clf.predict_proba(X_te_full_sc)[:, 1]

    return {
        "leaky_before_cv": {
            "cv_pr_auc": round(float(average_precision_score(y_leaky, leaky_oof)), 4),
            "cv_f1@0.5": round(float(f1_score(y_leaky, (leaky_oof >= 0.5).astype(int))), 4),
        },
        "cv_safe_in_fold": {
            "cv_pr_auc": round(float(average_precision_score(y_dev, safe_oof)), 4),
            "cv_f1@0.5": round(float(f1_score(y_dev, (safe_oof >= 0.5).astype(int))), 4),
        },
        "test_honest": {
            "test_pr_auc": round(float(average_precision_score(y_test, p_test)), 4),
            "test_f1@0.5": round(float(f1_score(y_test, (p_test >= 0.5).astype(int))), 4),
        },
    }


# === SNIPPET: threshold_cost | Tối ưu ngưỡng trên OOF theo F1, F2 và chi phí nghiệp vụ ===
def sweep_optimal_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    cost_fp: float = 1.0,
    cost_fn: float = 6.0,
) -> dict[str, float]:
    """Quét ngưỡng trên OOF để chọn điểm cắt tối ưu cho F1, F2 và tổng chi phí."""
    grid = np.linspace(0.05, 0.95, 181)
    best_f1, best_t_f1 = -1.0, 0.5
    best_f2, best_t_f2 = -1.0, 0.5
    best_cost, best_t_cost = float("inf"), 0.5

    for tau in grid:
        preds = (probs >= tau).astype(int)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        f2 = float(fbeta_score(y_true, preds, beta=2.0, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        cost = cost_fp * float(fp) + cost_fn * float(fn)
        if f1 > best_f1:
            best_f1, best_t_f1 = f1, float(tau)
        if f2 > best_f2:
            best_f2, best_t_f2 = f2, float(tau)
        if cost < best_cost:
            best_cost, best_t_cost = cost, float(tau)

    return {
        "tau_f1": round(best_t_f1, 4),
        "oof_f1": round(best_f1, 4),
        "tau_f2": round(best_t_f2, 4),
        "oof_f2": round(best_f2, 4),
        "tau_cost": round(best_t_cost, 4),
        "oof_cost": round(best_cost, 2),
    }


# === SNIPPET: resample_vs_calib | So sánh class_weight, Threshold Tuning và Calibration trên telecom_churn.csv ===
def evaluate_churn_imbalanced_strategies(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """So sánh các chiến lược xử lý mất cân bằng trên telecom_churn.csv (26.5% churn)."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int).to_numpy()
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    def make_pipe(estimator) -> Pipeline:
        prep = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ]
        )
        return Pipeline([("prep", prep), ("clf", estimator)])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = {
        "LogReg (default)": make_pipe(LogisticRegression(max_iter=1000, random_state=SEED)),
        "LogReg (balanced)": make_pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        "HistGB (balanced)": make_pipe(HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=SEED)),
        "HistGB (balanced + Calibrated)": CalibratedClassifierCV(
            make_pipe(HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=SEED)),
            method="sigmoid",
            cv=cv,
        ),
    }

    rows = []
    for name, model in candidates.items():
        oof_probs = np.zeros(len(y_dev), dtype=float)
        for tr_i, val_i in cv.split(X_dev, y_dev):
            from sklearn.base import clone
            m = clone(model)
            m.fit(X_dev.iloc[tr_i], y_dev[tr_i])
            oof_probs[val_i] = m.predict_proba(X_dev.iloc[val_i])[:, 1]

        opt_tau = sweep_optimal_thresholds(y_dev, oof_probs, cost_fp=1.0, cost_fn=6.0)
        model.fit(X_dev, y_dev)
        p_te = model.predict_proba(X_test)[:, 1]
        pred_05 = (p_te >= 0.5).astype(int)
        _, fp05, fn05, _ = confusion_matrix(y_test, pred_05, labels=[0, 1]).ravel()
        pred_f2 = (p_te >= opt_tau["tau_f2"]).astype(int)
        _, fp, fn, _ = confusion_matrix(y_test, (p_te >= opt_tau["tau_cost"]).astype(int), labels=[0, 1]).ravel()
        rows.append(
            {
                "strategy": name,
                "test_pr_auc": round(float(average_precision_score(y_test, p_te)), 4),
                "test_brier": round(float(brier_score_loss(y_test, p_te)), 4),
                "f1@0.5": round(float(f1_score(y_test, pred_05)), 4),
                "cost@0.5": round(float(1.0 * fp05 + 6.0 * fn05), 1),
                "tau_f2": opt_tau["tau_f2"],
                "f2@tau_f2": round(float(fbeta_score(y_test, pred_f2, beta=2.0)), 4),
                "cost@tau_cost": round(float(1.0 * fp + 6.0 * fn), 1),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    print("=== 1. Bẫy Accuracy và giá trị của PR-AUC trên dữ liệu lệch 5% ===")
    trap_df = demonstrate_accuracy_vs_pr_auc(SEED)
    print(trap_df.to_string(index=False))

    print("\n=== 2. Tác hại rò rỉ khi SMOTE trước CV vs CV-safe SMOTE trong Fold ===")
    smote_cmp = compare_leaky_vs_cv_safe_smote(SEED)
    for k, v in smote_cmp.items():
        print(f"  {k}: {v}")

    print("\n=== 3. So sánh class_weight, Threshold (F1/F2/Cost) và Calibration trên telecom_churn.csv ===")
    churn_df = evaluate_churn_imbalanced_strategies()
    print(churn_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(churn_df["strategy"], churn_df["test_brier"], color="#d97706")
    ax.set_xlabel("Test Brier Score (thấp hơn là xác suất hiệu chỉnh tốt hơn)")
    ax.set_title("Hiệu chỉnh xác suất sau class_weight trên telecom_churn.csv")
    plt.close(fig)


if __name__ == "__main__":
    main()
