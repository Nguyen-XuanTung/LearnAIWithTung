"""Lời giải bài tập ML-18 (Dạng A, B, C, F): Validation strategies, OOF và chống Data Leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_leakage_scenario() -> dict[str, object]:
    """Dạng A (Đọc code): Phát hiện lỗi rò rỉ chuẩn hóa và tách sai cấu trúc nhóm."""
    return {
        "has_scaling_leakage": True,
        "has_group_leakage": True,
        "correct_splitter": "GroupKFold",
        "fix_summary": "Đưa StandardScaler vào trong Pipeline và thay KFold bằng GroupKFold theo patient_id.",
    }


def compute_churn_oof_metrics(df_churn: pd.DataFrame, n_splits: int = 5) -> dict[str, object]:
    """Dạng B (Chỉnh sửa code): Thu thập dự đoán OOF sạch qua StratifiedKFold trên tập Dev."""
    X = df_churn.drop(columns=["churn"])
    y = df_churn["churn"]
    X_dev, _, y_dev, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_probs = np.empty(len(X_dev), dtype=np.float64)
    fold_aucs: list[float] = []

    for tr_idx, va_idx in skf.split(X_dev, y_dev):
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
        pipe.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
        probs = pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = probs
        fold_aucs.append(round(float(roc_auc_score(y_dev.iloc[va_idx], probs)), 4))

    return {
        "fold_aucs": fold_aucs,
        "oof_roc_auc": round(float(roc_auc_score(y_dev, oof_probs)), 4),
        "oof_pr_auc": round(float(average_precision_score(y_dev, oof_probs)), 4),
    }


def fixed_group_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Dạng C (Debug): Sửa rò rỉ SelectKBest ngoài CV và Group Leakage bằng Pipeline + GroupKFold."""
    k_eff = min(8, X.shape[1])
    pipe = Pipeline(
        [
            ("select", SelectKBest(score_func=f_classif, k=k_eff)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    scores = cross_val_score(pipe, X, y, groups=groups, cv=GroupKFold(n_splits=5))
    return round(float(scores.mean()), 4)


def compare_time_cv_leakage(df_retail: pd.DataFrame) -> dict[str, float]:
    """Dạng F (So sánh): Định lượng chênh lệch RMSE giữa KFold(shuffle=True) và TimeSeriesSplit."""
    df_sorted = df_retail.sort_values("date").reset_index(drop=True).copy()
    df_sorted["t_idx"] = np.arange(len(df_sorted), dtype=float)
    X = df_sorted[["t_idx", "promo", "is_holiday", "temperature_c"]].to_numpy()
    y = df_sorted["sales"].to_numpy()

    knn = KNeighborsRegressor(n_neighbors=3)
    kf_rmse = -cross_val_score(
        knn, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=SEED), scoring="neg_root_mean_squared_error"
    ).mean()
    ts_rmse = -cross_val_score(
        knn, X, y, cv=TimeSeriesSplit(n_splits=5), scoring="neg_root_mean_squared_error"
    ).mean()
    return {
        "kfold_leaky_rmse": round(float(kf_rmse), 4),
        "timeseriessplit_clean_rmse": round(float(ts_rmse), 4),
    }


if __name__ == "__main__":
    df_c = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    df_r = pd.read_csv(ROOT / "datasets" / "retail_sales_daily.csv")

    rng = np.random.default_rng(SEED)
    n_groups, per_grp = 25, 8
    groups_demo = np.repeat(np.arange(n_groups), per_grp)
    X_grp_base, _ = make_classification(n_samples=n_groups * per_grp, n_features=16, n_informative=4, random_state=SEED)
    X_grp_demo = X_grp_base + rng.normal(0.0, 0.2, size=X_grp_base.shape)
    y_grp_demo = rng.integers(0, 2, size=n_groups)[groups_demo]

    print("EX1:", analyze_leakage_scenario())
    print("EX2:", compute_churn_oof_metrics(df_c, n_splits=5))
    print("EX3:", fixed_group_cv(X_grp_demo, y_grp_demo, groups_demo))
    print("EX4:", compare_time_cv_leakage(df_r))
