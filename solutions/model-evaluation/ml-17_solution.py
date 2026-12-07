"""Lời giải bài tập ML-17 (Dạng A-D): Đánh giá hồi quy, phân loại, tối ưu ngưỡng và calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_evaluation_code() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích cấu trúc chia tập, metric và hiệu chuẩn xác suất."""
    return {
        "val_split_purpose": "Chọn ngưỡng quyết định tau* trên tập Validation để không làm rò rỉ tập Test.",
        "roc_input_type": "predict_proba",
        "pr_auc_when_imbalanced": True,
        "calibration_metric": "brier_score",
    }


def evaluate_churn_validation(df_churn: pd.DataFrame) -> dict[str, float]:
    """Dạng B (Chỉnh sửa code): Tính ROC-AUC, PR-AUC, F1@0.5 và Brier score trên Validation."""
    X = df_churn.drop(columns=["churn"])
    y = df_churn["churn"]
    X_tv, _, y_tv, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]).fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_va)[:, 1]
    preds = (probs >= 0.50).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_va, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_va, probs)), 4),
        "f1_at_05": round(float(f1_score(y_va, preds, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_va, probs)), 4),
    }


def fixed_housing_evaluation(df_housing: pd.DataFrame) -> dict[str, float]:
    """Dạng C (Debug): Sửa lỗi quên drop target, rò rỉ scaling trước split và API cũ squared=False."""
    X = df_housing.drop(columns=["price_billion"])
    y = df_housing["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", prep), ("model", LinearRegression())]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    return {
        "mae": round(float(mean_absolute_error(y_te, pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_te, pred)), 4),
        "r2": round(float(r2_score(y_te, pred)), 4),
    }


def select_churn_cost_threshold(
    df_churn: pd.DataFrame, fp_cost: float = 1.0, fn_cost: float = 5.0
) -> dict[str, float]:
    """Dạng D (Áp dụng): Tối ưu ngưỡng theo chi phí trên Validation và kiểm chứng 1 lần trên Test."""
    X = df_churn.drop(columns=["churn"])
    y = df_churn["churn"]
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]).fit(X_tr, y_tr)

    val_probs = pipe.predict_proba(X_va)[:, 1]
    y_va_arr = y_va.to_numpy()
    best_tau = 0.5
    min_cost = float("inf")
    for tau in np.round(np.linspace(0.10, 0.90, 33), 4):
        preds = (val_probs >= tau).astype(int)
        _, fp, fn, _ = confusion_matrix(y_va_arr, preds).ravel()
        cost = fp_cost * float(fp) + fn_cost * float(fn)
        if cost < min_cost:
            min_cost = cost
            best_tau = float(tau)

    test_probs = pipe.predict_proba(X_te)[:, 1]
    test_preds = (test_probs >= best_tau).astype(int)
    _, fp_te, fn_te, _ = confusion_matrix(y_te.to_numpy(), test_preds).ravel()
    return {
        "best_tau": round(best_tau, 4),
        "test_recall": round(float(recall_score(y_te, test_preds, zero_division=0)), 4),
        "test_precision": round(float(precision_score(y_te, test_preds, zero_division=0)), 4),
        "test_cost": round(fp_cost * float(fp_te) + fn_cost * float(fn_te), 1),
    }


if __name__ == "__main__":
    df_c = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    df_h = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    print("EX1:", analyze_evaluation_code())
    print("EX2:", evaluate_churn_validation(df_c))
    print("EX3:", fixed_housing_evaluation(df_h))
    print("EX4:", select_churn_cost_threshold(df_c, fp_cost=1.0, fn_cost=5.0))
