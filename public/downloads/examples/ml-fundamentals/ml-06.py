"""ML-06: Hồi quy Logistic (LogisticRegression), predict_proba và tinh chỉnh ngưỡng phân loại."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: prep | Đọc telecom_churn.csv và tách phân tầng Train/Test ===
def load_and_split_churn(csv_path: Path = DATA_PATH):
    """Đọc dữ liệu viễn thông và chia train/test 80/20 giữ nguyên tỷ lệ churn."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    return df, X_train, X_test, y_train, y_test


# === SNIPPET: pipeline | Pipeline LogisticRegression và giải thích Odds Ratio ===
def build_logistic_pipeline(C: float = 1.0, class_weight: str | None = None) -> Pipeline:
    """Đóng gói SimpleImputer, StandardScaler, OneHotEncoder và LogisticRegression."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=1000, random_state=SEED)
    return Pipeline([("prep", prep), ("model", clf)])


def evaluate_at_threshold(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict[str, float]:
    """Tính bộ metric phân loại tại ngưỡng xác suất threshold bất kỳ."""
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
    }


# === SNIPPET: threshold | Quét ngưỡng trên OOF Train (chống leakage) và so sánh class_weight ===
def tune_threshold_oof(pipe: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> tuple[float, pd.DataFrame]:
    """Lấy xác suất Out-of-Fold trên Train bằng StratifiedKFold để chọn ngưỡng tối ưu F1."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

    rows = []
    for thr in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]:
        rows.append(evaluate_at_threshold(y_train, oof_probs, thr))
    tbl = pd.DataFrame(rows)
    best_thr = float(tbl.loc[tbl["f1"].idxmax(), "threshold"])
    return best_thr, tbl


def main() -> None:
    df, X_train, X_test, y_train, y_test = load_and_split_churn()
    print("=== 1. Tổng quan telecom_churn.csv ===")
    print(f"Shape: {df.shape} | Tỷ lệ churn=1: {df['churn'].mean():.4f}")
    print(f"Missing columns: {df.isna().sum()[lambda s: s > 0].to_dict()}")

    lr_pipe = build_logistic_pipeline(C=1.0).fit(X_train, y_train)
    probs_tr = lr_pipe.predict_proba(X_train)[:, 1]
    probs_te = lr_pipe.predict_proba(X_test)[:, 1]
    preds_default = lr_pipe.predict(X_test)

    print("\n=== 2. Đánh giá xác suất LogisticRegression (C=1.0) ===")
    print(f"Train LogLoss = {log_loss(y_train, probs_tr):.4f} | ROC-AUC = {roc_auc_score(y_train, probs_tr):.4f}")
    print(
        f"Test  LogLoss = {log_loss(y_test, probs_te):.4f} | "
        f"ROC-AUC = {roc_auc_score(y_test, probs_te):.4f} | "
        f"PR-AUC = {average_precision_score(y_test, probs_te):.4f}"
    )

    fnames = lr_pipe.named_steps["prep"].get_feature_names_out()
    coefs = lr_pipe.named_steps["model"].coef_[0]
    coef_tbl = pd.DataFrame(
        {
            "feature": fnames,
            "coef_log_odds": np.round(coefs, 4),
            "odds_ratio": np.round(np.exp(coefs), 4),
        }
    ).sort_values("coef_log_odds", key=np.abs, ascending=False)
    print("\nTop 6 đặc trưng ảnh hưởng mạnh nhất (Log-odds & Odds Ratio):")
    print(coef_tbl.head(6).to_string(index=False))

    best_thr, oof_tbl = tune_threshold_oof(build_logistic_pipeline(C=1.0), X_train, y_train)
    print("\n=== 3. Quét ngưỡng trên 5-fold OOF Train (chọn ngưỡng theo F1) ===")
    print(oof_tbl.to_string(index=False))
    print(f"Ngưỡng tốt nhất trên OOF Train: threshold = {best_thr:.2f}")

    bal_pipe = build_logistic_pipeline(C=1.0, class_weight="balanced").fit(X_train, y_train)
    probs_bal = bal_pipe.predict_proba(X_test)[:, 1]

    test_cmp = pd.DataFrame(
        [
            {"mode": "Default (tau=0.50)", **evaluate_at_threshold(y_test, probs_te, 0.50)},
            {"mode": f"Tuned OOF (tau={best_thr:.2f})", **evaluate_at_threshold(y_test, probs_te, best_thr)},
            {"mode": "class_weight=balanced (0.50)", **evaluate_at_threshold(y_test, probs_bal, 0.50)},
        ]
    )
    print("\n=== 4. So sánh trên tập Test độc lập ===")
    print(test_cmp.to_string(index=False))
    print("\nBáo cáo chi tiết ở ngưỡng mặc định 0.50:")
    print(classification_report(y_test, preds_default, digits=4))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    RocCurveDisplay.from_estimator(lr_pipe, X_test, y_test, ax=ax, name="LogisticRegression")
    plt.close(fig)


if __name__ == "__main__":
    main()
