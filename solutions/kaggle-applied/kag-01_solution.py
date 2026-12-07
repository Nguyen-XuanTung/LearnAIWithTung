"""Lời giải tham khảo KAG-01 (Dạng A-D): Quy trình Kaggle, Metric, Baseline và CV/OOF."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def audit_kaggle_setup() -> dict[str, object]:
    """Dạng A: Đọc cấu hình cuộc thi để xác định metric, kiểu đầu ra và CV đúng."""
    return {
        "cv_strategy": "GroupKFold",
        "output_method": "predict_proba",
        "leakage_safe": True,
        "test_blend_rule": "average_fold_probabilities",
    }


def compute_oof_and_test_probs(df: pd.DataFrame) -> dict[str, float]:
    """Dạng B: Chạy 5-fold StratifiedKFold cho LogisticRegression, lưu OOF và trung bình Test."""
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_dev = X_dev.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X_dev), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)

    for tr, va in skf.split(X_dev, y_dev):
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
        pipe.fit(X_dev.iloc[tr], y_dev[tr])
        oof[va] = pipe.predict_proba(X_dev.iloc[va])[:, 1]
        test_pred += pipe.predict_proba(X_test)[:, 1] / 5.0

    return {
        "oof_auc": round(float(roc_auc_score(y_dev, oof)), 4),
        "oof_logloss": round(float(log_loss(y_dev, oof)), 4),
        "test_avg_auc": round(float(roc_auc_score(y_test, test_pred)), 4),
    }


def fix_leaky_metric_and_cv(df: pd.DataFrame) -> dict[str, float]:
    """Dạng C: Sửa lỗi tính tiền xử lý ngoài fold và dùng nhãn 0/1 thay cho xác suất khi chấm AUC."""
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    oof = np.zeros(len(X), dtype=np.float64)
    for tr, va in skf.split(X, y):
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
        pipe.fit(X.iloc[tr], y[tr])
        oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]

    return {
        "clean_oof_auc": round(float(roc_auc_score(y, oof)), 4),
        "clean_oof_logloss": round(float(log_loss(y, oof)), 4),
        "clean_oof_acc": round(float(accuracy_score(y, (oof >= 0.5).astype(int))), 4),
    }


def compare_baselines_oof(df: pd.DataFrame) -> dict[str, float]:
    """Dạng F: So sánh DummyClassifier(prior), LogisticRegression và LightGBM trên cùng 5-fold OOF."""
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models = {
        "Dummy": lambda: DummyClassifier(strategy="prior"),
        "LogReg": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
        "LightGBM": lambda: lgb.LGBMClassifier(
            n_estimators=80, learning_rate=0.05, max_depth=4, num_leaves=15,
            min_child_samples=20, random_state=SEED, n_jobs=2, verbose=-1
        ),
    }
    out = {}
    for name, factory in models.items():
        oof = np.zeros(len(X), dtype=np.float64)
        for tr, va in skf.split(X, y):
            prep = ColumnTransformer(
                [
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
                ]
            )
            pipe = Pipeline([("prep", prep), ("clf", factory())]).fit(X.iloc[tr], y[tr])
            oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]
        out[name] = round(float(roc_auc_score(y, oof)), 4)
    return out


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", audit_kaggle_setup())
    print("EX2:", compute_oof_and_test_probs(df_churn))
    print("EX3:", fix_leaky_metric_and_cv(df_churn))
    print("EX4:", compare_baselines_oof(df_churn))
