"""Lời giải tham khảo MLA-02 (Dạng A, B, C, F): Ensemble, Voting, Stacking OOF và Blending."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_bases() -> list[tuple[str, Pipeline]]:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    lr_prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    tree_prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    return [
        ("logreg", Pipeline([("prep", lr_prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])),
        ("rf", Pipeline([("prep", tree_prep), ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=5, random_state=SEED, n_jobs=1))])),
        ("lgbm", Pipeline([("prep", tree_prep), ("clf", lgb.LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=15, min_child_samples=15, random_state=SEED, n_jobs=1, verbose=-1))])),
    ]


def analyze_stacking_code() -> dict[str, object]:
    return {
        "oof_leakage_safe": True,
        "stack_method_used": "predict_proba",
        "meta_input_cols": 3,
        "why_regularize_meta": "Dự đoán của các mô hình nền tương quan cao nên meta-learner cần phạt L2 (C nhỏ) để tránh đa cộng tuyến.",
    }


def train_weighted_soft_voting(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    voter = VotingClassifier(estimators=_make_bases(), voting="soft", weights=[1.0, 1.0, 2.0])
    voter.fit(X_dev, y_dev)
    probs = voter.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
    }


def fixed_blending_holdout(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)

    val_cols, test_cols = [], []
    for _, pipe in _make_bases():
        pipe.fit(X_tr, y_tr)
        val_cols.append(pipe.predict_proba(X_val)[:, 1])
        test_cols.append(pipe.predict_proba(X_test)[:, 1])

    Z_val = np.column_stack(val_cols)
    Z_test = np.column_stack(test_cols)
    meta = LogisticRegression(max_iter=1000, C=0.2, random_state=SEED).fit(Z_val, y_val)
    p_te = meta.predict_proba(Z_test)[:, 1]
    return {
        "test_roc_auc": round(float(roc_auc_score(y_test, p_te)), 4),
        "test_logloss": round(float(log_loss(y_test, p_te)), 4),
    }


def compare_single_vs_ensembles(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    lgbm_only = _make_bases()[2][1].fit(X_dev, y_dev)
    soft_voter = VotingClassifier(estimators=_make_bases(), voting="soft", weights=[1.0, 1.0, 2.0]).fit(X_dev, y_dev)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    stacker = StackingClassifier(
        estimators=_make_bases(),
        final_estimator=LogisticRegression(max_iter=1000, C=0.2, random_state=SEED),
        cv=cv,
        stack_method="predict_proba",
        n_jobs=1,
    ).fit(X_dev, y_dev)

    return {
        "Single_LGBM": round(float(average_precision_score(y_test, lgbm_only.predict_proba(X_test)[:, 1])), 4),
        "Voting_Soft_Weighted": round(float(average_precision_score(y_test, soft_voter.predict_proba(X_test)[:, 1])), 4),
        "Stacking_OOF": round(float(average_precision_score(y_test, stacker.predict_proba(X_test)[:, 1])), 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_stacking_code())
    print("EX2:", train_weighted_soft_voting(df_churn))
    print("EX3:", fixed_blending_holdout(df_churn))
    print("EX4:", compare_single_vs_ensembles(df_churn))
