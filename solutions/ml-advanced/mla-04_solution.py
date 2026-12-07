"""Lời giải tham khảo MLA-04 (Dạng A, B, C, D): Permutation Importance, SHAP TreeExplainer và Calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _split_three_way(df: pd.DataFrame):
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def _make_xgb_pipe(max_depth: int = 4, lr: float = 0.06, n_est: int = 140) -> Pipeline:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    clf = xgb.XGBClassifier(
        n_estimators=n_est,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    )
    return Pipeline([("prep", prep), ("clf", clf)])


def analyze_explain_calib_code() -> dict[str, object]:
    return {
        "shap_output_scale": "log-odds (logit)",
        "calibration_split": "X_val (tập hiệu chỉnh độc lập)",
        "sklearn18_api": "FrozenEstimator(pipe)",
        "brier_goal": "Thấp hơn là xác suất hiệu chỉnh tốt hơn",
    }


def top_permutation_features_roc_auc(df: pd.DataFrame) -> dict[str, float]:
    X_train, X_val, _, y_train, y_val, _ = _split_three_way(df)
    pipe = _make_xgb_pipe().fit(X_train, y_train)
    perm = permutation_importance(pipe, X_val, y_val, n_repeats=15, scoring="roc_auc", random_state=SEED, n_jobs=1)
    pairs = sorted(zip(X_val.columns, perm.importances_mean), key=lambda x: x[1], reverse=True)[:3]
    return {col: round(float(val), 4) for col, val in pairs}


def fixed_calibration_sklearn18(df: pd.DataFrame) -> dict[str, float]:
    X_train, X_val, X_test, y_train, y_val, y_test = _split_three_way(df)
    raw_pipe = _make_xgb_pipe(max_depth=6, lr=0.15, n_est=220).fit(X_train, y_train)
    sig_cal = CalibratedClassifierCV(FrozenEstimator(raw_pipe), method="sigmoid").fit(X_val, y_val)

    p_raw = raw_pipe.predict_proba(X_test)[:, 1]
    p_sig = sig_cal.predict_proba(X_test)[:, 1]
    return {
        "raw_brier": round(float(brier_score_loss(y_test, p_raw)), 4),
        "sigmoid_brier": round(float(brier_score_loss(y_test, p_sig)), 4),
        "sigmoid_logloss": round(float(log_loss(y_test, p_sig)), 4),
    }


def apply_shap_global_and_local(df: pd.DataFrame) -> dict[str, object]:
    X_train, _, X_test, y_train, _, _ = _split_three_way(df)
    pipe = _make_xgb_pipe().fit(X_train, y_train)
    X_te_enc = pipe.named_steps["prep"].transform(X_test)
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    sv = explainer(X_te_enc)

    mean_abs = np.abs(sv.values).mean(axis=0)
    top3 = sorted(zip(X_te_enc.columns, mean_abs), key=lambda x: x[1], reverse=True)[:3]
    margin0 = float(sv.base_values[0]) + float(np.sum(sv.values[0]))
    prob0 = float(1.0 / (1.0 + np.exp(-margin0)))
    return {
        "top3_global_shap": {k: round(float(v), 4) for k, v in top3},
        "sample0_prob_from_shap": round(prob0, 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_explain_calib_code())
    print("EX2:", top_permutation_features_roc_auc(df_churn))
    print("EX3:", fixed_calibration_sklearn18(df_churn))
    print("EX4:", apply_shap_global_and_local(df_churn))
