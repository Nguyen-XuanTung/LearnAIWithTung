"""Lời giải tham khảo ML-06 (Dạng A-E): Hồi quy Logistic cho phân loại."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_churn_prep() -> ColumnTransformer:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                cat_cols,
            ),
        ]
    )


def interpret_logistic_coefs() -> dict[str, str]:
    return {
        "highest_risk_feature": "contract_type_Month-to-month",
        "lowest_risk_feature": "contract_type_Two year",
        "odds_ratio_gt_1_means": "Tăng odds rời bỏ",
        "probability_function": "sigmoid",
    }


def evaluate_thresholds(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    pipe = Pipeline([("prep", _make_churn_prep()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]).fit(
        X_tr, y_tr
    )
    prob = pipe.predict_proba(X_te)[:, 1]
    out: dict[str, dict[str, float]] = {}
    for tau in (0.30, 0.50):
        pred = (prob >= tau).astype(int)
        out[f"tau_{tau:.2f}"] = {
            "precision": round(float(precision_score(y_te, pred)), 4),
            "recall": round(float(recall_score(y_te, pred)), 4),
            "f1": round(float(f1_score(y_te, pred)), 4),
        }
    return out


def fix_roc_auc_and_scaler(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    pipe = Pipeline([("prep", _make_churn_prep()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]).fit(
        X_tr, y_tr
    )
    hard_pred = pipe.predict(X_te)
    prob = pipe.predict_proba(X_te)[:, 1]
    return {
        "wrong_auc_with_predict": round(float(roc_auc_score(y_te, hard_pred)), 4),
        "true_roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
        "test_log_loss": round(float(log_loss(y_te, prob)), 4),
    }


def tune_threshold_with_oof(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    pipe = Pipeline([("prep", _make_churn_prep()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_prob = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]

    best_tau = 0.50
    best_oof_f1 = -1.0
    for tau in (0.25, 0.30, 0.35, 0.40, 0.50):
        f1 = float(f1_score(y_tr, (oof_prob >= tau).astype(int)))
        if f1 > best_oof_f1:
            best_oof_f1 = f1
            best_tau = tau

    pipe.fit(X_tr, y_tr)
    test_prob = pipe.predict_proba(X_te)[:, 1]
    test_pred = (test_prob >= best_tau).astype(int)
    return {
        "best_oof_threshold": float(best_tau),
        "best_oof_f1": round(best_oof_f1, 4),
        "test_f1_at_best": round(float(f1_score(y_te, test_pred)), 4),
        "test_recall_at_best": round(float(recall_score(y_te, test_pred)), 4),
    }


def compare_class_weight(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    p_def = Pipeline([("prep", _make_churn_prep()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]).fit(X_tr, y_tr)
    p_bal = Pipeline(
        [("prep", _make_churn_prep()), ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED))]
    ).fit(X_tr, y_tr)

    pred_def = p_def.predict(X_te)
    pred_bal = p_bal.predict(X_te)
    return {
        "default_acc": round(float(accuracy_score(y_te, pred_def)), 4),
        "default_recall": round(float(recall_score(y_te, pred_def)), 4),
        "default_f1": round(float(f1_score(y_te, pred_def)), 4),
        "balanced_acc": round(float(accuracy_score(y_te, pred_bal)), 4),
        "balanced_recall": round(float(recall_score(y_te, pred_bal)), 4),
        "balanced_f1": round(float(f1_score(y_te, pred_bal)), 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", interpret_logistic_coefs())
    print("EX2:", evaluate_thresholds(df_churn))
    print("EX3:", fix_roc_auc_and_scaler(df_churn))
    print("EX4:", tune_threshold_with_oof(df_churn))
    print("EX5:", compare_class_weight(df_churn))
