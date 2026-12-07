"""Lời giải tham khảo ML-15 (Dạng A-E): Support Vector Machine (SVM) thực dụng."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_svm_diagnostics() -> dict[str, object]:
    return {
        "overfit_config": "C=10.0, gamma=5.0",
        "sv_ratio_warning": 1.0,
        "requires_scaler": True,
        "margin_width_formula": "2 / ||w||",
    }


def compare_cancer_svm_scaling() -> dict[str, float | int]:
    data = load_breast_cancer(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.20, stratify=data.target, random_state=SEED)

    unscaled = SVC(kernel="rbf", C=1.0, random_state=SEED).fit(X_tr, y_tr)
    scaled = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, random_state=SEED))]).fit(X_tr, y_tr)
    return {
        "unscaled_acc": round(float(accuracy_score(y_te, unscaled.predict(X_te))), 4),
        "scaled_acc": round(float(accuracy_score(y_te, scaled.predict(X_te))), 4),
        "unscaled_n_sv": int(np.sum(unscaled.n_support_)),
        "scaled_n_sv": int(np.sum(scaled.named_steps["svm"].n_support_)),
    }


def fixed_linearsvc_auc() -> dict[str, float]:
    data = load_breast_cancer(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.20, stratify=data.target, random_state=SEED)
    pipe = Pipeline([("sc", StandardScaler()), ("svm", LinearSVC(C=1.0, max_iter=5000, random_state=SEED))]).fit(X_tr, y_tr)
    return {
        "test_acc": round(float(accuracy_score(y_te, pipe.predict(X_te))), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, pipe.decision_function(X_te))), 4),
    }


def tune_svm_c_via_cv() -> dict[str, float]:
    data = load_breast_cancer(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.20, stratify=data.target, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    best_c = 1.0
    best_auc = -1.0
    for c_val in (0.1, 1.0, 10.0):
        pipe = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=c_val, gamma="scale", random_state=SEED))])
        auc = float(cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean())
        if auc > best_auc:
            best_auc = auc
            best_c = c_val

    best_pipe = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=best_c, gamma="scale", random_state=SEED))]).fit(
        X_tr, y_tr
    )
    sv_ratio = float(np.sum(best_pipe.named_steps["svm"].n_support_)) / float(len(X_tr))
    return {
        "best_c": float(best_c),
        "best_cv_auc": round(best_auc, 4),
        "test_acc": round(float(accuracy_score(y_te, best_pipe.predict(X_te))), 4),
        "sv_ratio": round(sv_ratio, 4),
    }


def compare_linear_vs_rbf_on_churn(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    def make_pipe(est) -> Pipeline:
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        return Pipeline([("prep", prep), ("svm", est)])

    p_lin = make_pipe(LinearSVC(C=1.0, max_iter=5000, random_state=SEED)).fit(X_tr, y_tr)
    p_rbf = make_pipe(SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=SEED)).fit(X_tr, y_tr)
    return {
        "linear_acc": round(float(accuracy_score(y_te, p_lin.predict(X_te))), 4),
        "linear_auc": round(float(roc_auc_score(y_te, p_lin.decision_function(X_te))), 4),
        "rbf_acc": round(float(accuracy_score(y_te, p_rbf.predict(X_te))), 4),
        "rbf_auc": round(float(roc_auc_score(y_te, p_rbf.predict_proba(X_te)[:, 1])), 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_svm_diagnostics())
    print("EX2:", compare_cancer_svm_scaling())
    print("EX3:", fixed_linearsvc_auc())
    print("EX4:", tune_svm_c_via_cv())
    print("EX5:", compare_linear_vs_rbf_on_churn(df_churn))
