"""Lời giải tham khảo ML-10 (Dạng A-E): Cây quyết định (Decision Tree)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_tree_pipe(est: DecisionTreeClassifier) -> Pipeline:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                cat_cols,
            ),
        ]
    )
    return Pipeline([("prep", prep), ("model", est)])


def analyze_tree_rules() -> dict[str, object]:
    return {
        "needs_scaler": False,
        "split_criterion": "Gini",
        "root_feature": "cat__contract_type_Month-to-month",
        "unconstrained_risk": "overfitting",
    }


def compare_free_vs_pruned_tree(df: pd.DataFrame) -> dict[str, float | int]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    p_free = _make_tree_pipe(DecisionTreeClassifier(random_state=SEED)).fit(X_tr, y_tr)
    p_pruned = _make_tree_pipe(DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=SEED)).fit(X_tr, y_tr)

    return {
        "free_depth": int(p_free.named_steps["model"].get_depth()),
        "free_train_acc": round(float(accuracy_score(y_tr, p_free.predict(X_tr))), 4),
        "free_test_auc": round(float(roc_auc_score(y_te, p_free.predict_proba(X_te)[:, 1])), 4),
        "pruned_depth": int(p_pruned.named_steps["model"].get_depth()),
        "pruned_train_acc": round(float(accuracy_score(y_tr, p_pruned.predict(X_tr))), 4),
        "pruned_test_auc": round(float(roc_auc_score(y_te, p_pruned.predict_proba(X_te)[:, 1])), 4),
    }


def fixed_tree_pipeline(df: pd.DataFrame) -> dict[str, float | int]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    pipe = _make_tree_pipe(DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=SEED)).fit(X_tr, y_tr)
    return {
        "test_acc": round(float(accuracy_score(y_te, pipe.predict(X_te))), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])), 4),
        "n_leaves": int(pipe.named_steps["model"].get_n_leaves()),
    }


def tune_ccp_alpha_cv(df: pd.DataFrame) -> dict[str, float | int]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    best_alpha = 0.0
    best_cv_auc = -1.0
    for alpha in (0.0, 0.002, 0.005, 0.01):
        pipe = _make_tree_pipe(DecisionTreeClassifier(ccp_alpha=alpha, random_state=SEED))
        cv_auc = float(cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean())
        if cv_auc > best_cv_auc:
            best_cv_auc = cv_auc
            best_alpha = alpha

    best_pipe = _make_tree_pipe(DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=SEED)).fit(X_tr, y_tr)
    return {
        "best_alpha": float(best_alpha),
        "best_cv_auc": round(best_cv_auc, 4),
        "best_n_leaves": int(best_pipe.named_steps["model"].get_n_leaves()),
        "test_auc": round(float(roc_auc_score(y_te, best_pipe.predict_proba(X_te)[:, 1])), 4),
    }


def check_invariance_and_top_features(df: pd.DataFrame) -> dict[str, object]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    p1 = _make_tree_pipe(DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=SEED)).fit(X_tr, y_tr)

    X_tr_scaled = X_tr.copy()
    X_te_scaled = X_te.copy()
    X_tr_scaled["monthly_fee"] = X_tr_scaled["monthly_fee"] * 1000.0
    X_te_scaled["monthly_fee"] = X_te_scaled["monthly_fee"] * 1000.0
    p2 = _make_tree_pipe(DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=SEED)).fit(X_tr_scaled, y_tr)

    fnames = list(p1.named_steps["prep"].get_feature_names_out())
    imps = p1.named_steps["model"].feature_importances_
    top3 = [fnames[i] for i in np.argsort(imps)[-3:][::-1]]
    return {
        "scale_invariant": bool(np.array_equal(p1.predict(X_te), p2.predict(X_te_scaled))),
        "top3_features": top3,
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_tree_rules())
    print("EX2:", compare_free_vs_pruned_tree(df_churn))
    print("EX3:", fixed_tree_pipeline(df_churn))
    print("EX4:", tune_ccp_alpha_cv(df_churn))
    print("EX5:", check_invariance_and_top_features(df_churn))
