"""Lời giải tham khảo ML-11 (Dạng A-E): Random Forest, Bagging và Extra Trees."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_ensemble_pipe(est) -> Pipeline:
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


def analyze_ensemble_theory() -> dict[str, object]:
    return {
        "oob_fraction_approx": 0.368,
        "rf_decorrelates_via": "max_features",
        "var_floor_term": "rho * sigma^2",
        "needs_scaler": False,
    }


def evaluate_rf_with_oob(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    pipe = _make_ensemble_pipe(
        RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=4, oob_score=True, random_state=SEED
        )
    ).fit(X_tr, y_tr)
    return {
        "train_acc": round(float(accuracy_score(y_tr, pipe.predict(X_tr))), 4),
        "oob_acc": round(float(pipe.named_steps["model"].oob_score_), 4),
        "test_acc": round(float(accuracy_score(y_te, pipe.predict(X_te))), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])), 4),
    }


def fixed_extratrees_oob(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    pipe = _make_ensemble_pipe(
        ExtraTreesClassifier(n_estimators=200, bootstrap=True, oob_score=True, random_state=SEED)
    ).fit(X_tr, y_tr)
    return {
        "oob_acc": round(float(pipe.named_steps["model"].oob_score_), 4),
        "test_acc": round(float(accuracy_score(y_te, pipe.predict(X_te))), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])), 4),
    }


def compute_top3_permutation_importance(df: pd.DataFrame) -> list[tuple[str, float]]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    pipe = _make_ensemble_pipe(
        RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=4, random_state=SEED)
    ).fit(X_tr, y_tr)
    perm = permutation_importance(pipe, X_te, y_te, n_repeats=10, scoring="roc_auc", random_state=SEED)
    pairs = [(col, round(float(imp), 4)) for col, imp in zip(X_te.columns, perm.importances_mean)]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs[:3]


def compare_tree_vs_ensembles(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    models = {
        "DecisionTree": DecisionTreeClassifier(random_state=SEED),
        "Bagging": BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED), n_estimators=200, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, random_state=SEED),
    }
    out: dict[str, dict[str, float]] = {}
    for name, est in models.items():
        pipe = _make_ensemble_pipe(est).fit(X_tr, y_tr)
        out[name] = {
            "test_acc": round(float(accuracy_score(y_te, pipe.predict(X_te))), 4),
            "test_roc_auc": round(float(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])), 4),
        }
    return out


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_ensemble_theory())
    print("EX2:", evaluate_rf_with_oob(df_churn))
    print("EX3:", fixed_extratrees_oob(df_churn))
    print("EX4:", compute_top3_permutation_importance(df_churn))
    print("EX5:", compare_tree_vs_ensembles(df_churn))
