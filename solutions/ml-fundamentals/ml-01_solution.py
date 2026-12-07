"""Lời giải tham khảo ML-01 (Dạng A-E): Machine Learning ứng dụng và Workflow thực tế."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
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


def _make_housing_prep() -> ColumnTransformer:
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]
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


def analyze_churn_workflow(df: pd.DataFrame) -> dict[str, object]:
    missing_cols = [col for col in df.columns if df[col].isna().any()]
    return {
        "split_before_prep": True,
        "leakage_safe": True,
        "missing_cols": missing_cols,
        "task_type": "binary_classification",
    }


def evaluate_churn_baseline_and_lr(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    lr_pipe = Pipeline([("prep", _make_churn_prep()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]).fit(X_tr, y_tr)

    pred_dummy = dummy.predict(X_te)
    pred_lr = lr_pipe.predict(X_te)
    prob_lr = lr_pipe.predict_proba(X_te)[:, 1]
    return {
        "dummy_acc": round(float(accuracy_score(y_te, pred_dummy)), 4),
        "lr_acc": round(float(accuracy_score(y_te, pred_lr)), 4),
        "lr_roc_auc": round(float(roc_auc_score(y_te, prob_lr)), 4),
    }


def fixed_housing_pipeline(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
    pipe = Pipeline([("prep", _make_housing_prep()), ("reg", Ridge(alpha=1.0))]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    return {
        "mae": round(float(mean_absolute_error(y_te, pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_te, pred)), 4),
        "r2": round(float(r2_score(y_te, pred)), 4),
    }


def segment_churn_customers(df: pd.DataFrame) -> dict[str, object]:
    cluster_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets"]
    prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    X_proc = prep.fit_transform(df[cluster_cols])
    km = KMeans(n_clusters=3, n_init=10, random_state=SEED)
    labels = km.fit_predict(X_proc)

    work = df[["churn"]].copy()
    work["cluster"] = labels
    rates = sorted([round(float(v), 4) for v in work.groupby("cluster")["churn"].mean()])
    sil = round(float(silhouette_score(X_proc, labels)), 4)
    return {"cluster_churn_rates_sorted": rates, "silhouette": sil}


def compare_housing_cv_baselines(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
    }
    out = {}
    for name, est in models.items():
        pipe = Pipeline([("prep", _make_housing_prep()), ("reg", est)])
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")
        out[name] = round(float(-scores.mean()), 4)
    return out


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    print("EX1:", analyze_churn_workflow(df_churn))
    print("EX2:", evaluate_churn_baseline_and_lr(df_churn))
    print("EX3:", fixed_housing_pipeline(df_house))
    print("EX4:", segment_churn_customers(df_churn))
    print("EX5:", compare_housing_cv_baselines(df_house))
