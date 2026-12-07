"""Lời giải bài tập ML-02: Làm sạch, Encoding, Scaling và chống Data Leakage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def analyze_preprocessing_snippet() -> dict[str, object]:
    return {
        "split_before_fit": True,
        "ordinal_unknown_value": -1,
        "ohe_unknown_safe": True,
        "imputer_strategy_num": "median",
    }


def fixed_churn_pipeline(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))]).fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    probs = pipe.predict_proba(X_te)[:, 1]
    return {
        "test_accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
    }


def compare_scalers_housing(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]
    scalers = {
        "StandardScaler": StandardScaler(),
        "RobustScaler": RobustScaler(),
        "MinMaxScaler": MinMaxScaler(),
    }
    out: dict[str, float] = {}
    for name, sc in scalers.items():
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", sc)]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("reg", Ridge(alpha=1.0))]).fit(X_tr, y_tr)
        out[name] = round(float(root_mean_squared_error(y_te, pipe.predict(X_te))), 4)
    return out


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")

    ex1 = analyze_preprocessing_snippet()
    ex2 = fixed_churn_pipeline(df_churn)
    ex3 = compare_scalers_housing(df_house)

    assert ex1 == {
        "split_before_fit": True,
        "ordinal_unknown_value": -1,
        "ohe_unknown_safe": True,
        "imputer_strategy_num": "median",
    }
    assert ex2 == {"test_accuracy": 0.8063, "test_roc_auc": 0.8436}
    assert ex3 == {"StandardScaler": 0.5673, "RobustScaler": 0.5668, "MinMaxScaler": 0.7624}

    print("EX1:", ex1)
    print("EX2:", ex2)
    print("EX3:", ex3)
