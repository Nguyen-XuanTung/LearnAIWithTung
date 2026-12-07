"""Lời giải bài tập ML-21: Feature Engineering và Permutation Importance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

ROOT = Path(__file__).resolve().parents[2]


def evaluate_housing_domain_fe(df: pd.DataFrame) -> dict[str, float | int]:
    work = df.copy()
    work["log_area"] = np.log1p(work["area_m2"])
    work["center_proximity"] = 1.0 / (1.0 + work["distance_km"])
    X = work.drop(columns=["price_billion"])
    y = work["price_billion"]
    num_cols = [
        "area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor",
        "log_area", "center_proximity",
    ]
    cat_cols = ["district", "condition"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", prep), ("reg", Ridge(alpha=1.0))])
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    return {"cv_rmse": round(float(-scores.mean()), 4), "n_num_features": len(num_cols)}


def fixed_oof_target_encoding(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition", "listing_tag"]
    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("te", TargetEncoder(cv=5, smooth="auto", target_type="continuous", random_state=42))]), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", prep), ("rf", RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42))]).fit(X_tr, y_tr)
    return {
        "train_rmse": round(float(root_mean_squared_error(y_tr, pipe.predict(X_tr))), 4),
        "test_rmse": round(float(root_mean_squared_error(y_te, pipe.predict(X_te))), 4),
    }


def improve_retail_sales_fe(df: pd.DataFrame) -> dict[str, float]:
    work = df.copy()
    dt = pd.to_datetime(work["date"])
    dow = dt.dt.dayofweek
    work["is_weekend"] = (dow >= 5).astype(int)
    work["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0)
    work["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0)
    split_idx = int(len(work) * 0.80)
    y_tr, y_te = work.iloc[:split_idx]["sales"], work.iloc[split_idx:]["sales"]
    base_cols = ["promo", "is_holiday", "temperature_c"]
    fe_cols = base_cols + ["is_weekend", "sin_dow", "cos_dow"]
    p_base = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))]).fit(work.iloc[:split_idx][base_cols], y_tr)
    p_fe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))]).fit(work.iloc[:split_idx][fe_cols], y_tr)
    b_rmse = float(root_mean_squared_error(y_te, p_base.predict(work.iloc[split_idx:][base_cols])))
    i_rmse = float(root_mean_squared_error(y_te, p_fe.predict(work.iloc[split_idx:][fe_cols])))
    return {
        "baseline_rmse": round(b_rmse, 4),
        "improved_rmse": round(i_rmse, 4),
        "rmse_drop": round(b_rmse - i_rmse, 4),
    }


if __name__ == "__main__":
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    df_retail = pd.read_csv(ROOT / "datasets" / "retail_sales_daily.csv")

    ex1 = evaluate_housing_domain_fe(df_house)

    rng = np.random.default_rng(42)
    df_tag = df_house.copy()
    df_tag["listing_tag"] = [f"TAG_{k:03d}" for k in rng.integers(0, 120, size=len(df_tag))]
    ex2 = fixed_oof_target_encoding(df_tag)

    ex3 = improve_retail_sales_fe(df_retail)

    assert ex1 == {"cv_rmse": 0.5224, "n_num_features": 8}
    assert ex2 == {"train_rmse": 0.414, "test_rmse": 0.9267}
    assert ex3 == {"baseline_rmse": 17.413, "improved_rmse": 14.4279, "rmse_drop": 2.9852}

    print("EX1:", ex1)
    print("EX2:", ex2)
    print("EX3:", ex3)
