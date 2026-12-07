"""Lời giải tham khảo ML-16 (Dạng A-E): Ridge, Lasso và Elastic Net."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, Lasso, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_prep(num_cols: list[str], cat_cols: list[str], scale_num: bool = True) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), num_cols),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                cat_cols,
            ),
        ]
    )


def analyze_regularization_code() -> dict[str, object]:
    return {
        "l1_feature_selection": True,
        "l2_shrinks_together": True,
        "scaler_required": True,
        "zero_weights_penalty": "L1",
    }


def compare_ridge_scaling(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]

    p_scaled = Pipeline([("prep", _make_prep(num_cols, cat_cols, scale_num=True)), ("reg", Ridge(alpha=10.0))]).fit(X_tr, y_tr)
    p_unscaled = Pipeline([("prep", _make_prep(num_cols, cat_cols, scale_num=False)), ("reg", Ridge(alpha=10.0))]).fit(X_tr, y_tr)

    return {
        "scaled_rmse": round(float(root_mean_squared_error(y_te, p_scaled.predict(X_te))), 4),
        "unscaled_rmse": round(float(root_mean_squared_error(y_te, p_unscaled.predict(X_te))), 4),
        "scaled_l2_norm": round(float(np.linalg.norm(p_scaled.named_steps["reg"].coef_)), 4),
        "unscaled_l2_norm": round(float(np.linalg.norm(p_unscaled.named_steps["reg"].coef_)), 4),
    }


def fixed_lasso_pipeline(df: pd.DataFrame) -> dict[str, float | int]:
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]

    pipe = Pipeline([("prep", _make_prep(num_cols, cat_cols, scale_num=True)), ("reg", Lasso(alpha=0.1, max_iter=10000, random_state=SEED))]).fit(
        X_tr, y_tr
    )
    coef = pipe.named_steps["reg"].coef_
    return {
        "test_rmse": round(float(root_mean_squared_error(y_te, pipe.predict(X_te))), 4),
        "nonzero_coefs": int(np.sum(np.abs(coef) > 1e-4)),
    }


def test_lasso_on_collinear_and_noise(df: pd.DataFrame) -> dict[str, float | int]:
    work = df.copy()
    work["area_sqft"] = work["area_m2"] * 10.7639
    rng = np.random.default_rng(SEED)
    noise_cols = []
    for i in range(4):
        col = f"noise_{i}"
        work[col] = rng.normal(0.0, 1.0, size=len(work))
        noise_cols.append(col)

    X = work.drop(columns=["price_billion"])
    y = work["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
    num_cols = ["area_m2", "area_sqft", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"] + noise_cols
    cat_cols = ["district", "condition"]

    pipe = Pipeline([("prep", _make_prep(num_cols, cat_cols, scale_num=True)), ("reg", Lasso(alpha=0.1, max_iter=10000, random_state=SEED))]).fit(
        X_tr, y_tr
    )
    fnames = list(pipe.named_steps["prep"].get_feature_names_out())
    coef_map = dict(zip(fnames, pipe.named_steps["reg"].coef_))
    noise_zeroed = sum(1 for col in noise_cols if abs(coef_map[f"num__{col}"]) <= 1e-4)
    return {
        "area_m2_coef": round(float(coef_map["num__area_m2"]), 4),
        "area_sqft_coef": round(float(coef_map["num__area_sqft"]), 4),
        "noise_zeroed": int(noise_zeroed),
    }


def improve_with_cv_regularization(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]

    ols = Pipeline([("prep", _make_prep(num_cols, cat_cols)), ("reg", LinearRegression())]).fit(X_tr, y_tr)
    ridge_cv = Pipeline([("prep", _make_prep(num_cols, cat_cols)), ("reg", RidgeCV(alphas=np.logspace(-3, 3, 25)))]).fit(X_tr, y_tr)
    enet_cv = Pipeline(
        [
            ("prep", _make_prep(num_cols, cat_cols)),
            ("reg", ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=5, max_iter=10000, random_state=SEED)),
        ]
    ).fit(X_tr, y_tr)

    return {
        "ols_rmse": round(float(root_mean_squared_error(y_te, ols.predict(X_te))), 4),
        "ridge_cv_rmse": round(float(root_mean_squared_error(y_te, ridge_cv.predict(X_te))), 4),
        "ridge_best_alpha": round(float(ridge_cv.named_steps["reg"].alpha_), 4),
        "enet_cv_rmse": round(float(root_mean_squared_error(y_te, enet_cv.predict(X_te))), 4),
        "enet_best_alpha": round(float(enet_cv.named_steps["reg"].alpha_), 4),
        "enet_best_r2": round(float(r2_score(y_te, enet_cv.predict(X_te))), 4),
    }


if __name__ == "__main__":
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    print("EX1:", analyze_regularization_code())
    print("EX2:", compare_ridge_scaling(df_house))
    print("EX3:", fixed_lasso_pipeline(df_house))
    print("EX4:", test_lasso_on_collinear_and_noise(df_house))
    print("EX5:", improve_with_cv_regularization(df_house))
