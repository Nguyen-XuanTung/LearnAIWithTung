"""Lời giải bài tập ML-03: Hồi quy tuyến tính thực chiến với pandas, scikit-learn và statsmodels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
CAT_COLS = ["district", "condition"]


def analyze_housing_pipeline() -> dict[str, object]:
    """Dạng A: Phân tích Pipeline LinearRegression chuẩn chống data leakage."""
    return {
        "has_data_leakage": False,
        "imputer_fit_scope": "train_only",
        "unknown_district_behavior": "zero_vector",
        "extrapolates_linearly": True,
    }


def run_feature_modified_regression(df: pd.DataFrame) -> dict[str, float]:
    """Dạng B: Tạo thêm đặc trưng tỷ lệ và thử biến đổi mục tiêu log1p."""
    work = df.copy()
    rooms_safe = work["bedrooms"].clip(lower=1)
    work["m2_per_room"] = work["area_m2"] / rooms_safe
    work["bath_per_bed"] = work["bathrooms"] / rooms_safe

    num_cols = [
        "area_m2",
        "bedrooms",
        "bathrooms",
        "distance_km",
        "house_age",
        "floor",
        "m2_per_room",
        "bath_per_bed",
    ]
    cat_cols = ["district", "condition"]
    X = work[num_cols + cat_cols]
    y = work["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)

    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    pipe = Pipeline([("prep", prep), ("model", Ridge(alpha=1.0))])
    ttr = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    ttr.fit(X_tr, y_tr)
    preds = ttr.predict(X_te)
    return {
        "test_mae": round(float(mean_absolute_error(y_te, preds)), 4),
        "test_rmse": round(float(root_mean_squared_error(y_te, preds)), 4),
        "test_r2": round(float(r2_score(y_te, preds)), 4),
    }


def fixed_housing_regressor(df: pd.DataFrame, single_house: dict[str, float]) -> dict[str, float]:
    """Dạng C: Sửa 3 lỗi rò rỉ dữ liệu, shape 1D và API deprecated."""
    cols = ["area_m2", "distance_km"]
    X = df[cols]
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", LinearRegression()),
        ]
    )
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    test_rmse = float(root_mean_squared_error(y_te, preds))
    single_df = pd.DataFrame([single_house])[cols]
    single_pred = float(pipe.predict(single_df)[0])
    return {"test_rmse": round(test_rmse, 4), "single_pred": round(single_pred, 4)}


def compare_ols_vs_huber(df: pd.DataFrame) -> dict[str, object]:
    """Dạng E: Đối chiếu OLS và HuberRegressor trước ngoại lai và đọc p-value statsmodels."""
    X = df[NUM_COLS + CAT_COLS]
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CAT_COLS,
            ),
        ]
    )
    ols_pipe = Pipeline([("prep", prep), ("m", LinearRegression())]).fit(X_tr, y_tr)
    hub_pipe = Pipeline([("prep", prep), ("m", HuberRegressor(max_iter=1000))]).fit(X_tr, y_tr)
    p_ols = ols_pipe.predict(X_te)
    p_hub = hub_pipe.predict(X_te)
    std_mask = X_te["area_m2"] < 180.0
    X_sm = sm.add_constant(X_tr[NUM_COLS].fillna(X_tr[NUM_COLS].median()), has_constant="add")
    sm_res = sm.OLS(y_tr.to_numpy(dtype=float), X_sm).fit()
    weakest = str(sm_res.pvalues.drop("const").idxmax())
    return {
        "ols_test_mae": round(float(mean_absolute_error(y_te, p_ols)), 4),
        "huber_test_mae": round(float(mean_absolute_error(y_te, p_hub)), 4),
        "ols_std_mae": round(float(mean_absolute_error(y_te[std_mask], p_ols[std_mask])), 4),
        "huber_std_mae": round(float(mean_absolute_error(y_te[std_mask], p_hub[std_mask])), 4),
        "weakest_num_feature": weakest,
    }


def benchmark_insurance_models(df: pd.DataFrame) -> list[dict[str, object]]:
    """Dạng F: So sánh Linear, Ridge, Lasso và RandomForest trên medical_insurance.csv."""
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    num_cols = list(X.select_dtypes(include="number").columns)
    cat_cols = [c for c in X.columns if c not in num_cols]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)

    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = [
        ("LinearRegression", LinearRegression()),
        ("Ridge", Ridge(alpha=1.0)),
        ("Lasso", Lasso(alpha=0.2, max_iter=5000)),
        ("RandomForest", RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=1)),
    ]
    results = []
    for name, est in models:
        pipe = Pipeline([("prep", prep), ("m", est)])
        cv_rmse = float(-cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error").mean())
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        results.append(
            {
                "model": name,
                "cv_rmse": round(cv_rmse, 2),
                "test_rmse": round(float(root_mean_squared_error(y_te, pred)), 2),
                "test_r2": round(float(r2_score(y_te, pred)), 4),
            }
        )
    return sorted(results, key=lambda r: float(r["test_rmse"]))  # type: ignore[arg-type]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    df_house = pd.read_csv(root / "datasets" / "housing_prices.csv")
    df_ins = pd.read_csv(root / "datasets" / "medical_insurance.csv")
    print("ex1:", analyze_housing_pipeline())
    print("ex2:", run_feature_modified_regression(df_house))
    print("ex3:", fixed_housing_regressor(df_house, {"area_m2": 80.0, "distance_km": 4.0}))
    print("ex4:", compare_ols_vs_huber(df_house))
    print("ex5:", benchmark_insurance_models(df_ins))
