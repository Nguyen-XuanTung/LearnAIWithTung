"""Lời giải tham khảo ML-05 (Dạng A-E): Hồi quy đa thức và trực giác Bias-Variance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_base_prep() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "bmi", "children"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["smoker", "region"]),
        ]
    )


def diagnose_validation_curve() -> dict[str, object]:
    return {
        "underfit_degree": 1,
        "best_degree": 3,
        "overfit_degree": 5,
        "high_variance_sign": "Train RMSE giảm mạnh nhưng CV Val RMSE tăng vọt",
    }


def evaluate_polynomial_degrees(df: pd.DataFrame) -> dict[int, dict[str, float | int]]:
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    out: dict[int, dict[str, float | int]] = {}
    for deg in (1, 2, 3, 4):
        pipe = Pipeline(
            [
                ("prep", _make_base_prep()),
                ("poly", PolynomialFeatures(degree=deg, include_bias=False)),
                ("reg", LinearRegression()),
            ]
        ).fit(X_tr, y_tr)
        n_feat = int(pipe.named_steps["poly"].n_output_features_)
        rmse = round(float(root_mean_squared_error(y_te, pipe.predict(X_te))), 4)
        out[deg] = {"n_features": n_feat, "test_rmse": rmse}
    return out


def fix_exploding_degree5(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    unreg = Pipeline(
        [
            ("prep", _make_base_prep()),
            ("poly", PolynomialFeatures(degree=5, include_bias=False)),
            ("reg", LinearRegression()),
        ]
    ).fit(X_tr, y_tr)

    reg_pipe = Pipeline(
        [
            ("prep", _make_base_prep()),
            ("poly", PolynomialFeatures(degree=5, include_bias=False)),
            ("post_sc", StandardScaler()),
            ("reg", Ridge(alpha=50.0)),
        ]
    ).fit(X_tr, y_tr)

    return {
        "unregularized_deg5_rmse": round(float(root_mean_squared_error(y_te, unreg.predict(X_te))), 4),
        "ridge_deg5_rmse": round(float(root_mean_squared_error(y_te, reg_pipe.predict(X_te))), 4),
    }


def select_degree_via_cv(df: pd.DataFrame) -> dict[str, object]:
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, random_state=SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    cv_map: dict[int, float] = {}
    for deg in (1, 2, 3):
        pipe = Pipeline(
            [
                ("prep", _make_base_prep()),
                ("poly", PolynomialFeatures(degree=deg, include_bias=False)),
                ("post_sc", StandardScaler()),
                ("reg", Ridge(alpha=10.0)),
            ]
        )
        scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error")
        cv_map[deg] = round(float(-scores.mean()), 4)
    best_deg = min(cv_map, key=cv_map.get)  # type: ignore[arg-type]
    return {"cv_rmse_by_deg": cv_map, "best_degree": int(best_deg)}


def compare_linear_vs_poly_ridge(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    lin = Pipeline([("prep", _make_base_prep()), ("reg", LinearRegression())]).fit(X_tr, y_tr)
    poly2 = Pipeline(
        [
            ("prep", _make_base_prep()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("post_sc", StandardScaler()),
            ("reg", Ridge(alpha=10.0)),
        ]
    ).fit(X_tr, y_tr)

    pred_lin = lin.predict(X_te)
    pred_poly = poly2.predict(X_te)
    return {
        "linear_rmse": round(float(root_mean_squared_error(y_te, pred_lin)), 4),
        "poly2_ridge_rmse": round(float(root_mean_squared_error(y_te, pred_poly)), 4),
        "r2_gain": round(float(r2_score(y_te, pred_poly) - r2_score(y_te, pred_lin)), 4),
    }


if __name__ == "__main__":
    df_ins = pd.read_csv(ROOT / "datasets" / "medical_insurance.csv")
    print("EX1:", diagnose_validation_curve())
    print("EX2:", evaluate_polynomial_degrees(df_ins))
    print("EX3:", fix_exploding_degree5(df_ins))
    print("EX4:", select_degree_via_cv(df_ins))
    print("EX5:", compare_linear_vs_poly_ridge(df_ins))
