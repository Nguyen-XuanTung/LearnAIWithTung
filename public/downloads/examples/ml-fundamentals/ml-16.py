"""ML-16: Ridge, Lasso, Elastic Net và RidgeCV thực chiến trên dữ liệu giá nhà."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"


# === SNIPPET: prep | Đọc housing_prices.csv và tách Train/Test chống leakage ===
def load_and_split_housing(csv_path: Path = DATA_PATH):
    """Đọc dữ liệu giá nhà và chia train/test 80/20 trước mọi phép chuẩn hóa."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    return df, X_train, X_test, y_train, y_test


def build_preprocessor(num_cols: list[str], cat_cols: list[str], scale_num: bool = True) -> ColumnTransformer:
    """Tạo ColumnTransformer cho cột số (tùy chọn StandardScaler) và cột phân loại."""
    num_steps: list[tuple[str, object]] = [("imp", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("sc", StandardScaler()))
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


# === SNIPPET: pipeline | So sánh OLS, Ridge, Lasso và ElasticNet trong Pipeline ===
def compare_regularized_models(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Huấn luyện và so sánh nghiệm OLS với Ridge, Lasso, ElasticNet trên cùng split."""
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]

    candidates = {
        "OLS": LinearRegression(),
        "Ridge(alpha=10)": Ridge(alpha=10.0),
        "Lasso(alpha=0.05)": Lasso(alpha=0.05, max_iter=5000, random_state=SEED),
        "ElasticNet(0.05, 0.5)": ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=SEED),
    }

    rows = []
    fitted: dict[str, Pipeline] = {}
    for name, est in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols, scale_num=True)), ("model", est)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        pred_tr = pipe.predict(X_train)
        pred_te = pipe.predict(X_test)
        coef = pipe.named_steps["model"].coef_
        rows.append(
            {
                "model": name,
                "train_rmse": round(float(root_mean_squared_error(y_train, pred_tr)), 4),
                "test_mae": round(float(mean_absolute_error(y_test, pred_te)), 4),
                "test_rmse": round(float(root_mean_squared_error(y_test, pred_te)), 4),
                "test_r2": round(float(r2_score(y_test, pred_te)), 4),
                "nonzero_coefs": int(np.sum(np.abs(coef) > 1e-6)),
                "l2_norm": round(float(np.linalg.norm(coef)), 4),
            }
        )
    return pd.DataFrame(rows), fitted


# === SNIPPET: cv_tuning | Chọn alpha tự động bằng RidgeCV, LassoCV, ElasticNetCV ===
def run_cv_regularization(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Dò siêu tham số alpha trên thang logarit bên trong Pipeline và kiểm chứng vai trò StandardScaler."""
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]

    ridge_cv = Pipeline(
        [
            ("prep", build_preprocessor(num_cols, cat_cols, scale_num=True)),
            ("model", RidgeCV(alphas=np.logspace(-2, 3, 40))),
        ]
    ).fit(X_train, y_train)

    lasso_cv = Pipeline(
        [
            ("prep", build_preprocessor(num_cols, cat_cols, scale_num=True)),
            ("model", LassoCV(alphas=np.logspace(-4, 0, 40), cv=5, max_iter=5000, random_state=SEED)),
        ]
    ).fit(X_train, y_train)

    enet_cv = Pipeline(
        [
            ("prep", build_preprocessor(num_cols, cat_cols, scale_num=True)),
            ("model", ElasticNetCV(alphas=np.logspace(-4, 0, 30), l1_ratio=[0.2, 0.5, 0.8], cv=5, max_iter=5000, random_state=SEED)),
        ]
    ).fit(X_train, y_train)

    ridge_unscaled = Pipeline(
        [
            ("prep", build_preprocessor(num_cols, cat_cols, scale_num=False)),
            ("model", Ridge(alpha=10.0)),
        ]
    ).fit(X_train, y_train)

    rows = []
    for name, pipe in [
        ("RidgeCV (scaled)", ridge_cv),
        ("LassoCV (scaled)", lasso_cv),
        ("ElasticNetCV (scaled)", enet_cv),
        ("Ridge(alpha=10, unscaled)", ridge_unscaled),
    ]:
        pred_te = pipe.predict(X_test)
        est = pipe.named_steps["model"]
        best_alpha = float(getattr(est, "alpha_", getattr(est, "alpha", 0.0)))
        rows.append(
            {
                "model": name,
                "alpha": round(best_alpha, 4),
                "test_rmse": round(float(root_mean_squared_error(y_test, pred_te)), 4),
                "test_r2": round(float(r2_score(y_test, pred_te)), 4),
                "nonzero_coefs": int(np.sum(np.abs(est.coef_) > 1e-6)),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: collinear_noise | Thí nghiệm đa cộng tuyến và lọc biến nhiễu ===
def test_collinearity_and_noise(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Thêm cột đa cộng tuyến mạnh (area_sqft) và 8 cột nhiễu để quan sát phản ứng của OLS, Ridge, Lasso."""
    rng = np.random.default_rng(SEED)
    X_tr_aug = X_train.copy()
    X_te_aug = X_test.copy()

    # Tạo biến đa cộng tuyến gần như hoàn hảo với area_m2
    X_tr_aug["area_sqft"] = X_tr_aug["area_m2"] * 10.7639 + rng.normal(0.0, 0.05, size=len(X_tr_aug))
    X_te_aug["area_sqft"] = X_te_aug["area_m2"] * 10.7639 + rng.normal(0.0, 0.05, size=len(X_te_aug))

    noise_cols = [f"noise_{i}" for i in range(8)]
    for col in noise_cols:
        X_tr_aug[col] = rng.normal(0.0, 1.0, size=len(X_tr_aug))
        X_te_aug[col] = rng.normal(0.0, 1.0, size=len(X_te_aug))

    num_cols = ["area_m2", "area_sqft", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"] + noise_cols
    cat_cols = ["district", "condition"]

    models = {
        "OLS": LinearRegression(),
        "RidgeCV": RidgeCV(alphas=np.logspace(-2, 3, 40)),
        "LassoCV": LassoCV(alphas=np.logspace(-4, 0, 40), cv=5, max_iter=8000, random_state=SEED),
        "ElasticNetCV": ElasticNetCV(alphas=np.logspace(-4, 0, 30), l1_ratio=[0.3, 0.5, 0.8], cv=5, max_iter=8000, random_state=SEED),
    }

    rows = []
    for name, est in models.items():
        pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols, scale_num=True)), ("model", est)])
        pipe.fit(X_tr_aug, y_train)
        pred_te = pipe.predict(X_te_aug)
        fnames = list(pipe.named_steps["prep"].get_feature_names_out())
        coefs = pipe.named_steps["model"].coef_
        coef_map = dict(zip(fnames, coefs))
        noise_kept = sum(1 for c in noise_cols if abs(coef_map[f"num__{c}"]) > 1e-4)
        rows.append(
            {
                "model": name,
                "test_rmse": round(float(root_mean_squared_error(y_test, pred_te)), 4),
                "w_area_m2": round(float(coef_map["num__area_m2"]), 4),
                "w_area_sqft": round(float(coef_map["num__area_sqft"]), 4),
                "noise_kept": f"{noise_kept}/{len(noise_cols)}",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df, X_train, X_test, y_train, y_test = load_and_split_housing()
    print("=== 1. Tổng quan housing_prices.csv ===")
    print(f"Shape: {df.shape} | Train: {X_train.shape} | Test: {X_test.shape}")

    print("\n=== 2. So sánh OLS, Ridge, Lasso, ElasticNet (alpha cố định) ===")
    cmp_df, fitted = compare_regularized_models(X_train, y_train, X_test, y_test)
    print(cmp_df.to_string(index=False))

    print("\n=== 3. Dò alpha tự động qua Cross-Validation & Tác động StandardScaler ===")
    cv_df = run_cv_regularization(X_train, y_train, X_test, y_test)
    print(cv_df.to_string(index=False))

    print("\n=== 4. Thí nghiệm thêm area_sqft (đa cộng tuyến) + 8 cột nhiễu ===")
    aug_df = test_collinearity_and_noise(X_train, y_train, X_test, y_test)
    print(aug_df.to_string(index=False))

    # Kiểm tra hệ số bị Lasso(0.05) đưa về 0 trên dữ liệu gốc
    lasso_pipe = fitted["Lasso(alpha=0.05)"]
    fnames = lasso_pipe.named_steps["prep"].get_feature_names_out()
    l_coefs = lasso_pipe.named_steps["model"].coef_
    zeroed = [name for name, val in zip(fnames, l_coefs) if abs(val) <= 1e-6]
    print(f"\nCác đặc trưng bị Lasso(alpha=0.05) đưa về 0: {zeroed}")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ols_coefs = fitted["OLS"].named_steps["model"].coef_
    ridge_coefs = fitted["Ridge(alpha=10)"].named_steps["model"].coef_
    idx = np.arange(len(fnames))
    ax.bar(idx - 0.2, ols_coefs, width=0.4, label="OLS")
    ax.bar(idx + 0.2, ridge_coefs, width=0.4, label="Ridge(alpha=10)")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.legend()
    plt.close(fig)


if __name__ == "__main__":
    main()
