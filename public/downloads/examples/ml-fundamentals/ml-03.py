"""ML-03: Hồi quy tuyến tính (Linear Regression) thực chiến với pandas, scikit-learn, matplotlib và statsmodels."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
GITHUB_RAW_URL = (
    "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"
)

NUM_COLS = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
CAT_COLS = ["district", "condition"]


def load_housing_data() -> pd.DataFrame:
    """Đọc dữ liệu giá nhà từ kho cục bộ hoặc GitHub Raw khi chạy trên Google Colab."""
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    return pd.read_csv(source)


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính bộ tứ chỉ số hồi quy chuẩn: MAE, MSE, RMSE và R^2."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Tạo ColumnTransformer xử lý missing, scaling và one-hot encoding chống rò rỉ."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUM_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ]
    )


# === SNIPPET: simple_vs_multiple | Simple vs Multiple Linear Regression bằng scikit-learn ===
def fit_simple_and_multiple(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, object]:
    """Huấn luyện Simple Linear Regression (area_m2) và Multiple Linear Regression Pipeline."""
    simple_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", LinearRegression()),
        ]
    )
    simple_pipe.fit(X_train[["area_m2"]], y_train)
    simple_pred_tr = simple_pipe.predict(X_train[["area_m2"]])
    simple_pred_te = simple_pipe.predict(X_test[["area_m2"]])

    multi_pipe = Pipeline(
        steps=[
            ("prep", make_preprocessor(scale_numeric=True)),
            ("reg", LinearRegression()),
        ]
    )
    multi_pipe.fit(X_train, y_train)
    multi_pred_tr = multi_pipe.predict(X_train)
    multi_pred_te = multi_pipe.predict(X_test)

    prep = multi_pipe.named_steps["prep"]
    reg = multi_pipe.named_steps["reg"]
    coef_df = pd.DataFrame(
        {
            "feature": prep.get_feature_names_out(),
            "coef": reg.coef_,
            "abs_coef": np.abs(reg.coef_),
        }
    ).sort_values("abs_coef", ascending=False)

    return {
        "simple_pipe": simple_pipe,
        "multi_pipe": multi_pipe,
        "simple_train": compute_metrics(y_train, simple_pred_tr),
        "simple_test": compute_metrics(y_test, simple_pred_te),
        "multi_train": compute_metrics(y_train, multi_pred_tr),
        "multi_test": compute_metrics(y_test, multi_pred_te),
        "multi_pred_test": multi_pred_te,
        "coef_df": coef_df,
    }


# === SNIPPET: residual_and_statsmodels | Phân tích phần dư, vẽ chẩn đoán và suy luận statsmodels ===
def analyze_residuals_and_statsmodels(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    y_pred_test: np.ndarray,
) -> dict[str, object]:
    """Kiểm tra phần dư trên Test, vẽ 2 biểu đồ chẩn đoán và chạy OLS suy luận với statsmodels."""
    residuals = y_test.to_numpy(dtype=np.float64) - y_pred_test
    diag_df = X_test[["area_m2", "district", "condition"]].copy()
    diag_df["y_true"] = y_test.to_numpy()
    diag_df["y_pred"] = np.round(y_pred_test, 3)
    diag_df["residual"] = np.round(residuals, 3)
    diag_df["abs_err"] = np.abs(diag_df["residual"])
    worst_cases = diag_df.sort_values("abs_err", ascending=False).head(4)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_test, y_pred_test, alpha=0.65, color="#1d4ed8", edgecolors="white")
    lims = [float(min(y_test.min(), y_pred_test.min())), float(max(y_test.max(), y_pred_test.max()))]
    axes[0].plot(lims, lims, "--", color="#dc2626", linewidth=1.5, label="y_hat = y")
    axes[0].set_title("Thực tế vs Dự đoán (Test)")
    axes[0].set_xlabel("Giá thực tế (tỷ đồng)")
    axes[0].set_ylabel("Giá dự đoán (tỷ đồng)")
    axes[0].legend()

    axes[1].scatter(y_pred_test, residuals, alpha=0.65, color="#0f766e", edgecolors="white")
    axes[1].axhline(0.0, linestyle="--", color="#dc2626", linewidth=1.5)
    axes[1].set_title("Phần dư vs Giá dự đoán")
    axes[1].set_xlabel("Giá dự đoán (tỷ đồng)")
    axes[1].set_ylabel("Phần dư e = y - y_hat")
    plt.tight_layout()
    plt.close(fig)

    # Suy luận thống kê với statsmodels trên các biến số của tập Train (sau khi điền thiếu bằng median Train)
    train_medians = X_train[NUM_COLS].median()
    X_sm = sm.add_constant(X_train[NUM_COLS].fillna(train_medians), has_constant="add")
    ols_res = sm.OLS(y_train.to_numpy(dtype=np.float64), X_sm).fit()
    summary_table = pd.DataFrame(
        {
            "coef": ols_res.params.round(4),
            "std_err": ols_res.bse.round(4),
            "p_value": ols_res.pvalues.round(4),
        }
    )

    return {
        "resid_mean": float(np.mean(residuals)),
        "resid_std": float(np.std(residuals)),
        "resid_min": float(np.min(residuals)),
        "resid_max": float(np.max(residuals)),
        "worst_cases": worst_cases,
        "sm_r2": float(ols_res.rsquared),
        "sm_adj_r2": float(ols_res.rsquared_adj),
        "sm_cond_num": float(ols_res.condition_number),
        "sm_table": summary_table,
    }


# === SNIPPET: model_comparison | So sánh Dummy, Linear, Ridge, Lasso và Random Forest cùng CV/Test ===
def compare_regression_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> pd.DataFrame:
    """So sánh 5 mô hình trên cùng 5-fold KFold CV (Train) và đánh giá 1 lần trên Test."""
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = [
        ("Dummy (Mean)", DummyRegressor(strategy="mean")),
        ("LinearRegression", LinearRegression()),
        ("Ridge (alpha=5.0)", Ridge(alpha=5.0)),
        ("Lasso (alpha=0.05)", Lasso(alpha=0.05, max_iter=5000)),
        ("RandomForest (150)", RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1)),
    ]

    large_mask = X_test["area_m2"] >= 180.0
    rows: list[dict[str, object]] = []
    for name, est in candidates:
        pipe = Pipeline(steps=[("prep", make_preprocessor(scale_numeric=True)), ("model", est)])
        cv_rmse = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
        pipe.fit(X_train, y_train)
        pred_te = pipe.predict(X_test)
        m_te = compute_metrics(y_test, pred_te)
        large_rmse = (
            float(root_mean_squared_error(y_test[large_mask], pred_te[large_mask]))
            if large_mask.any()
            else float("nan")
        )
        rows.append(
            {
                "model": name,
                "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
                "cv_rmse_std": round(float(cv_rmse.std()), 4),
                "test_mae": round(m_te["mae"], 4),
                "test_rmse": round(m_te["rmse"], 4),
                "test_r2": round(m_te["r2"], 4),
                "large_house_rmse": round(large_rmse, 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df = load_housing_data()
    X = df[NUM_COLS + CAT_COLS]
    y = df["price_billion"]

    print("=== 1. Khám phá nhanh dữ liệu housing_prices.csv ===")
    print(f"Shape: {df.shape} | Missing distance_km: {int(df['distance_km'].isna().sum())} | house_age: {int(df['house_age'].isna().sum())}")
    print(
        f"price_billion -> min={y.min():.3f}, median={y.median():.3f}, max={y.max():.3f}, std={y.std():.3f}"
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    res = fit_simple_and_multiple(X_train, X_test, y_train, y_test)
    s_reg = res["simple_pipe"].named_steps["reg"]  # type: ignore[index]
    m_reg = res["multi_pipe"].named_steps["reg"]   # type: ignore[index]
    print("\n=== 2. Simple vs Multiple Linear Regression ===")
    print(
        f"Simple (area_m2 only): price = {s_reg.coef_[0]:.4f} * area_m2 + ({s_reg.intercept_:.4f})"
    )
    print(
        f"  Simple Train -> MAE={res['simple_train']['mae']:.4f}, RMSE={res['simple_train']['rmse']:.4f}, R2={res['simple_train']['r2']:.4f}"
    )
    print(
        f"  Simple Test  -> MAE={res['simple_test']['mae']:.4f}, RMSE={res['simple_test']['rmse']:.4f}, R2={res['simple_test']['r2']:.4f}"
    )
    print(
        f"  Multi  Train -> MAE={res['multi_train']['mae']:.4f}, RMSE={res['multi_train']['rmse']:.4f}, R2={res['multi_train']['r2']:.4f}"
    )
    print(
        f"  Multi  Test  -> MAE={res['multi_test']['mae']:.4f}, RMSE={res['multi_test']['rmse']:.4f}, R2={res['multi_test']['r2']:.4f} | intercept={m_reg.intercept_:.4f}"
    )
    print("Top 8 đặc trưng ảnh hưởng mạnh nhất (đã chuẩn hóa biến số):")
    print(res["coef_df"].head(8).round(4).to_string(index=False))

    diag = analyze_residuals_and_statsmodels(
        X_train, X_test, y_train, y_test, res["multi_pred_test"]  # type: ignore[arg-type]
    )
    print("\n=== 3. Phân tích phần dư và suy luận statsmodels OLS ===")
    print(
        f"Residuals (Test) -> mean={diag['resid_mean']:.4f}, std={diag['resid_std']:.4f}, "
        f"min={diag['resid_min']:.4f}, max={diag['resid_max']:.4f}"
    )
    print("4 mẫu Test có sai số tuyệt đối lớn nhất:")
    print(diag["worst_cases"].to_string(index=False))
    print(
        f"statsmodels OLS (numeric only) -> R2={diag['sm_r2']:.4f}, Adj_R2={diag['sm_adj_r2']:.4f}, "
        f"Condition Number={diag['sm_cond_num']:.1f}"
    )
    print(diag["sm_table"].to_string())

    comp_df = compare_regression_models(X_train, X_test, y_train, y_test)
    print("\n=== 4. So sánh 5 mô hình (5-fold CV & Test, kèm nhóm biệt thự >= 180 m2) ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
