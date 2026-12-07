"""ML-05: Hồi quy đa thức (PolynomialFeatures + Ridge) và trực giác Bias-Variance."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split, validation_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "medical_insurance.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/medical_insurance.csv"


# === SNIPPET: prep | Đọc medical_insurance.csv và tách Train/Test ===
def load_and_split_insurance(csv_path: Path = DATA_PATH):
    """Đọc dữ liệu bảo hiểm y tế và chia Train/Test 80/20 trước khi tạo đặc trưng đa thức."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    return df, X_train, X_test, y_train, y_test


# === SNIPPET: poly_pipe | Xây dựng Pipeline PolynomialFeatures + StandardScaler + Ridge ===
def build_poly_pipeline(degree: int, estimator) -> Pipeline:
    """Mã hóa cột phân loại, tạo đặc trưng đa thức + tương tác bậc degree rồi chuẩn hóa."""
    num_cols = ["age", "bmi", "children"]
    cat_cols = ["smoker", "region"]

    encode_step = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("encode", encode_step),
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def compare_polynomial_degrees(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """So sánh các bậc đa thức 1..5 và tác động điều chuẩn Ridge ở bậc cao."""
    configs = [
        ("Deg 1 (Linear)", 1, LinearRegression()),
        ("Deg 2 (Linear)", 2, LinearRegression()),
        ("Deg 3 (Linear)", 3, LinearRegression()),
        ("Deg 4 (Linear)", 4, LinearRegression()),
        ("Deg 5 (Linear)", 5, LinearRegression()),
        ("Deg 4 + Ridge(50)", 4, Ridge(alpha=50.0)),
        ("Deg 5 + Ridge(50)", 5, Ridge(alpha=50.0)),
    ]
    rows = []
    for label, deg, est in configs:
        pipe = build_poly_pipeline(deg, est)
        pipe.fit(X_train, y_train)
        pred_tr = pipe.predict(X_train)
        pred_te = pipe.predict(X_test)
        n_poly_features = pipe.named_steps["poly"].n_output_features_
        rows.append(
            {
                "config": label,
                "n_features": int(n_poly_features),
                "train_rmse": round(float(root_mean_squared_error(y_train, pred_tr)), 4),
                "test_mae": round(float(mean_absolute_error(y_test, pred_te)), 4),
                "test_rmse": round(float(root_mean_squared_error(y_test, pred_te)), 4),
                "test_r2": round(float(r2_score(y_test, pred_te)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: val_curve | Đường cong Validation Curve (Bias-Variance) qua KFold 5-fold ===
def compute_poly_validation_curve(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Dùng sklearn.model_selection.validation_curve quét bậc đa thức 1..5 trên tập Train."""
    degrees = [1, 2, 3, 4, 5]
    base_pipe = build_poly_pipeline(degree=1, estimator=LinearRegression())
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    train_scores, val_scores = validation_curve(
        base_pipe,
        X_train,
        y_train,
        param_name="poly__degree",
        param_range=degrees,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )
    rows = []
    for idx, deg in enumerate(degrees):
        rows.append(
            {
                "degree": deg,
                "cv_train_rmse": round(float(-train_scores[idx].mean()), 4),
                "cv_val_rmse": round(float(-val_scores[idx].mean()), 4),
                "cv_val_std": round(float(val_scores[idx].std()), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df, X_train, X_test, y_train, y_test = load_and_split_insurance()
    print("=== 1. Tổng quan medical_insurance.csv ===")
    print(f"Shape: {df.shape} | Train: {X_train.shape} | Test: {X_test.shape}")
    print(
        f"Chi phí y tế (triệu đồng): mean={df['charges_million'].mean():.2f}, "
        f"min={df['charges_million'].min():.2f}, max={df['charges_million'].max():.2f}"
    )

    print("\n=== 2. Validation Curve 5-fold CV theo bậc đa thức (Bias-Variance) ===")
    vc_df = compute_poly_validation_curve(X_train, y_train)
    print(vc_df.to_string(index=False))

    print("\n=== 3. So sánh trên tập Test và tác dụng giảm phương sai của Ridge ===")
    cmp_df = compare_polynomial_degrees(X_train, y_train, X_test, y_test)
    print(cmp_df.to_string(index=False))

    best_row = vc_df.loc[vc_df["cv_val_rmse"].idxmin()]
    print(
        f"\nBậc tối ưu trên Validation Curve: degree = {int(best_row['degree'])} "
        f"(CV Val RMSE = {best_row['cv_val_rmse']:.4f} triệu đồng)"
    )

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(vc_df["degree"], vc_df["cv_train_rmse"], marker="o", label="CV Train RMSE")
    ax.plot(vc_df["degree"], vc_df["cv_val_rmse"], marker="s", label="CV Val RMSE")
    ax.set_xlabel("Bậc đa thức (degree)")
    ax.set_ylabel("RMSE (triệu đồng)")
    ax.set_xticks(vc_df["degree"])
    ax.legend()
    plt.close(fig)


if __name__ == "__main__":
    main()
