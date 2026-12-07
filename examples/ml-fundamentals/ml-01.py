"""ML-01: Machine Learning ứng dụng và Workflow thực tế với pandas và scikit-learn."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[2] / "datasets"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets"


def load_csv(filename: str) -> pd.DataFrame:
    """Đọc CSV cục bộ hoặc tải dự phòng từ GitHub Raw khi chạy trên Google Colab."""
    local_path = DATA_DIR / filename
    source = local_path if local_path.exists() else f"{GITHUB_RAW_BASE}/{filename}"
    return pd.read_csv(source)


# === SNIPPET: eda | Khám phá nhanh hai bài toán thực tế (Phân loại và Hồi quy) ===
def inspect_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc telecom_churn.csv và housing_prices.csv, kiểm tra shape, cột thiếu và phân phối nhãn."""
    df_churn = load_csv("telecom_churn.csv")
    df_house = load_csv("housing_prices.csv")

    print("=== 1. Khám phá nhanh hai bộ dữ liệu thực tế ===")
    print(f"telecom_churn.csv : shape={df_churn.shape}, missing={df_churn.isna().sum()[lambda s: s > 0].to_dict()}")
    print("  Tỷ lệ nhãn churn:", df_churn["churn"].value_counts(normalize=True).round(4).to_dict())
    print(f"housing_prices.csv: shape={df_house.shape}, missing={df_house.isna().sum()[lambda s: s > 0].to_dict()}")
    print(
        f"  Giá nhà (tỷ đồng): mean={df_house['price_billion'].mean():.2f}, "
        f"min={df_house['price_billion'].min():.2f}, max={df_house['price_billion'].max():.2f}"
    )
    return df_churn, df_house


# === SNIPPET: cls_baseline | Baseline phân loại rời bỏ khách hàng (telecom_churn.csv) ===
def run_churn_baseline(df_churn: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Chia phân tầng trước khi tiền xử lý và so sánh DummyClassifier với LogisticRegression."""
    X = df_churn.drop(columns=["churn"])
    y = df_churn["churn"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )

    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    dummy_acc = float(accuracy_score(y_te, dummy.predict(X_te)))

    clf_pipe = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000, random_state=SEED))])
    clf_pipe.fit(X_tr, y_tr)

    y_pred = clf_pipe.predict(X_te)
    y_prob = clf_pipe.predict_proba(X_te)[:, 1]
    metrics = {
        "dummy_acc": round(dummy_acc, 4),
        "test_acc": round(float(accuracy_score(y_te, y_pred)), 4),
        "test_f1": round(float(f1_score(y_te, y_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, y_prob)), 4),
    }
    return clf_pipe, metrics


# === SNIPPET: reg_baseline | Baseline hồi quy dự đoán giá nhà (housing_prices.csv) ===
def run_housing_baseline(df_house: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Xây dựng Pipeline hồi quy với cùng giao diện fit/predict như bài toán phân loại."""
    X = df_house.drop(columns=["price_billion"])
    y = df_house["price_billion"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]

    prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )

    dummy = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
    dummy_rmse = float(root_mean_squared_error(y_te, dummy.predict(X_te)))

    reg_pipe = Pipeline([("prep", prep), ("model", Ridge(alpha=1.0))])
    reg_pipe.fit(X_tr, y_tr)

    y_pred = reg_pipe.predict(X_te)
    metrics = {
        "dummy_rmse": round(dummy_rmse, 4),
        "test_mae": round(float(mean_absolute_error(y_te, y_pred)), 4),
        "test_rmse": round(float(root_mean_squared_error(y_te, y_pred)), 4),
        "test_r2": round(float(r2_score(y_te, y_pred)), 4),
    }
    return reg_pipe, metrics


# === SNIPPET: unsupervised | Học không giám sát (KMeans) gom nhóm khách hàng không dùng nhãn ===
def explore_customer_clusters(df_churn: pd.DataFrame) -> pd.DataFrame:
    """Chạy KMeans trên tập đặc trưng đã chuẩn hóa (không truyền nhãn churn) để khám phá phân khúc."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets"]
    prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    X_scaled = prep.fit_transform(df_churn[num_cols])

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=SEED)
    clusters = kmeans.fit_predict(X_scaled)

    summary = df_churn.assign(cluster=clusters).groupby("cluster", as_index=False).agg(
        count=("churn", "size"),
        avg_tenure=("tenure_months", "mean"),
        avg_fee=("monthly_fee", "mean"),
        avg_tickets=("support_tickets", "mean"),
        churn_rate=("churn", "mean"),
    )
    return summary.round({"avg_tenure": 1, "avg_fee": 1, "avg_tickets": 2, "churn_rate": 4})


def main() -> None:
    df_churn, df_house = inspect_datasets()

    clf_pipe, cls_metrics = run_churn_baseline(df_churn)
    print("\n=== 2. Bài toán Phân loại (telecom_churn.csv) ===")
    print(
        f"DummyClassifier Acc = {cls_metrics['dummy_acc']:.4f} | "
        f"LogisticRegression -> Acc = {cls_metrics['test_acc']:.4f}, "
        f"F1 = {cls_metrics['test_f1']:.4f}, ROC-AUC = {cls_metrics['test_roc_auc']:.4f}"
    )

    sample_customer = pd.DataFrame(
        [
            {
                "tenure_months": 3,
                "monthly_fee": 350.0,
                "usage_gb": 22.0,
                "support_tickets": 4,
                "contract_type": "Month-to-month",
                "payment_method": "E-wallet",
                "is_vip": 0,
            }
        ]
    )
    prob_churn = float(clf_pipe.predict_proba(sample_customer)[0, 1])
    print(f"Dự đoán thử 1 khách hàng mới (3 tháng, 4 ticket, Month-to-month): P(churn) = {prob_churn:.4f}")

    reg_pipe, reg_metrics = run_housing_baseline(df_house)
    print("\n=== 3. Bài toán Hồi quy (housing_prices.csv) ===")
    print(
        f"DummyRegressor RMSE = {reg_metrics['dummy_rmse']:.4f} tỷ | "
        f"Ridge -> MAE = {reg_metrics['test_mae']:.4f} tỷ, "
        f"RMSE = {reg_metrics['test_rmse']:.4f} tỷ, R^2 = {reg_metrics['test_r2']:.4f}"
    )

    sample_house = pd.DataFrame(
        [
            {
                "area_m2": 80.0,
                "bedrooms": 3,
                "bathrooms": 2,
                "distance_km": 4.5,
                "house_age": 6.0,
                "floor": 5,
                "district": "Binh Thanh",
                "condition": "Tot",
            }
        ]
    )
    pred_price = float(reg_pipe.predict(sample_house)[0])
    print(f"Dự đoán thử 1 căn nhà 80m2 Bình Thạnh: {pred_price:.2f} tỷ đồng")

    cluster_df = explore_customer_clusters(df_churn)
    print("\n=== 4. Học không giám sát: KMeans (k=3) trên telecom_churn.csv ===")
    print(cluster_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(cluster_df["cluster"].astype(str), cluster_df["churn_rate"], color=["#2563eb", "#16a34a", "#d97706"])
    ax.set_xlabel("Cụm khách hàng (KMeans)")
    ax.set_ylabel("Tỷ lệ churn thực tế")
    plt.close(fig)


if __name__ == "__main__":
    main()
