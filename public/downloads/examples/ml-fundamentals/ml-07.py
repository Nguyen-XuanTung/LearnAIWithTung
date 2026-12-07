"""ML-07: K-Nearest Neighbors (Classifier & Regressor) và vai trò bắt buộc của StandardScaler."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_wine
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[2] / "datasets"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets"


def load_csv(filename: str) -> pd.DataFrame:
    local_path = DATA_DIR / filename
    source = local_path if local_path.exists() else f"{GITHUB_RAW_BASE}/{filename}"
    return pd.read_csv(source)


# === SNIPPET: scaling_wine | Chứng minh StandardScaler bắt buộc cho KNN trên load_wine ===
def demonstrate_scaling_on_wine() -> dict[str, float]:
    """So sánh KNeighborsClassifier(n_neighbors=5) có và không có StandardScaler trên load_wine."""
    wine = load_wine(as_frame=True)
    X_w, y_w = wine.data, wine.target
    X_tr, X_te, y_tr, y_te = train_test_split(X_w, y_w, test_size=0.25, stratify=y_w, random_state=SEED)

    raw_knn = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
    scaled_knn = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=5))]).fit(X_tr, y_tr)

    pred_raw = raw_knn.predict(X_te)
    pred_scaled = scaled_knn.predict(X_te)
    return {
        "n_samples": int(len(X_w)),
        "n_features": int(X_w.shape[1]),
        "proline_max": round(float(X_w["proline"].max()), 1),
        "hue_max": round(float(X_w["hue"].max()), 2),
        "raw_acc": round(float(accuracy_score(y_te, pred_raw)), 4),
        "raw_f1_macro": round(float(f1_score(y_te, pred_raw, average="macro")), 4),
        "scaled_acc": round(float(accuracy_score(y_te, pred_scaled)), 4),
        "scaled_f1_macro": round(float(f1_score(y_te, pred_scaled, average="macro")), 4),
    }


# === SNIPPET: churn_cv | Pipeline KNN trên telecom_churn.csv và chọn K, weights qua CV ===
def make_churn_knn_pipeline(n_neighbors: int = 5, weights: str = "uniform", metric: str = "euclidean") -> Pipeline:
    """Xây dựng Pipeline tiền xử lý số + OneHot + KNeighborsClassifier."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    return Pipeline(
        [
            ("prep", prep),
            ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric)),
        ]
    )


def tune_knn_on_churn() -> tuple[pd.DataFrame, dict[str, object]]:
    """Quét K và cơ chế trọng số (uniform vs distance) bằng 5-fold Stratified CV trên telecom_churn.csv."""
    df = load_csv("telecom_churn.csv")
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    k_values = [1, 3, 5, 7, 11, 15, 21]
    rows = []
    for weights in ("uniform", "distance"):
        for k in k_values:
            pipe = make_churn_knn_pipeline(n_neighbors=k, weights=weights)
            auc_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
            acc_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy")
            rows.append(
                {
                    "weights": weights,
                    "k": k,
                    "cv_roc_auc": round(float(auc_scores.mean()), 4),
                    "cv_acc": round(float(acc_scores.mean()), 4),
                }
            )
    cv_df = pd.DataFrame(rows)
    best_idx = int(cv_df["cv_roc_auc"].idxmax())
    best_cfg = cv_df.iloc[best_idx]

    best_pipe = make_churn_knn_pipeline(
        n_neighbors=int(best_cfg["k"]), weights=str(best_cfg["weights"])
    ).fit(X_tr, y_tr)
    pred_te = best_pipe.predict(X_te)
    prob_te = best_pipe.predict_proba(X_te)[:, 1]
    test_summary = {
        "best_weights": str(best_cfg["weights"]),
        "best_k": int(best_cfg["k"]),
        "cv_roc_auc": float(best_cfg["cv_roc_auc"]),
        "test_acc": round(float(accuracy_score(y_te, pred_te)), 4),
        "test_f1": round(float(f1_score(y_te, pred_te)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, prob_te)), 4),
    }
    return cv_df, test_summary


# === SNIPPET: knn_reg | KNeighborsRegressor trên housing_prices.csv và giới hạn ngoại suy ===
def evaluate_knn_regressor() -> dict[str, float]:
    """Chạy KNeighborsRegressor trên giá nhà và kiểm tra giới hạn dự đoán khi area_m2 vượt biên Train."""
    df_h = load_csv("housing_prices.csv")
    X = df_h.drop(columns=["price_billion"])
    y = df_h["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )

    knn_reg = Pipeline([("prep", prep), ("knn", KNeighborsRegressor(n_neighbors=7, weights="distance"))])
    knn_reg.fit(X_tr, y_tr)
    pred_te = knn_reg.predict(X_te)

    # Căn biệt thự vượt xa biên train (area_m2 = 450 m2)
    extreme_house = pd.DataFrame(
        [
            {
                "area_m2": 450.0,
                "bedrooms": 6,
                "bathrooms": 5,
                "distance_km": 1.0,
                "house_age": 1.0,
                "floor": 3,
                "district": "Quan 1",
                "condition": "Moi",
            }
        ]
    )
    pred_extreme = float(knn_reg.predict(extreme_house)[0])
    return {
        "test_mae": round(float(mean_absolute_error(y_te, pred_te)), 4),
        "test_rmse": round(float(root_mean_squared_error(y_te, pred_te)), 4),
        "test_r2": round(float(r2_score(y_te, pred_te)), 4),
        "y_train_max": round(float(y_tr.max()), 3),
        "pred_450m2": round(pred_extreme, 3),
    }


def main() -> None:
    wine_res = demonstrate_scaling_on_wine()
    print("=== 1. Tác động bắt buộc của StandardScaler trên load_wine ===")
    print(f"Dataset Wine: {wine_res['n_samples']} mẫu, {wine_res['n_features']} cột (proline max={wine_res['proline_max']} vs hue max={wine_res['hue_max']})")
    print(f"Không StandardScaler: Test Acc = {wine_res['raw_acc']:.4f} | Macro-F1 = {wine_res['raw_f1_macro']:.4f}")
    print(f"Có    StandardScaler: Test Acc = {wine_res['scaled_acc']:.4f} | Macro-F1 = {wine_res['scaled_f1_macro']:.4f}")

    cv_df, churn_res = tune_knn_on_churn()
    print("\n=== 2. Chọn K và weights cho KNeighborsClassifier trên telecom_churn.csv ===")
    print(cv_df.to_string(index=False))
    print(
        f"Mô hình tối ưu: K={churn_res['best_k']}, weights='{churn_res['best_weights']}' "
        f"(CV ROC-AUC = {churn_res['cv_roc_auc']:.4f}) -> "
        f"Test Acc = {churn_res['test_acc']:.4f}, F1 = {churn_res['test_f1']:.4f}, ROC-AUC = {churn_res['test_roc_auc']:.4f}"
    )

    reg_res = evaluate_knn_regressor()
    print("\n=== 3. KNeighborsRegressor trên housing_prices.csv & Giới hạn ngoại suy ===")
    print(
        f"Test MAE = {reg_res['test_mae']:.4f} tỷ | RMSE = {reg_res['test_rmse']:.4f} tỷ | R^2 = {reg_res['test_r2']:.4f}"
    )
    print(
        f"Ngoại suy nhà 450m2 Quận 1: KNN dự đoán {reg_res['pred_450m2']:.3f} tỷ "
        f"(luôn bị chặn dưới y_train_max = {reg_res['y_train_max']:.3f} tỷ)"
    )

    fig, ax = plt.subplots(figsize=(6, 3.2))
    for w_mode in ("uniform", "distance"):
        sub = cv_df[cv_df["weights"] == w_mode]
        ax.plot(sub["k"], sub["cv_roc_auc"], marker="o", label=f"weights={w_mode}")
    ax.set_xlabel("Số láng giềng K")
    ax.set_ylabel("5-fold CV ROC-AUC")
    ax.legend()
    plt.close(fig)


if __name__ == "__main__":
    main()
