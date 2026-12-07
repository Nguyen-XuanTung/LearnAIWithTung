"""EV-03: Baseline, chẩn đoán Bias-Variance (Learning Curve) và Error Analysis có cấu trúc."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_predict, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
HOUSING_PATH = ROOT / "datasets" / "housing_prices.csv"
CHURN_PATH = ROOT / "datasets" / "telecom_churn.csv"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets"


def load_csv(local_path: Path, filename: str) -> pd.DataFrame:
    """Đọc CSV cục bộ hoặc tải từ GitHub raw khi chạy trên môi trường độc lập."""
    source = local_path if local_path.exists() else f"{GITHUB_RAW_BASE}/{filename}"
    return pd.read_csv(source)


def build_housing_prep() -> ColumnTransformer:
    num_h = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_h = ["district", "condition"]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_h),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_h),
        ]
    )


def build_churn_prep() -> ColumnTransformer:
    num_c = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_c = ["contract_type", "payment_method"]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_c),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_c),
        ]
    )


# === SNIPPET: baselines | Tầng Baseline từ Dummy đến Linear/Logistic và Tree ===
def run_baseline_ladder():
    """Đo mốc tối thiểu bằng DummyRegressor/DummyClassifier và Baseline tuyến tính."""
    df_h = load_csv(HOUSING_PATH, "housing_prices.csv")
    Xh, yh = df_h.drop(columns=["price_billion"]), df_h["price_billion"]
    Xh_tr, Xh_te, yh_tr, yh_te = train_test_split(Xh, yh, test_size=0.20, random_state=SEED)

    h_rows = []
    for name, est in [
        ("DummyRegressor(median)", DummyRegressor(strategy="median")),
        ("LinearRegression", LinearRegression()),
        ("GradientBoosting", GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=SEED)),
    ]:
        pipe = Pipeline([("prep", build_housing_prep()), ("reg", est)]).fit(Xh_tr, yh_tr)
        tr_rmse = root_mean_squared_error(yh_tr, pipe.predict(Xh_tr))
        te_rmse = root_mean_squared_error(yh_te, pipe.predict(Xh_te))
        te_mae = mean_absolute_error(yh_te, pipe.predict(Xh_te))
        h_rows.append({"model": name, "train_rmse": round(float(tr_rmse), 4), "test_rmse": round(float(te_rmse), 4), "test_mae": round(float(te_mae), 4)})

    df_c = load_csv(CHURN_PATH, "telecom_churn.csv")
    Xc, yc = df_c.drop(columns=["churn"]), df_c["churn"]
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.20, stratify=yc, random_state=SEED)

    c_rows = []
    for name, est in [
        ("DummyClassifier(most_freq)", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=SEED)),
        ("RandomForest(depth=6)", RandomForestClassifier(n_estimators=150, max_depth=6, random_state=SEED)),
    ]:
        pipe = Pipeline([("prep", build_churn_prep()), ("clf", est)]).fit(Xc_tr, yc_tr)
        tr_auc = roc_auc_score(yc_tr, pipe.predict_proba(Xc_tr)[:, 1])
        te_auc = roc_auc_score(yc_te, pipe.predict_proba(Xc_te)[:, 1])
        c_rows.append({"model": name, "train_auc": round(float(tr_auc), 4), "test_auc": round(float(te_auc), 4), "gap": round(float(tr_auc - te_auc), 4)})

    return pd.DataFrame(h_rows), pd.DataFrame(c_rows), (Xh_tr, Xh_te, yh_tr, yh_te), (Xc_tr, Xc_te, yc_tr, yc_te)


# === SNIPPET: learning_curves | Chẩn đoán High Bias vs High Variance bằng learning_curve ===
def diagnose_learning_curves(Xh_tr: pd.DataFrame, yh_tr: pd.Series) -> pd.DataFrame:
    """Chạy learning_curve trên tập Train để phân biệt Underfitting (High Bias) và Overfitting (High Variance)."""
    specs = {
        "HighBias: Tree(depth=2)": DecisionTreeRegressor(max_depth=2, random_state=SEED),
        "Balanced: LinearRegression": LinearRegression(),
        "HighVar: Tree(depth=None)": DecisionTreeRegressor(random_state=SEED),
    }

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (label, est) in zip(axes, specs.items()):
        pipe = Pipeline([("prep", build_housing_prep()), ("reg", est)])
        sizes, tr_sc, va_sc = learning_curve(
            pipe,
            Xh_tr,
            yh_tr,
            cv=5,
            train_sizes=np.linspace(0.2, 1.0, 5),
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        tr_mean = np.abs(-tr_sc.mean(axis=1))
        va_mean = np.abs(-va_sc.mean(axis=1))
        ax.plot(sizes, tr_mean, "o-", label="Train RMSE")
        ax.plot(sizes, va_mean, "s-", label="Val RMSE")
        ax.set_title(label, fontsize=9.5)
        ax.set_xlabel("Train size")
        ax.legend(fontsize=8)
        rows.append(
            {
                "regime": label,
                "n_76_tr": round(float(tr_mean[0]), 4),
                "n_76_va": round(float(va_mean[0]), 4),
                "n_384_tr": round(float(tr_mean[-1]), 4),
                "n_384_va": round(float(va_mean[-1]), 4),
                "gap_final": round(float(va_mean[-1] - tr_mean[-1]), 4),
            }
        )
    axes[0].set_ylabel("RMSE (tỷ)")
    plt.tight_layout()
    plt.close(fig)
    return pd.DataFrame(rows)


# === SNIPPET: error_analysis | Error Analysis có cấu trúc trên các ca dự đoán sai nặng nhất ===
def structured_error_analysis(Xh_tr: pd.DataFrame, yh_tr: pd.Series, Xc_tr: pd.DataFrame, yc_tr: pd.Series):
    """Dùng Out-of-Fold trên tập Train để phân tích lỗi theo phân khúc mà không chạm vào Test."""
    # 1. Error Analysis hồi quy giá nhà (OOF trên 480 căn Train)
    lr_pipe = Pipeline([("prep", build_housing_prep()), ("reg", LinearRegression())])
    oof_h = cross_val_predict(lr_pipe, Xh_tr, yh_tr, cv=5)
    err_h = Xh_tr.copy()
    err_h["y_true"] = yh_tr.to_numpy()
    err_h["y_pred"] = oof_h
    err_h["abs_err"] = np.abs(err_h["y_true"] - err_h["y_pred"])
    err_h["area_bucket"] = pd.cut(err_h["area_m2"], bins=[0, 60, 100, 150, 500])

    top5_h = err_h.sort_values("abs_err", ascending=False)[["area_m2", "district", "condition", "y_true", "y_pred", "abs_err"]].head(5).round(3)
    slice_area_h = err_h.groupby("area_bucket", observed=False)["abs_err"].agg(["count", "mean", "max"]).round(3)

    # 2. Error Analysis phân loại churn (OOF trên 640 khách Train)
    clf_pipe = Pipeline([("prep", build_churn_prep()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_c = cross_val_predict(clf_pipe, Xc_tr, yc_tr, cv=skf, method="predict_proba")[:, 1]
    err_c = Xc_tr.copy()
    err_c["y_true"] = yc_tr.to_numpy()
    err_c["prob"] = oof_c
    err_c["prob_err"] = np.abs(err_c["y_true"] - err_c["prob"])
    err_c["wrong_05"] = ((err_c["prob"] >= 0.5).astype(int) != err_c["y_true"]).astype(int)

    top5_c = err_c.sort_values("prob_err", ascending=False)[["tenure_months", "contract_type", "support_tickets", "y_true", "prob", "prob_err"]].head(5).round(3)
    slice_contract_c = err_c.groupby("contract_type")[["wrong_05", "prob_err"]].agg({"wrong_05": ["count", "mean"], "prob_err": "mean"}).round(3)
    return top5_h, slice_area_h, top5_c, slice_contract_c


def main() -> None:
    h_df, c_df, (Xh_tr, Xh_te, yh_tr, yh_te), (Xc_tr, Xc_te, yc_tr, yc_te) = run_baseline_ladder()
    print("=== 1. Tầng Baseline cho Hồi quy (housing_prices.csv) ===")
    print(h_df.to_string(index=False))

    print("\n=== 2. Tầng Baseline cho Phân loại (telecom_churn.csv) ===")
    print(c_df.to_string(index=False))

    print("\n=== 3. Learning Curve chẩn đoán High Bias vs High Variance (housing Train, 5-fold CV) ===")
    lc_df = diagnose_learning_curves(Xh_tr, yh_tr)
    print(lc_df.to_string(index=False))

    top5_h, slice_area_h, top5_c, slice_contract_c = structured_error_analysis(Xh_tr, yh_tr, Xc_tr, yc_tr)
    print("\n=== 4. Error Analysis Hồi quy (OOF trên Train, không đụng Test) ===")
    print("Top 5 căn nhà sai số lớn nhất:")
    print(top5_h.to_string())
    print("\nSai số theo phân khúc diện tích:")
    print(slice_area_h.to_string())

    print("\n=== 5. Error Analysis Phân loại (OOF trên Train, telecom_churn.csv) ===")
    print("Top 5 ca dự đoán tự tin sai nhất:")
    print(top5_c.to_string())
    print("\nTỷ lệ lỗi theo loại hợp đồng:")
    print(slice_contract_c.to_string())


if __name__ == "__main__":
    main()
