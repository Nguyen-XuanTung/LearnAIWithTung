"""TS-01: Lag features, Rolling statistics, Baseline và TimeSeriesSplit trên retail_sales_daily.csv."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "retail_sales_daily.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/retail_sales_daily.csv"


def load_retail_sales(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Đọc và sắp xếp chuỗi doanh số bán lẻ theo thứ tự thời gian tăng dần."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


# === SNIPPET: lag_rolling_features | Tạo lag, rolling với shift(1) và biến lịch an toàn ===
def build_ts_features(df: pd.DataFrame, include_leaky_roll: bool = False) -> pd.DataFrame:
    """Tạo lag_1..lag_7, rolling mean/std sau shift(1) và đặc trưng lịch không rò rỉ."""
    out = df.copy()
    for lag in (1, 2, 3, 7, 14):
        out[f"lag_{lag}"] = out["sales"].shift(lag)

    # Bắt buộc gọi .shift(1) trước .rolling(...) để chỉ dùng quá khứ [t-7 .. t-1]
    shifted = out["sales"].shift(1)
    out["roll_mean_7"] = shifted.rolling(window=7).mean()
    out["roll_std_7"] = shifted.rolling(window=7).std()
    out["roll_mean_28"] = shifted.rolling(window=28).mean()

    if include_leaky_roll:
        # CỐ Ý SAI để minh họa rò rỉ: rolling(7) trực tiếp bao gồm cả sales[t] mục tiêu!
        out["leaky_roll_mean_7"] = out["sales"].rolling(window=7).mean()

    out["dayofweek"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["month"] = out["date"].dt.month
    return out.dropna().reset_index(drop=True)


# === SNIPPET: leak_demo | Minh họa hậu quả quên shift(1) và dùng KFold ngẫu nhiên ===
def demonstrate_ts_leakage(df_feat: pd.DataFrame) -> dict[str, float]:
    """So sánh trực tiếp RMSE ảo khi quên shift(1) hoặc dùng KFold(shuffle=True)."""
    y = df_feat["sales"].to_numpy()
    clean_cols = ["lag_1", "lag_7", "roll_mean_7", "roll_std_7", "dayofweek", "is_weekend", "promo", "is_holiday", "temperature_c"]
    leaky_cols = ["lag_1", "lag_7", "leaky_roll_mean_7", "roll_std_7", "dayofweek", "is_weekend", "promo", "is_holiday", "temperature_c"]

    tscv = TimeSeriesSplit(n_splits=5)
    kf_rand = KFold(n_splits=5, shuffle=True, random_state=SEED)

    def cv_rmse(X_mat: np.ndarray, splitter) -> float:
        rmses = []
        for tr_idx, va_idx in splitter.split(X_mat):
            pipe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))])
            pipe.fit(X_mat[tr_idx], y[tr_idx])
            pred = pipe.predict(X_mat[va_idx])
            rmses.append(float(root_mean_squared_error(y[va_idx], pred)))
        return float(np.mean(rmses))

    rmse_clean_tscv = cv_rmse(df_feat[clean_cols].to_numpy(), tscv)
    rmse_leaky_roll = cv_rmse(df_feat[leaky_cols].to_numpy(), tscv)
    rmse_leaky_kfold = cv_rmse(df_feat[clean_cols].to_numpy(), kf_rand)

    return {
        "clean_tscv_rmse": round(rmse_clean_tscv, 4),
        "leaky_no_shift_rmse": round(rmse_leaky_roll, 4),
        "leaky_random_kfold_rmse": round(rmse_leaky_kfold, 4),
    }


# === SNIPPET: baselines_and_tscv | Đối chiếu Naive, Seasonal-Naive và Ridge trên TimeSeriesSplit ===
def evaluate_tscv_baselines(df_feat: pd.DataFrame) -> pd.DataFrame:
    """Đánh giá công bằng các mô hình trên cùng 5 fold của TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=5)
    feature_cols = ["lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "roll_mean_7", "roll_std_7", "roll_mean_28", "dayofweek", "is_weekend", "month", "promo", "is_holiday", "temperature_c"]
    X = df_feat[feature_cols].to_numpy()
    y = df_feat["sales"].to_numpy()

    fold_metrics: dict[str, list[tuple[float, float]]] = {
        "Naive (y_{t-1})": [],
        "Seasonal-Naive (y_{t-7})": [],
        "RollingMean-7 (shift(1))": [],
        "Ridge + Lag/Cal/Exog": [],
    }

    for tr_idx, va_idx in tscv.split(X):
        y_va = y[va_idx]
        pred_naive = df_feat["lag_1"].iloc[va_idx].to_numpy()
        pred_snaive = df_feat["lag_7"].iloc[va_idx].to_numpy()
        pred_rm7 = df_feat["roll_mean_7"].iloc[va_idx].to_numpy()

        pipe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))])
        pipe.fit(X[tr_idx], y[tr_idx])
        pred_ridge = pipe.predict(X[va_idx])

        for name, pred in [
            ("Naive (y_{t-1})", pred_naive),
            ("Seasonal-Naive (y_{t-7})", pred_snaive),
            ("RollingMean-7 (shift(1))", pred_rm7),
            ("Ridge + Lag/Cal/Exog", pred_ridge),
        ]:
            fold_metrics[name].append(
                (float(mean_absolute_error(y_va, pred)), float(root_mean_squared_error(y_va, pred)))
            )

    rows = []
    for name, pairs in fold_metrics.items():
        maes = [p[0] for p in pairs]
        rmses = [p[1] for p in pairs]
        rows.append(
            {
                "model": name,
                "cv_mae": round(float(np.mean(maes)), 4),
                "cv_rmse": round(float(np.mean(rmses)), 4),
                "last_fold_rmse": round(float(rmses[-1]), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    raw_df = load_retail_sales()
    print("=== 1. Khám phá nhanh retail_sales_daily.csv ===")
    print(f"Shape gốc: {raw_df.shape} | Thời gian: {raw_df['date'].min().date()} -> {raw_df['date'].max().date()}")
    print(f"Sales mean: {raw_df['sales'].mean():.2f} | std: {raw_df['sales'].std():.2f} | min: {raw_df['sales'].min():.2f} | max: {raw_df['sales'].max():.2f}")

    df_feat = build_ts_features(raw_df, include_leaky_roll=True)
    print(f"Sau dropna do lag_14/rolling_28: {df_feat.shape}")

    print("\n=== 2. Bẫy Leakage: Quên .shift(1) và dùng KFold ngẫu nhiên ===")
    leak_res = demonstrate_ts_leakage(df_feat)
    print(f"Clean TimeSeriesSplit RMSE       = {leak_res['clean_tscv_rmse']}")
    print(f"Quên .shift(1) trên rolling RMSE = {leak_res['leaky_no_shift_rmse']} (rò rỉ sales[t]!)")
    print(f"Dùng KFold(shuffle=True) RMSE    = {leak_res['leaky_random_kfold_rmse']} (nội suy từ tương lai!)")

    print("\n=== 3. So sánh Baselines vs Ridge trên 5-fold TimeSeriesSplit ===")
    cmp_df = evaluate_tscv_baselines(df_feat)
    print(cmp_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(raw_df["date"], raw_df["sales"], linewidth=1.0, label="Doanh số ngày")
    ax.plot(raw_df["date"], raw_df["sales"].shift(1).rolling(28).mean(), linewidth=2.0, label="MA 28 ngày (shift 1)")
    ax.set_title("Doanh số bán lẻ theo ngày (retail_sales_daily.csv)")
    ax.legend()
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
