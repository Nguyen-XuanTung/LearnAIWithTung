"""Lời giải bài tập TS-01 (Dạng A, B, C, F): Lag, Rolling với shift(1) và TimeSeriesSplit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def inspect_ts_feature_block() -> dict[str, object]:
    """Dạng A (Đọc code): Kiểm tra lỗi quên shift(1) và chọn splitter đúng cho chuỗi thời gian."""
    return {
        "sorted_by_date": True,
        "rolling_has_leakage": True,
        "leakage_cause": "Quên .shift(1) trước .rolling(7) khiến giá trị mục tiêu sales[t] lọt vào đặc trưng.",
        "valid_splitter": "TimeSeriesSplit",
    }


def fixed_retail_tscv(df_retail: pd.DataFrame) -> float:
    """Dạng C (Debug): Sửa lỗi quên .shift(1) trên rolling mean và dùng TimeSeriesSplit thay cho KFold."""
    work = df_retail.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    work["lag_1"] = work["sales"].shift(1)
    work["lag_7"] = work["sales"].shift(7)
    work["roll_mean_7"] = work["sales"].shift(1).rolling(7).mean()
    work["dayofweek"] = work["date"].dt.dayofweek
    work = work.dropna().reset_index(drop=True)

    feats = ["lag_1", "lag_7", "roll_mean_7", "dayofweek", "promo", "is_holiday", "temperature_c"]
    X = work[feats].to_numpy()
    y = work["sales"].to_numpy()

    tscv = TimeSeriesSplit(n_splits=5)
    rmses = []
    for tr_idx, va_idx in tscv.split(X):
        pipe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))]).fit(X[tr_idx], y[tr_idx])
        pred = pipe.predict(X[va_idx])
        rmses.append(float(root_mean_squared_error(y[va_idx], pred)))
    return round(float(np.mean(rmses)), 4)


def build_lag_and_baselines(df_retail: pd.DataFrame) -> dict[str, object]:
    """Dạng B (Chỉnh sửa code): Tạo lag, rolling, biến lịch an toàn và tính Naive vs Seasonal-Naive."""
    work = df_retail.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    work["lag_1"] = work["sales"].shift(1)
    work["lag_7"] = work["sales"].shift(7)
    work["roll_mean_7"] = work["sales"].shift(1).rolling(7).mean()
    work["dayofweek"] = work["date"].dt.dayofweek
    work["is_weekend"] = (work["dayofweek"] >= 5).astype(int)
    work = work.dropna().reset_index(drop=True)

    naive_rmse = float(root_mean_squared_error(work["sales"], work["lag_1"]))
    snaive_rmse = float(root_mean_squared_error(work["sales"], work["lag_7"]))
    return {
        "rows_after_dropna": int(len(work)),
        "naive_rmse": round(naive_rmse, 4),
        "seasonal_naive_rmse": round(snaive_rmse, 4),
    }


def compare_tscv_models(df_retail: pd.DataFrame) -> dict[str, float]:
    """Dạng F (So sánh): So sánh Naive, Seasonal-Naive và Ridge qua 5-fold TimeSeriesSplit."""
    work = df_retail.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    work["lag_1"] = work["sales"].shift(1)
    work["lag_7"] = work["sales"].shift(7)
    work["roll_mean_7"] = work["sales"].shift(1).rolling(7).mean()
    work["dayofweek"] = work["date"].dt.dayofweek
    work["is_weekend"] = (work["dayofweek"] >= 5).astype(int)
    work = work.dropna().reset_index(drop=True)

    feats = ["lag_1", "lag_7", "roll_mean_7", "dayofweek", "is_weekend", "promo", "is_holiday", "temperature_c"]
    X = work[feats].to_numpy()
    y = work["sales"].to_numpy()
    tscv = TimeSeriesSplit(n_splits=5)

    naive_scores, snaive_scores, ridge_scores = [], [], []
    for tr_idx, va_idx in tscv.split(X):
        y_va = y[va_idx]
        naive_scores.append(float(root_mean_squared_error(y_va, work["lag_1"].iloc[va_idx])))
        snaive_scores.append(float(root_mean_squared_error(y_va, work["lag_7"].iloc[va_idx])))
        pipe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]).fit(X[tr_idx], y[tr_idx])
        ridge_scores.append(float(root_mean_squared_error(y_va, pipe.predict(X[va_idx]))))

    return {
        "Naive": round(float(np.mean(naive_scores)), 4),
        "SeasonalNaive": round(float(np.mean(snaive_scores)), 4),
        "Ridge": round(float(np.mean(ridge_scores)), 4),
    }


if __name__ == "__main__":
    df_r = pd.read_csv(ROOT / "datasets" / "retail_sales_daily.csv")
    print("EX1:", inspect_ts_feature_block())
    print("EX2:", fixed_retail_tscv(df_r))
    print("EX3:", build_lag_and_baselines(df_r))
    print("EX4:", compare_tscv_models(df_r))
