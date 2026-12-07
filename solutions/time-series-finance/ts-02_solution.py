"""Lời giải bài tập TS-02 (Dạng A, B, D, E): ETS, SARIMAX và khắc phục bẫy ngoại suy LightGBM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_forecast_limitations() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích kiểm định dừng, biến ngoại sinh SARIMAX và giới hạn cây."""
    return {
        "stationarity_test": "adfuller",
        "sarimax_uses_exog": True,
        "tree_extrapolates_linear_trend": False,
        "tree_fix": "Dự báo sai phân delta_y = y_t - y_{t-1} hoặc khử xu hướng tuyến tính trước khi fit cây.",
    }


def evaluate_ets_holdout(df_retail: pd.DataFrame, horizon: int = 60) -> dict[str, float]:
    """Dạng B (Chỉnh sửa code): Huấn luyện Holt-Winters ExponentialSmoothing trên retail_sales_daily."""
    work = df_retail.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    train_s = work["sales"].iloc[:-horizon]
    test_s = work["sales"].iloc[-horizon:]

    ets = ExponentialSmoothing(train_s, trend="add", seasonal="add", seasonal_periods=7).fit()
    pred = ets.forecast(horizon).to_numpy()
    return {
        "ets_mae": round(float(mean_absolute_error(test_s, pred)), 4),
        "ets_rmse": round(float(root_mean_squared_error(test_s, pred)), 4),
    }


def evaluate_sarimax_exog(df_retail: pd.DataFrame, horizon: int = 60) -> dict[str, float]:
    """Dạng D (Áp dụng): Khớp SARIMAX(0,1,1)(0,1,1,7) kèm biến ngoại sinh và đánh giá holdout."""
    work = df_retail.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    exog_cols = ["promo", "is_holiday", "temperature_c"]
    tr = work.iloc[:-horizon]
    te = work.iloc[-horizon:]

    sar = SARIMAX(
        tr["sales"],
        exog=tr[exog_cols],
        order=(0, 1, 1),
        seasonal_order=(0, 1, 1, 7),
    ).fit(disp=False, maxiter=300)
    pred = sar.forecast(horizon, exog=te[exog_cols]).to_numpy()
    return {
        "sarimax_mae": round(float(mean_absolute_error(te["sales"], pred)), 4),
        "sarimax_rmse": round(float(root_mean_squared_error(te["sales"], pred)), 4),
    }


def fix_lgbm_trend_extrapolation(seed: int = SEED) -> dict[str, float]:
    """Dạng E (Cải thiện): Khắc phục bẫy kẹt trần xu hướng của LightGBM bằng sai phân bậc 1."""
    rng = np.random.default_rng(seed)
    n = 220
    t = np.arange(n, dtype=float)
    y = 100.0 + 0.55 * t + 5.0 * np.sin(2.0 * np.pi * t / 7.0) + rng.normal(0.0, 2.0, size=n)

    df_s = pd.DataFrame({"t": t, "dow": (t % 7).astype(int), "y": y})
    df_s["lag_1"] = df_s["y"].shift(1)
    df_s["lag_7"] = df_s["y"].shift(7)
    df_s = df_s.dropna().reset_index(drop=True)

    tr, te = df_s.iloc[:-40].copy(), df_s.iloc[-40:].copy()
    feats = ["t", "dow", "lag_1", "lag_7"]

    lgb_raw = LGBMRegressor(n_estimators=120, num_leaves=15, random_state=seed, verbosity=-1).fit(tr[feats], tr["y"])
    pred_raw = lgb_raw.predict(te[feats])

    tr["delta_y"] = tr["y"] - tr["lag_1"]
    lgb_diff = LGBMRegressor(n_estimators=120, num_leaves=15, random_state=seed, verbosity=-1).fit(
        tr[["dow", "lag_1", "lag_7"]], tr["delta_y"]
    )
    pred_diff = te["lag_1"].to_numpy() + lgb_diff.predict(te[["dow", "lag_1", "lag_7"]])

    return {
        "raw_lgbm_rmse": round(float(root_mean_squared_error(te["y"], pred_raw)), 4),
        "diff_lgbm_rmse": round(float(root_mean_squared_error(te["y"], pred_diff)), 4),
    }


if __name__ == "__main__":
    df_r = pd.read_csv(ROOT / "datasets" / "retail_sales_daily.csv")
    print("EX1:", analyze_forecast_limitations())
    print("EX2:", evaluate_ets_holdout(df_r, horizon=60))
    print("EX3:", evaluate_sarimax_exog(df_r, horizon=60))
    print("EX4:", fix_lgbm_trend_extrapolation(seed=SEED))
