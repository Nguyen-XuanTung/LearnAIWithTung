"""TS-02: So sánh ETS, SARIMAX và LightGBM trên chuỗi thời gian & bẫy ngoại suy xu hướng."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "retail_sales_daily.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/retail_sales_daily.csv"


def load_and_prepare_retail(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Đọc retail_sales_daily.csv, tạo lag/rolling/calendar an toàn và giữ thứ tự thời gian."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["lag_1"] = df["sales"].shift(1)
    df["lag_7"] = df["sales"].shift(7)
    df["lag_14"] = df["sales"].shift(14)
    df["roll_mean_7"] = df["sales"].shift(1).rolling(7).mean()
    df["roll_std_7"] = df["sales"].shift(1).rolling(7).std()
    df["dayofweek"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["month"] = df["date"].dt.month
    return df.dropna().reset_index(drop=True)


# === SNIPPET: stationarity_split | Kiểm định tính dừng ADF và chia Train/Test theo thời gian ===
def check_stationarity_and_split(df: pd.DataFrame, horizon: int = 60):
    """Kiểm tra ADF trên chuỗi gốc vs sai phân bậc 1, sau đó tách horizon ngày cuối làm Test."""
    adf_raw = adfuller(df["sales"])
    adf_diff = adfuller(df["sales"].diff().dropna())
    train_df = df.iloc[:-horizon].copy().reset_index(drop=True)
    test_df = df.iloc[-horizon:].copy().reset_index(drop=True)
    return {
        "adf_raw_stat": round(float(adf_raw[0]), 4),
        "adf_raw_pval": round(float(adf_raw[1]), 4),
        "adf_diff1_stat": round(float(adf_diff[0]), 4),
        "adf_diff1_pval": round(float(adf_diff[1]), 6),
        "train_df": train_df,
        "test_df": test_df,
    }


# === SNIPPET: model_comparison | So sánh ExponentialSmoothing, SARIMAX và LightGBM ===
def compare_forecasting_models(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Huấn luyện và đánh giá 4 phương pháp trên cùng 60 ngày cuối của retail_sales_daily.csv."""
    h = len(test_df)
    y_te = test_df["sales"].to_numpy()
    exog_cols = ["promo", "is_holiday", "temperature_c"]

    # 1. Seasonal-Naive (lặp lại giá trị đúng 7 ngày trước)
    pred_snaive = test_df["lag_7"].to_numpy()

    # 2. Holt-Winters Exponential Smoothing (xu hướng cộng + mùa vụ tuần 7 ngày)
    ets_fit = ExponentialSmoothing(
        train_df["sales"],
        trend="add",
        seasonal="add",
        seasonal_periods=7,
    ).fit()
    pred_ets = ets_fit.forecast(h).to_numpy()

    # 3. SARIMAX(0,1,1)(0,1,1,7) kết hợp biến ngoại sinh (promo, is_holiday, temperature_c)
    sar_fit = SARIMAX(
        train_df["sales"],
        exog=train_df[exog_cols],
        order=(0, 1, 1),
        seasonal_order=(0, 1, 1, 7),
    ).fit(disp=False, maxiter=300)
    pred_sarimax = sar_fit.forecast(h, exog=test_df[exog_cols]).to_numpy()

    # 4. LightGBM 1-step-ahead dùng lag, rolling, lịch và ngoại sinh
    lgb_cols = [
        "lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7",
        "dayofweek", "is_weekend", "month", "promo", "is_holiday", "temperature_c",
    ]
    lgb_model = LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        random_state=SEED,
        verbosity=-1,
    )
    lgb_model.fit(train_df[lgb_cols], train_df["sales"])
    pred_lgb = lgb_model.predict(test_df[lgb_cols])

    preds = {
        "Seasonal-Naive": pred_snaive,
        "ExponentialSmoothing": pred_ets,
        "SARIMAX + exog": pred_sarimax,
        "LightGBM (1-step)": pred_lgb,
    }
    rows = []
    for name, p in preds.items():
        rows.append(
            {
                "model": name,
                "test_mae": round(float(mean_absolute_error(y_te, p)), 4),
                "test_rmse": round(float(root_mean_squared_error(y_te, p)), 4),
                "pred_max": round(float(np.max(p)), 2),
            }
        )
    return pd.DataFrame(rows), preds


# === SNIPPET: tree_extrapolation_trap | Minh họa hạn chế ngoại suy xu hướng tuyến tính của Tree ===
def demonstrate_tree_trend_trap(seed: int = SEED) -> dict[str, float]:
    """Chứng minh Tree không thể dự đoán vượt max(y_train) khi có xu hướng tăng tuyến tính, và cách sửa."""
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

    # Cách 1 (Kém): LightGBM dự đoán trực tiếp y -> bị kẹt trần tại vùng giá trị Train
    lgb_raw = LGBMRegressor(n_estimators=120, num_leaves=15, random_state=seed, verbosity=-1).fit(tr[feats], tr["y"])
    pred_lgb_raw = lgb_raw.predict(te[feats])

    # Cách 2: Ridge tuyến tính trên t + lag -> ngoại suy được xu hướng tăng
    ridge = Ridge(alpha=1.0).fit(tr[feats], tr["y"])
    pred_ridge = ridge.predict(te[feats])

    # Cách 3 (Sửa cho Tree): dự đoán sai phân delta_y = y_t - y_{t-1} hoặc khử xu hướng tuyến tính
    tr["delta_y"] = tr["y"] - tr["lag_1"]
    lgb_diff = LGBMRegressor(n_estimators=120, num_leaves=15, random_state=seed, verbosity=-1).fit(
        tr[["dow", "lag_1", "lag_7"]], tr["delta_y"]
    )
    pred_lgb_diff = te["lag_1"].to_numpy() + lgb_diff.predict(te[["dow", "lag_1", "lag_7"]])

    return {
        "train_y_max": round(float(tr["y"].max()), 2),
        "test_y_max": round(float(te["y"].max()), 2),
        "lgb_raw_max": round(float(pred_lgb_raw.max()), 2),
        "lgb_raw_rmse": round(float(root_mean_squared_error(te["y"], pred_lgb_raw)), 4),
        "ridge_rmse": round(float(root_mean_squared_error(te["y"], pred_ridge)), 4),
        "lgb_diff_rmse": round(float(root_mean_squared_error(te["y"], pred_lgb_diff)), 4),
    }


def main() -> None:
    df = load_and_prepare_retail()
    stat_res = check_stationarity_and_split(df, horizon=60)
    print("=== 1. Kiểm định tính dừng ADF trên retail_sales_daily.csv ===")
    print(f"Chuỗi gốc sales   -> ADF stat={stat_res['adf_raw_stat']}, p-value={stat_res['adf_raw_pval']} (không dừng do có trend)")
    print(f"Sai phân bậc 1    -> ADF stat={stat_res['adf_diff1_stat']}, p-value={stat_res['adf_diff1_pval']} (dừng rõ rệt)")

    train_df, test_df = stat_res["train_df"], stat_res["test_df"]
    print(f"Train: {train_df.shape} ({train_df['date'].min().date()} -> {train_df['date'].max().date()})")
    print(f"Test : {test_df.shape} ({test_df['date'].min().date()} -> {test_df['date'].max().date()})")

    print("\n=== 2. So sánh ETS vs SARIMAX vs LightGBM trên 60 ngày Test ===")
    cmp_df, preds = compare_forecasting_models(train_df, test_df)
    print(cmp_df.to_string(index=False))

    print("\n=== 3. Bẫy không thể ngoại suy xu hướng của Tree (và cách khắc phục) ===")
    trap_res = demonstrate_tree_trend_trap()
    print(f"Train max = {trap_res['train_y_max']} | Test max = {trap_res['test_y_max']}")
    print(f"LGBM dự đoán trực tiếp y  -> pred_max = {trap_res['lgb_raw_max']} (kẹt trần!), RMSE = {trap_res['lgb_raw_rmse']}")
    print(f"Ridge ngoại suy xu hướng  -> RMSE = {trap_res['ridge_rmse']}")
    print(f"LGBM dự đoán sai phân dy  -> RMSE = {trap_res['lgb_diff_rmse']}")

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.plot(test_df["date"], test_df["sales"], label="Thực tế", color="#0f172a", linewidth=1.8)
    ax.plot(test_df["date"], preds["ExponentialSmoothing"], label="ETS", linestyle="--")
    ax.plot(test_df["date"], preds["SARIMAX + exog"], label="SARIMAX + exog", linewidth=1.6)
    ax.plot(test_df["date"], preds["LightGBM (1-step)"], label="LightGBM (1-step)", alpha=0.85)
    ax.set_title("Dự báo 60 ngày cuối trên retail_sales_daily.csv")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
