"""Lời giải bài tập TS-04 (Dạng A, B, C, F): Walk-Forward, Backtest có phí và Look-Ahead Bias."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def detect_backtest_lookahead() -> dict[str, bool]:
    """Dạng A (Đọc code): Nhận diện bẫy Look-Ahead Bias và thiếu chi phí giao dịch."""
    return {
        "has_same_bar_leak": True,
        "has_scaler_leak": True,
        "has_transaction_cost": False,
        "guarantees_live_profit": False,
    }


def compute_net_risk_metrics(
    simple_ret: np.ndarray, position: np.ndarray, cost_bps: float = 10.0
) -> dict[str, float]:
    """Dạng B (Chỉnh sửa code): Tính lợi suất ròng sau chi phí bps, Sharpe, Sortino và Max Drawdown."""
    ret = np.asarray(simple_ret, dtype=np.float64)
    pos = np.asarray(position, dtype=np.float64)
    turnover = np.abs(np.diff(np.concatenate(([0.0], pos))))
    net_ret = pos * ret - turnover * (cost_bps / 10000.0)

    equity = np.cumprod(1.0 + net_ret)
    peak = np.maximum.accumulate(equity)
    max_dd = float(np.min((equity - peak) / peak))

    ann_ret = float(np.mean(net_ret) * 252.0)
    ann_vol = float(np.std(net_ret, ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0

    downside = np.minimum(net_ret, 0.0)
    down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = ann_ret / down_dev if down_dev > 1e-12 else 0.0

    return {
        "final_equity": round(float(equity[-1]), 4),
        "sharpe": round(float(sharpe), 3),
        "sortino": round(float(sortino), 3),
        "max_dd_pct": round(float(max_dd * 100.0), 2),
    }


def fixed_zscore_backtest(df_stock: pd.DataFrame, cost_bps: float = 10.0) -> dict[str, float]:
    """Dạng C (Debug): Sửa bẫy StandardScaler toàn mẫu thành expanding() và thêm .shift(1) cho pos."""
    work = df_stock.sort_values("date").reset_index(drop=True).copy()
    work["simple_ret"] = np.exp(work["return_pct"] / 100.0) - 1.0

    exp_mean = work["close"].expanding(min_periods=60).mean()
    exp_std = work["close"].expanding(min_periods=60).std().replace(0.0, 1.0)
    z_causal = (work["close"] - exp_mean) / exp_std

    pos_clean = (z_causal < 0.0).astype(float).shift(1).fillna(0.0)
    res = compute_net_risk_metrics(
        work["simple_ret"].iloc[60:].to_numpy(),
        pos_clean.iloc[60:].to_numpy(),
        cost_bps=cost_bps,
    )
    return {
        "final_equity": res["final_equity"],
        "sharpe": res["sharpe"],
        "max_dd_pct": res["max_dd_pct"],
    }


def compare_expanding_vs_sliding_wf(
    df_stock: pd.DataFrame, initial_train: int = 300, step: int = 50, window: int = 250
) -> dict[str, float]:
    """Dạng F (So sánh): Đối chiếu Walk-Forward Expanding vs Sliding trong dự báo |return_pct|."""
    work = df_stock.sort_values("date").reset_index(drop=True).copy()
    work["abs_ret"] = work["return_pct"].abs()
    work["abs_lag1"] = work["abs_ret"].shift(1)
    work["abs_roll5"] = work["abs_ret"].shift(1).rolling(5).mean()
    work["abs_roll20"] = work["abs_ret"].shift(1).rolling(20).mean()
    work["vol_ratio"] = (work["volume"] / work["volume"].shift(1).rolling(20).mean()).shift(1)
    work = work.dropna().reset_index(drop=True)

    X = work[["abs_lag1", "abs_roll5", "abs_roll20", "vol_ratio"]].to_numpy()
    y = work["abs_ret"].to_numpy()

    exp_p, sld_p, y_all = [], [], []
    for start in range(initial_train, len(work), step):
        end = min(start + step, len(work))
        p_e = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]).fit(X[:start], y[:start]).predict(X[start:end])
        w0 = max(0, start - window)
        p_s = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]).fit(X[w0:start], y[w0:start]).predict(X[start:end])
        exp_p.append(p_e)
        sld_p.append(p_s)
        y_all.append(y[start:end])

    yt = np.concatenate(y_all)
    pe = np.concatenate(exp_p)
    ps = np.concatenate(sld_p)
    return {
        "expanding_rmse": round(float(root_mean_squared_error(yt, pe)), 4),
        "sliding_rmse": round(float(root_mean_squared_error(yt, ps)), 4),
        "expanding_corr": round(float(np.corrcoef(yt, pe)[0, 1]), 4),
        "sliding_corr": round(float(np.corrcoef(yt, ps)[0, 1]), 4),
    }


if __name__ == "__main__":
    df_s = pd.read_csv(ROOT / "datasets" / "stock_returns_daily.csv")
    print("EX1:", detect_backtest_lookahead())
    print("EX2:", fixed_zscore_backtest(df_s, cost_bps=10.0))
    ret_sample = np.array([0.01, -0.02, 0.015, 0.005, -0.01])
    pos_sample = np.array([0.0, 1.0, 1.0, 1.0, 0.0])
    print("EX3:", compute_net_risk_metrics(ret_sample, pos_sample, cost_bps=10.0))
    print("EX4:", compare_expanding_vs_sliding_wf(df_s, initial_train=300, step=50, window=250))
