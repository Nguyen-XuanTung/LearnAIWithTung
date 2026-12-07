"""TS-04: Walk-Forward Evaluation, Backtesting có chi phí giao dịch và chống Look-Ahead Bias."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "stock_returns_daily.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/stock_returns_daily.csv"


def load_stock_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Đọc stock_returns_daily.csv (dữ liệu tổng hợp giáo dục) và chuẩn bị lợi suất đơn giản."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    # return_pct trong bộ dữ liệu là log-return theo phần trăm -> đổi sang simple return từng ngày
    df["simple_ret"] = np.exp(df["return_pct"] / 100.0) - 1.0
    return df


# === SNIPPET: walk_forward_eval | Walk-Forward Expanding vs Sliding Window dự báo biến động ===
def run_walk_forward_volatility(df: pd.DataFrame, initial_train: int = 300, step: int = 50, window: int = 250) -> pd.DataFrame:
    """So sánh Expanding Window vs Sliding Window trong dự báo độ lớn biến động ngày kế tiếp |r_t|."""
    work = df.copy()
    work["abs_ret"] = work["return_pct"].abs()
    work["abs_lag1"] = work["abs_ret"].shift(1)
    work["abs_roll5"] = work["abs_ret"].shift(1).rolling(5).mean()
    work["abs_roll20"] = work["abs_ret"].shift(1).rolling(20).mean()
    work["vol_ratio"] = (work["volume"] / work["volume"].shift(1).rolling(20).mean()).shift(1)
    work = work.dropna().reset_index(drop=True)

    feats = ["abs_lag1", "abs_roll5", "abs_roll20", "vol_ratio"]
    X = work[feats].to_numpy()
    y = work["abs_ret"].to_numpy()
    n = len(work)

    exp_preds, sld_preds, y_true_all, base_preds = [], [], [], []
    for start in range(initial_train, n, step):
        end = min(start + step, n)
        # 1. Expanding window: dùng toàn bộ lịch sử [0 .. start)
        p_exp = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]).fit(X[:start], y[:start]).predict(X[start:end])
        # 2. Sliding window: chỉ dùng đúng `window` ngày gần nhất [start - window .. start)
        w_start = max(0, start - window)
        p_sld = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]).fit(X[w_start:start], y[w_start:start]).predict(X[start:end])

        exp_preds.append(p_exp)
        sld_preds.append(p_sld)
        y_true_all.append(y[start:end])
        base_preds.append(work["abs_roll20"].iloc[start:end].to_numpy())

    yt = np.concatenate(y_true_all)
    rows = []
    for name, yp in [
        ("Baseline (abs_roll20)", np.concatenate(base_preds)),
        ("Walk-Forward Expanding", np.concatenate(exp_preds)),
        ("Walk-Forward Sliding", np.concatenate(sld_preds)),
    ]:
        rows.append(
            {
                "method": name,
                "oos_mae": round(float(mean_absolute_error(yt, yp)), 4),
                "oos_rmse": round(float(root_mean_squared_error(yt, yp)), 4),
                "oos_corr": round(float(np.corrcoef(yt, yp)[0, 1]), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: backtest_costs_risk | Backtest có chi phí giao dịch (bps), Max Drawdown, Sharpe và Sortino ===
def compute_backtest_metrics(simple_ret: np.ndarray, position: np.ndarray, cost_bps: float = 10.0) -> dict[str, float]:
    """Tính lợi suất ròng sau chi phí bps, Sharpe, Sortino và Max Drawdown."""
    pos = np.asarray(position, dtype=np.float64)
    ret = np.asarray(simple_ret, dtype=np.float64)
    turnover = np.abs(np.diff(np.concatenate(([0.0], pos))))
    net_ret = pos * ret - turnover * (cost_bps / 10000.0)

    equity = np.cumprod(1.0 + net_ret)
    running_peak = np.maximum.accumulate(equity)
    drawdown = (equity - running_peak) / running_peak
    max_dd = float(np.min(drawdown))

    ann_ret = float(np.mean(net_ret) * 252.0)
    ann_vol = float(np.std(net_ret, ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0

    downside = np.minimum(net_ret, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = ann_ret / downside_dev if downside_dev > 1e-12 else 0.0

    return {
        "final_equity": round(float(equity[-1]), 4),
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "turnover_sum": round(float(np.sum(turnover)), 1),
    }


# === SNIPPET: lookahead_traps | Minh họa 3 bẫy Look-Ahead Bias phổ biến trong tài chính ===
def demonstrate_lookahead_bias(df: pd.DataFrame) -> pd.DataFrame:
    """So sánh kết quả backtest sạch (causal + chi phí bps) với các bẫy Look-Ahead Bias."""
    work = df.copy()
    work["sma5"] = work["close"].rolling(5).mean()
    work["sma20"] = work["close"].rolling(20).mean()
    work["vol20"] = work["simple_ret"].rolling(20).std()

    # Tín hiệu sạch: chỉ dùng ngưỡng biến động expanding tính tới ngày t-1 rồi .shift(1)
    causal_vol_cap = work["vol20"].expanding(min_periods=60).quantile(0.75)
    sig_causal = ((work["sma5"] > work["sma20"]) & (work["vol20"] < causal_vol_cap)).astype(float)
    pos_clean = sig_causal.shift(1).fillna(0.0)

    # Bẫy 1: Same-bar alignment leak (quên .shift(1), dùng giá đóng cửa ngày t để giao dịch chính ngày t!)
    pos_same_bar_leak = sig_causal.fillna(0.0)

    # Bẫy 2: Full-sample StandardScaler leak (chuẩn hóa z-score bằng mean/std của toàn bộ 800 ngày tương lai)
    exp_mean = work["close"].expanding(min_periods=60).mean()
    exp_std = work["close"].expanding(min_periods=60).std().replace(0.0, 1.0)
    z_causal = (work["close"] - exp_mean) / exp_std
    pos_causal_z = (z_causal < 0.0).astype(float).shift(1).fillna(0.0)

    z_full_sample = StandardScaler().fit_transform(work[["close"]]).ravel()
    pos_full_scaler_leak = (pd.Series(z_full_sample) < 0.0).astype(float).shift(1).fillna(0.0)

    # Bẫy 3: Chọn ngưỡng SMA trên toàn tập tương lai thay vì cố định / chọn trước (minh họa overfitting tham số tương lai)
    best_future_sharpe = -99.0
    best_future_pos = pos_clean
    for fast in (3, 5, 8, 12):
        for slow in (15, 20, 30, 50):
            if fast >= slow:
                continue
            s_f = work["close"].rolling(fast).mean()
            s_s = work["close"].rolling(slow).mean()
            p_cand = (s_f > s_s).astype(float).shift(1).fillna(0.0)
            m_cand = compute_backtest_metrics(work["simple_ret"].iloc[60:].to_numpy(), p_cand.iloc[60:].to_numpy(), cost_bps=10.0)
            if m_cand["sharpe"] > best_future_sharpe:
                best_future_sharpe = m_cand["sharpe"]
                best_future_pos = p_cand

    ret_eval = work["simple_ret"].iloc[60:].to_numpy()
    rows = []
    configs = [
        ("Buy & Hold (0 bps)", np.ones(len(ret_eval)), 0.0),
        ("Clean Signal (0 bps)", pos_clean.iloc[60:].to_numpy(), 0.0),
        ("Clean Signal (10 bps)", pos_clean.iloc[60:].to_numpy(), 10.0),
        ("Clean Signal (25 bps)", pos_clean.iloc[60:].to_numpy(), 25.0),
        ("Clean Expanding Z-score (10 bps)", pos_causal_z.iloc[60:].to_numpy(), 10.0),
        ("TRAP 1: Same-bar no shift (10 bps)", pos_same_bar_leak.iloc[60:].to_numpy(), 10.0),
        ("TRAP 2: Full-sample Scaler (10 bps)", pos_full_scaler_leak.iloc[60:].to_numpy(), 10.0),
        ("TRAP 3: In-sample future grid (10 bps)", best_future_pos.iloc[60:].to_numpy(), 10.0),
    ]
    for label, pos_arr, bps in configs:
        m = compute_backtest_metrics(ret_eval, pos_arr, cost_bps=bps)
        rows.append({"scenario": label, **m})
    return pd.DataFrame(rows)


def main() -> None:
    df = load_stock_data()
    print("=== 1. Walk-Forward Evaluation (stock_returns_daily.csv - dữ liệu giáo dục tổng hợp) ===")
    print("Cảnh báo: Backtesting chỉ kiểm tra độ vững của phương pháp, KHÔNG bao giờ bảo đảm lợi nhuận tương lai.")
    wf_df = run_walk_forward_volatility(df, initial_train=300, step=50, window=250)
    print(wf_df.to_string(index=False))

    print("\n=== 2. Backtesting với chi phí giao dịch (bps) và 3 bẫy Look-Ahead Bias ===")
    bt_df = demonstrate_lookahead_bias(df)
    print(bt_df.to_string(index=False))

    # Vẽ equity curve so sánh Clean vs Same-bar leak (không gọi plt.show())
    work = df.copy()
    work["sma5"] = work["close"].rolling(5).mean()
    work["sma20"] = work["close"].rolling(20).mean()
    work["vol20"] = work["simple_ret"].rolling(20).std()
    sig = ((work["sma5"] > work["sma20"]) & (work["vol20"] < work["vol20"].expanding(60).quantile(0.75))).astype(float)
    r_eval = work["simple_ret"].iloc[60:].to_numpy()
    pos_c = sig.shift(1).fillna(0.0).iloc[60:].to_numpy()
    pos_l = sig.fillna(0.0).iloc[60:].to_numpy()

    eq_clean = np.cumprod(1.0 + pos_c * r_eval - np.abs(np.diff(np.concatenate(([0.0], pos_c)))) * 0.001)
    eq_leak = np.cumprod(1.0 + pos_l * r_eval - np.abs(np.diff(np.concatenate(([0.0], pos_l)))) * 0.001)

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.plot(work["date"].iloc[60:], eq_clean, label="Clean Causal (10 bps)")
    ax.plot(work["date"].iloc[60:], eq_leak, label="Look-Ahead Trap: Same-bar (10 bps)", color="#dc2626", linestyle="--")
    ax.set_title("Đường vốn tích lũy giả lập: Quy trình sạch vs Bẫy Look-Ahead")
    ax.legend()
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
