"""Lời giải bài tập TS-03 (Dạng A, B, D, F): EWMA, GARCH(1,1) và Regime Markov HMM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]


def analyze_garch_hmm_rules() -> dict[str, object]:
    """Dạng A (Đọc code): Kiểm tra ràng buộc GARCH(1,1), kỷ luật nhân quả và quản trị rủi ro."""
    return {
        "stationarity_constraint": "alpha + beta < 1",
        "scaler_fit_scope": "train_only",
        "causal_filter_avoids_future": True,
        "guarantees_profit": False,
    }


def compute_ewma_volatility_test(
    df_stock: pd.DataFrame, train_size: int = 560, lam: float = 0.94
) -> dict[str, float]:
    """Dạng B (Chỉnh sửa code): Tính đệ quy phương sai EWMA ngoài mẫu và đo QLIKE cùng tương quan."""
    r = df_stock["return_pct"].to_numpy(dtype=np.float64)
    mu_tr = float(np.mean(r[:train_size]))
    eps = r - mu_tr
    var0 = float(np.var(eps[:train_size]))

    s2 = np.empty(len(r), dtype=np.float64)
    s2[0] = var0
    for t in range(1, len(r)):
        s2[t] = lam * s2[t - 1] + (1.0 - lam) * (eps[t - 1] ** 2)

    s2_te = s2[train_size:]
    eps_te = eps[train_size:]
    qlike = float(np.mean(np.log(s2_te) + (eps_te ** 2) / s2_te))
    corr = float(np.corrcoef(np.sqrt(s2_te), np.abs(eps_te))[0, 1])
    return {
        "test_qlike": round(qlike, 4),
        "corr_sigma_abs_eps": round(corr, 4),
    }


def estimate_markov_transitions(states: np.ndarray) -> dict[str, float]:
    """Dạng D (Áp dụng): Ước lượng ma trận chuyển 2 trạng thái (làm mượt Laplace +1) và thời lượng."""
    st = np.asarray(states, dtype=int)
    counts = np.zeros((2, 2), dtype=np.float64)
    for s_prev, s_next in zip(st[:-1], st[1:]):
        counts[s_prev, s_next] += 1.0
    t_mat = (counts + 1.0) / (counts.sum(axis=1, keepdims=True) + 2.0)
    return {
        "p00": round(float(t_mat[0, 0]), 4),
        "p01": round(float(t_mat[0, 1]), 4),
        "p10": round(float(t_mat[1, 0]), 4),
        "p11": round(float(t_mat[1, 1]), 4),
        "dur0": round(float(1.0 / (1.0 - t_mat[0, 0])), 2),
        "dur1": round(float(1.0 / (1.0 - t_mat[1, 1])), 2),
    }


def compare_volatility_test_qlike(df_stock: pd.DataFrame, train_size: int = 560) -> dict[str, float]:
    """Dạng F (So sánh): Đối chiếu ConstantVariance, EWMA(0.94) và GARCH(1,1) trên Test QLIKE."""
    r = df_stock["return_pct"].to_numpy(dtype=np.float64)
    mu_tr = float(np.mean(r[:train_size]))
    eps = r - mu_tr
    eps_tr = eps[:train_size]
    var0 = float(np.var(eps_tr))

    def neg_ll(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-6 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.999:
            return 1e12
        s2 = np.empty(len(eps_tr), dtype=np.float64)
        s2[0] = var0
        for t in range(1, len(eps_tr)):
            s2[t] = omega + alpha * (eps_tr[t - 1] ** 2) + beta * s2[t - 1]
        return float(0.5 * np.sum(np.log(s2) + (eps_tr ** 2) / s2))

    opt = minimize(neg_ll, x0=np.array([0.15, 0.10, 0.80]), method="Nelder-Mead", options={"maxiter": 2500})
    omega, alpha, beta = [float(v) for v in opt.x]

    n = len(r)
    s2_garch = np.empty(n, dtype=np.float64)
    s2_ewma = np.empty(n, dtype=np.float64)
    s2_garch[0] = var0
    s2_ewma[0] = var0
    for t in range(1, n):
        s2_garch[t] = omega + alpha * (eps[t - 1] ** 2) + beta * s2_garch[t - 1]
        s2_ewma[t] = 0.94 * s2_ewma[t - 1] + 0.06 * (eps[t - 1] ** 2)

    e2_te = eps[train_size:] ** 2
    s2_const_te = np.full(len(e2_te), var0)
    return {
        "ConstVar": round(float(np.mean(np.log(s2_const_te) + e2_te / s2_const_te)), 4),
        "EWMA": round(float(np.mean(np.log(s2_ewma[train_size:]) + e2_te / s2_ewma[train_size:])), 4),
        "GARCH11": round(float(np.mean(np.log(s2_garch[train_size:]) + e2_te / s2_garch[train_size:])), 4),
    }


if __name__ == "__main__":
    df_s = pd.read_csv(ROOT / "datasets" / "stock_returns_daily.csv")
    print("EX1:", analyze_garch_hmm_rules())
    print("EX2:", compute_ewma_volatility_test(df_s, train_size=560, lam=0.94))
    sample_states = np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0])
    print("EX3:", estimate_markov_transitions(sample_states))
    print("EX4:", compare_volatility_test_qlike(df_s, train_size=560))
