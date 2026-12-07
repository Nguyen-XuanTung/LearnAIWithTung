"""TS-03: Mô hình hóa biến động tài chính (EWMA, GARCH(1,1)) và Regime Detection (GMM-HMM)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import multivariate_normal
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "stock_returns_daily.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/stock_returns_daily.csv"


def load_stock_returns(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Đọc dữ liệu giáo dục tổng hợp stock_returns_daily.csv theo thứ tự thời gian."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


# === SNIPPET: vol_clustering | Chẩn đoán cụm biến động (Volatility Clustering) ===
def diagnose_volatility_clustering(returns: pd.Series) -> dict[str, float]:
    """Đo tự tương quan của lợi suất có dấu r_t so với r_t^2 và |r_t| kèm kiểm định Ljung-Box."""
    acf1_r = float(returns.autocorr(lag=1))
    acf1_r2 = float((returns ** 2).autocorr(lag=1))
    acf5_r2 = float((returns ** 2).autocorr(lag=5))
    acf1_abs = float(returns.abs().autocorr(lag=1))
    lb_r = float(acorr_ljungbox(returns, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
    lb_r2 = float(acorr_ljungbox(returns ** 2, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
    return {
        "acf1_signed_ret": round(acf1_r, 4),
        "acf1_sq_ret": round(acf1_r2, 4),
        "acf5_sq_ret": round(acf5_r2, 4),
        "acf1_abs_ret": round(acf1_abs, 4),
        "ljungbox_p_signed": round(lb_r, 4),
        "ljungbox_p_sq": round(lb_r2, 6),
    }


# === SNIPPET: ewma_garch | Ước lượng GARCH(1,1) bằng scipy.optimize.minimize và so sánh EWMA ===
def fit_garch11_mle(eps_train: np.ndarray) -> tuple[float, float, float]:
    """Khớp tham số GARCH(1,1): sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2."""
    var0 = float(np.var(eps_train))

    def neg_loglik(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-6 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.999:
            return 1e12
        n = len(eps_train)
        s2 = np.empty(n, dtype=np.float64)
        s2[0] = var0
        for t in range(1, n):
            s2[t] = omega + alpha * (eps_train[t - 1] ** 2) + beta * s2[t - 1]
        return float(0.5 * np.sum(np.log(s2) + (eps_train ** 2) / s2))

    res = minimize(neg_loglik, x0=np.array([0.15, 0.10, 0.80]), method="Nelder-Mead", options={"maxiter": 2500})
    omega, alpha, beta = [float(v) for v in res.x]
    return omega, alpha, beta


def evaluate_volatility_models(returns: np.ndarray, train_size: int = 560) -> dict[str, object]:
    """Khớp tham số trên Train và đánh giá dự báo biến động 1-bước ngoài mẫu trên Test."""
    r_tr = returns[:train_size]
    mu_tr = float(np.mean(r_tr))
    var0 = float(np.var(r_tr - mu_tr))
    omega, alpha, beta = fit_garch11_mle(r_tr - mu_tr)

    eps_all = returns - mu_tr
    n = len(returns)
    s2_garch = np.empty(n, dtype=np.float64)
    s2_ewma = np.empty(n, dtype=np.float64)
    s2_garch[0] = var0
    s2_ewma[0] = var0

    lam = 0.94
    for t in range(1, n):
        s2_garch[t] = omega + alpha * (eps_all[t - 1] ** 2) + beta * s2_garch[t - 1]
        s2_ewma[t] = lam * s2_ewma[t - 1] + (1.0 - lam) * (eps_all[t - 1] ** 2)

    eps_te = eps_all[train_size:]
    e2_te = eps_te ** 2
    abs_te = np.abs(eps_te)
    candidates = {
        "ConstantVariance": np.full(len(eps_te), var0),
        "EWMA(lambda=0.94)": s2_ewma[train_size:],
        "GARCH(1,1)": s2_garch[train_size:],
    }

    rows = []
    for name, s2_hat in candidates.items():
        qlike = float(np.mean(np.log(s2_hat) + e2_te / s2_hat))
        mse_var = float(np.mean((s2_hat - e2_te) ** 2))
        sigma_hat = np.sqrt(s2_hat)
        corr_abs = float(np.corrcoef(sigma_hat, abs_te)[0, 1]) if np.std(sigma_hat) > 1e-12 else 0.0
        rows.append(
            {
                "model": name,
                "test_qlike": round(qlike, 4),
                "test_mse_var": round(mse_var, 2),
                "corr_sigma_abs_eps": round(corr_abs, 4),
            }
        )

    return {
        "omega": round(omega, 4),
        "alpha": round(alpha, 4),
        "beta": round(beta, 4),
        "persistence": round(alpha + beta, 4),
        "table": pd.DataFrame(rows),
        "sigma_garch_te": np.sqrt(s2_garch[train_size:]),
    }


# === SNIPPET: regime_gmm_hmm | Phát hiện chế độ thị trường với GaussianMixture & Markov Filter ===
def detect_market_regimes(df: pd.DataFrame, train_size: int = 560) -> dict[str, object]:
    """Khớp GMM 2 trạng thái trên Train, ước lượng ma trận chuyển Markov và lọc nhân quả trên Test."""
    work = df.copy()
    work["abs_ret"] = work["return_pct"].abs()
    work["log_vol"] = np.log(work["volume"])

    scaler = StandardScaler().fit(work.iloc[:train_size][["abs_ret", "log_vol"]])
    X_tr = scaler.transform(work.iloc[:train_size][["abs_ret", "log_vol"]])
    X_all = scaler.transform(work[["abs_ret", "log_vol"]])

    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=SEED).fit(X_tr)
    raw_states_tr = gmm.predict(X_tr)

    # Sắp xếp nhãn cụm sao cho State 0 = Yên ả (abs_ret nhỏ hơn), State 1 = Biến động mạnh
    mean_abs_0 = float(work.iloc[:train_size].loc[raw_states_tr == 0, "abs_ret"].mean())
    mean_abs_1 = float(work.iloc[:train_size].loc[raw_states_tr == 1, "abs_ret"].mean())
    order_idx = [0, 1] if mean_abs_0 <= mean_abs_1 else [1, 0]

    mapped_tr = np.array([order_idx.index(s) for s in raw_states_tr], dtype=int)
    trans_mat = np.zeros((2, 2), dtype=np.float64)
    for s_prev, s_next in zip(mapped_tr[:-1], mapped_tr[1:]):
        trans_mat[s_prev, s_next] += 1.0
    # Làm mượt Laplace (+1) để tránh xác suất chuyển bằng 0 tuyệt đối
    trans_mat = (trans_mat + 1.0) / (trans_mat.sum(axis=1, keepdims=True) + 2.0)

    # Bộ lọc tiến nhân quả P(S_t | x_{1:t}) không nhìn trước dữ liệu tương lai
    means = gmm.means_[order_idx]
    covs = gmm.covariances_[order_idx]
    n_all = len(work)
    post_hmm = np.zeros((n_all, 2), dtype=np.float64)
    init_prior = np.array([np.mean(mapped_tr == 0), np.mean(mapped_tr == 1)], dtype=np.float64)

    for t in range(n_all):
        prior_t = init_prior if t == 0 else post_hmm[t - 1] @ trans_mat
        lik_t = np.array(
            [
                multivariate_normal.pdf(X_all[t], mean=means[0], cov=covs[0]),
                multivariate_normal.pdf(X_all[t], mean=means[1], cov=covs[1]),
            ]
        )
        unnorm = prior_t * np.maximum(lik_t, 1e-300)
        post_hmm[t] = unnorm / np.sum(unnorm)

    y_true_te = work.iloc[train_size:]["regime_vol"].to_numpy()
    p_gmm_te = gmm.predict_proba(X_all[train_size:])[:, order_idx[1]]
    p_hmm_te = post_hmm[train_size:, 1]

    return {
        "trans_matrix": np.round(trans_mat, 4),
        "dur_calm_days": round(float(1.0 / (1.0 - trans_mat[0, 0])), 2),
        "dur_highvol_days": round(float(1.0 / (1.0 - trans_mat[1, 1])), 2),
        "gmm_test_auc": round(float(roc_auc_score(y_true_te, p_gmm_te)), 4),
        "gmm_test_acc": round(float(accuracy_score(y_true_te, p_gmm_te >= 0.5)), 4),
        "hmm_test_auc": round(float(roc_auc_score(y_true_te, p_hmm_te)), 4),
        "hmm_test_acc": round(float(accuracy_score(y_true_te, p_hmm_te >= 0.5)), 4),
        "hmm_test_f1": round(float(f1_score(y_true_te, p_hmm_te >= 0.5)), 4),
        "hmm_prob_te": p_hmm_te,
    }


def main() -> None:
    df = load_stock_returns()
    print("=== 1. Dữ liệu giáo dục tổng hợp stock_returns_daily.csv ===")
    print("Lưu ý: Đây là bộ dữ liệu tổng hợp phục vụ học quản trị rủi ro, tuyệt đối không cam kết lợi nhuận.")
    print(f"Shape: {df.shape} | Khoảng thời gian: {df['date'].min().date()} -> {df['date'].max().date()}")

    diag = diagnose_volatility_clustering(df["return_pct"])
    print("\n=== 2. Chẩn đoán cụm biến động (Volatility Clustering) ===")
    print(f"ACF(1) lợi suất có dấu r_t = {diag['acf1_signed_ret']} (Ljung-Box p={diag['ljungbox_p_signed']})")
    print(f"ACF(1) của r_t^2          = {diag['acf1_sq_ret']} | ACF(5) r_t^2 = {diag['acf5_sq_ret']} (Ljung-Box p={diag['ljungbox_p_sq']})")
    print(f"ACF(1) của |r_t|          = {diag['acf1_abs_ret']}")

    print("\n=== 3. Khớp GARCH(1,1) trên Train (560 ngày) và đánh giá ngoài mẫu (240 ngày) ===")
    vol_res = evaluate_volatility_models(df["return_pct"].to_numpy(), train_size=560)
    print(
        f"Tham số GARCH(1,1): omega={vol_res['omega']}, alpha={vol_res['alpha']}, "
        f"beta={vol_res['beta']}, persistence (alpha+beta)={vol_res['persistence']}"
    )
    print(vol_res["table"].to_string(index=False))

    print("\n=== 4. Regime Detection bằng GaussianMixture + Causal Markov Filter ===")
    reg_res = detect_market_regimes(df, train_size=560)
    print("Ma trận chuyển trạng thái ước lượng trên Train:\n", reg_res["trans_matrix"])
    print(f"Thời lượng kỳ vọng: Chế độ êm ~ {reg_res['dur_calm_days']} ngày | Biến động mạnh ~ {reg_res['dur_highvol_days']} ngày")
    print(f"Test GMM thuần (không nhớ chuỗi): ROC-AUC = {reg_res['gmm_test_auc']} | Acc = {reg_res['gmm_test_acc']}")
    print(f"Test Causal GMM-HMM Filter:       ROC-AUC = {reg_res['hmm_test_auc']} | Acc = {reg_res['hmm_test_acc']} | F1 = {reg_res['hmm_test_f1']}")

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.6), sharex=True)
    test_df = df.iloc[560:]
    axes[0].plot(test_df["date"], test_df["return_pct"].abs(), alpha=0.45, label="|return_pct| thực tế")
    axes[0].plot(test_df["date"], vol_res["sigma_garch_te"], color="#dc2626", linewidth=1.4, label="GARCH(1,1) sigma_t")
    axes[0].set_title("Ước lượng biến động GARCH(1,1) ngoài mẫu")
    axes[0].legend(fontsize=8)
    axes[1].plot(test_df["date"], reg_res["hmm_prob_te"], color="#7c3aed", label="P(Chế độ biến động mạnh | quá khứ)")
    axes[1].fill_between(test_df["date"], 0, test_df["regime_vol"], alpha=0.2, color="#f59e0b", label="Regime tham chiếu")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
