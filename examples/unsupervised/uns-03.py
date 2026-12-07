"""UNS-03: Gaussian Mixture Model (GMM) và đánh giá phân cụm khi không có nhãn."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "customer_rfm.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/customer_rfm.csv"
RFM_COLS = ["recency_days", "frequency", "monetary_million", "avg_basket"]


# === SNIPPET: soft_vs_hard | Cụm elip kéo dài và xác suất mềm predict_proba của GMM ===
def compare_kmeans_vs_gmm_elliptical(seed: int = SEED) -> dict[str, object]:
    """Chứng minh GMM (covariance_type='full') bắt chuẩn cụm elip hơn K-Means."""
    rng = np.random.default_rng(seed)
    n_per = 150
    cov = np.array([[1.8, 1.55], [1.55, 1.5]])
    c0 = rng.multivariate_normal([-1.8, 0.0], cov, size=n_per)
    c1 = rng.multivariate_normal([0.0, 0.0], cov, size=n_per)
    c2 = rng.multivariate_normal([1.8, 0.0], cov, size=n_per)
    X_aniso = np.vstack([c0, c1, c2])
    y_true = np.array([0] * n_per + [1] * n_per + [2] * n_per)
    X_scaled = StandardScaler().fit_transform(X_aniso)

    km_labels = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=seed).fit_predict(X_scaled)
    gmm = GaussianMixture(n_components=3, covariance_type="full", n_init=5, random_state=seed).fit(X_scaled)
    gmm_labels = gmm.predict(X_scaled)
    probs = gmm.predict_proba(X_scaled)
    max_probs = np.max(probs, axis=1)

    border_idx = int(np.argmin(max_probs))
    return {
        "kmeans_ari": round(float(adjusted_rand_score(y_true, km_labels)), 4),
        "gmm_full_ari": round(float(adjusted_rand_score(y_true, gmm_labels)), 4),
        "ambiguous_lt_0_80": int(np.sum(max_probs < 0.80)),
        "most_ambiguous_probs": np.round(probs[border_idx], 4).tolist(),
    }


# === SNIPPET: bic_aic_selection | Chọn K và covariance_type bằng BIC và AIC trên customer_rfm.csv ===
def select_gmm_by_bic_aic(X_scaled: np.ndarray) -> pd.DataFrame:
    """Quét số thành phần K = 2..7 và 4 loại ma trận hiệp phương sai theo BIC/AIC."""
    rows: list[dict[str, object]] = []
    for cov_type in ["spherical", "diag", "tied", "full"]:
        for k in range(2, 8):
            gmm = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                n_init=5,
                reg_covar=1e-5,
                random_state=SEED,
            ).fit(X_scaled)
            labels = gmm.predict(X_scaled)
            rows.append(
                {
                    "covariance_type": cov_type,
                    "K": k,
                    "bic": round(float(gmm.bic(X_scaled)), 2),
                    "aic": round(float(gmm.aic(X_scaled)), 2),
                    "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
                    "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
                }
            )
    return pd.DataFrame(rows)


# === SNIPPET: label_free_eval | So sánh chỉ số không nhãn: Silhouette, Davies-Bouldin, Calinski-Harabasz ===
def compare_unsupervised_evaluators(X_scaled: np.ndarray, k: int = 4) -> pd.DataFrame:
    """Đánh giá KMeans, Agglomerative(ward) và GMM trên customer_rfm.csv khi thiếu nhãn thật."""
    models = {
        "KMeans (k=4)": KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED).fit_predict(X_scaled),
        "Agglomerative (ward, k=4)": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_scaled),
        "GMM (tied, k=4)": GaussianMixture(n_components=k, covariance_type="tied", n_init=5, random_state=SEED).fit_predict(X_scaled),
        "GMM (full, k=4)": GaussianMixture(n_components=k, covariance_type="full", n_init=5, reg_covar=1e-5, random_state=SEED).fit_predict(X_scaled),
    }
    rows = []
    for name, labels in models.items():
        rows.append(
            {
                "model": name,
                "silhouette_up": round(float(silhouette_score(X_scaled, labels)), 4),
                "davies_bouldin_down": round(float(davies_bouldin_score(X_scaled, labels)), 4),
                "calinski_harabasz_up": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: stability_check | Kiểm tra độ ổn định cụm qua nhiều random seed và phân tích soft probability ===
def check_gmm_stability(df: pd.DataFrame, X_scaled: np.ndarray, k: int = 4, cov_type: str = "full") -> dict[str, object]:
    """Kiểm chứng độ đồng nhất nhãn giữa các random_state và đếm khách hàng vùng giao thoa."""
    seeds = [42, 101, 202, 303, 404]
    label_runs = []
    for s in seeds:
        g = GaussianMixture(n_components=k, covariance_type=cov_type, n_init=5, reg_covar=1e-5, random_state=s).fit(X_scaled)
        label_runs.append(g.predict(X_scaled))

    ref = label_runs[0]
    aris = [float(adjusted_rand_score(ref, other)) for other in label_runs[1:]]

    g_ref = GaussianMixture(n_components=k, covariance_type=cov_type, n_init=5, reg_covar=1e-5, random_state=SEED).fit(X_scaled)
    probs = g_ref.predict_proba(X_scaled)
    max_p = np.max(probs, axis=1)
    border_mask = max_p < 0.80

    work = df.copy()
    work["gmm_cluster"] = g_ref.predict(X_scaled)
    work["max_prob"] = np.round(max_p, 4)
    sample_border = work.loc[border_mask, ["customer_id", "recency_days", "frequency", "monetary_million", "gmm_cluster", "max_prob"]].head(4)

    return {
        "mean_seed_ari": round(float(np.mean(aris)), 4),
        "min_seed_ari": round(float(np.min(aris)), 4),
        "borderline_count": int(np.sum(border_mask)),
        "borderline_pct": round(float(np.mean(border_mask) * 100.0), 2),
        "sample_borderline": sample_border,
    }


def main() -> None:
    print("=== 1. Cụm elip bất đẳng hướng: K-Means vs GMM (predict_proba) ===")
    aniso_res = compare_kmeans_vs_gmm_elliptical(SEED)
    print(aniso_res)

    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X_scaled = StandardScaler().fit_transform(df[RFM_COLS])

    print("\n=== 2. Chọn K và covariance_type bằng BIC & AIC trên customer_rfm.csv ===")
    bic_df = select_gmm_by_bic_aic(X_scaled)
    best_bic_row = bic_df.loc[bic_df["bic"].idxmin()]
    best_aic_row = bic_df.loc[bic_df["aic"].idxmin()]
    print(f"Tốt nhất theo BIC: cov={best_bic_row['covariance_type']}, K={best_bic_row['K']}, BIC={best_bic_row['bic']}")
    print(f"Tốt nhất theo AIC: cov={best_aic_row['covariance_type']}, K={best_aic_row['K']}, AIC={best_aic_row['aic']}")
    print("\nBảng đối chiếu GMM (covariance_type='full', K=2..7):")
    print(bic_df[bic_df["covariance_type"] == "full"].to_string(index=False))

    print("\n=== 3. Đánh giá không nhãn (Silhouette, Davies-Bouldin, Calinski-Harabasz) tại K=4 ===")
    eval_df = compare_unsupervised_evaluators(X_scaled, k=4)
    print(eval_df.to_string(index=False))

    print("\n=== 4. Kiểm tra ổn định cụm qua 5 seeds và khách hàng vùng ranh giới (P_max < 0.80) ===")
    stab = check_gmm_stability(df, X_scaled, k=4, cov_type="full")
    print(
        f"Mean ARI qua seeds: {stab['mean_seed_ari']} (min={stab['min_seed_ari']}) | "
        f"Số khách vùng giao thoa: {stab['borderline_count']}/{len(df)} ({stab['borderline_pct']}%)"
    )
    print(stab["sample_borderline"].to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for cov in ["spherical", "diag", "tied", "full"]:
        sub = bic_df[bic_df["covariance_type"] == cov]
        ax.plot(sub["K"], sub["bic"], marker="o", label=cov)
    ax.set_xlabel("Số cụm K")
    ax.set_ylabel("BIC (thấp hơn là tốt hơn)")
    ax.set_title("Chọn mô hình GMM trên customer_rfm.csv theo BIC")
    ax.legend()
    plt.close(fig)


if __name__ == "__main__":
    main()
