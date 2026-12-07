"""ML-23: DBSCAN, HDBSCAN (sklearn.cluster) và Hierarchical Clustering + Dendrogram."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "customer_rfm.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/customer_rfm.csv"
RFM_COLS = ["recency_days", "frequency", "monetary_million", "avg_basket"]


# === SNIPPET: moons_dbscan | K-Means vs Agglomerative vs DBSCAN vs HDBSCAN trên dữ liệu phi cầu ===
def compare_on_moons_with_outliers(seed: int = SEED) -> pd.DataFrame:
    """So sánh 4 thuật toán phân cụm trên hai trăng khuyết kèm 6 điểm ngoại lai."""
    X_moons, y_moons = make_moons(n_samples=260, noise=0.06, random_state=seed)
    outliers = np.array([[-1.6, 1.4], [2.4, 1.3], [0.5, -1.3], [-1.3, -0.8], [2.2, -0.9], [0.4, 1.7]])
    X_all = np.vstack([X_moons, outliers])
    X_scaled = StandardScaler().fit_transform(X_all)

    inlier_mask = np.zeros(len(X_all), dtype=bool)
    inlier_mask[: len(X_moons)] = True

    algos = {
        "KMeans (K=2)": KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=seed),
        "Agglomerative (ward, K=2)": AgglomerativeClustering(n_clusters=2, linkage="ward"),
        "Agglomerative (single, K=2)": AgglomerativeClustering(n_clusters=2, linkage="single"),
        "DBSCAN (eps=0.30, min=5)": DBSCAN(eps=0.30, min_samples=5),
        "HDBSCAN (min_cluster=12)": HDBSCAN(min_cluster_size=12, copy=True),
    }

    rows: list[dict[str, object]] = []
    for name, est in algos.items():
        labels = est.fit_predict(X_scaled)
        n_noise = int(np.sum(labels == -1))
        n_clusters = len(set(labels) - {-1})
        ari_inlier = float(adjusted_rand_score(y_moons, labels[inlier_mask]))
        rows.append(
            {
                "algorithm": name,
                "clusters_found": n_clusters,
                "noise_points": n_noise,
                "ari_inliers": round(ari_inlier, 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: varying_density_hdbscan | Điểm yếu mật độ lệch của DBSCAN và sức mạnh HDBSCAN ===
def compare_varying_density(seed: int = SEED) -> pd.DataFrame:
    """HDBSCAN thích nghi tốt với các cụm có mật độ khác nhau nơi DBSCAN cố định eps bị kẹt."""
    X_var, y_var = make_blobs(
        n_samples=[120, 120, 120],
        centers=[[-4.0, 0.0], [0.0, 0.0], [5.0, 0.5]],
        cluster_std=[0.28, 1.20, 0.45],
        random_state=seed,
    )
    X_scaled = StandardScaler().fit_transform(X_var)

    candidates = [
        ("DBSCAN (eps=0.20, min=6)", DBSCAN(eps=0.20, min_samples=6)),
        ("DBSCAN (eps=0.55, min=6)", DBSCAN(eps=0.55, min_samples=6)),
        ("HDBSCAN (min_cluster=15)", HDBSCAN(min_cluster_size=15, min_samples=6, copy=True)),
        ("Agglomerative (ward, K=3)", AgglomerativeClustering(n_clusters=3, linkage="ward")),
    ]
    rows = []
    for name, est in candidates:
        labels = est.fit_predict(X_scaled)
        rows.append(
            {
                "algorithm": name,
                "clusters": len(set(labels) - {-1}),
                "noise_cnt": int(np.sum(labels == -1)),
                "ari": round(float(adjusted_rand_score(y_var, labels)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: k_distance_rfm | Chọn eps bằng đồ thị k-distance và chạy DBSCAN/HDBSCAN trên RFM ===
def run_density_clustering_on_rfm(csv_path: Path = DATA_PATH) -> tuple[dict[str, object], pd.DataFrame]:
    """Dùng k-distance tìm eps cho DBSCAN và chạy HDBSCAN phát hiện ngoại lai trên customer_rfm.csv."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X_scaled = StandardScaler().fit_transform(df[RFM_COLS])

    # Đồ thị k-distance với k = 5 (khớp min_samples = 5)
    nn = NearestNeighbors(n_neighbors=5).fit(X_scaled)
    dists, _ = nn.kneighbors(X_scaled)
    k_dists = np.sort(dists[:, -1])
    q85, q95, q99 = np.quantile(k_dists, [0.85, 0.95, 0.99])

    db = DBSCAN(eps=0.75, min_samples=5).fit(X_scaled)
    hdb = HDBSCAN(min_cluster_size=15, min_samples=5, copy=True).fit(X_scaled)

    rows = []
    for name, labels in [("DBSCAN (eps=0.75, min=5)", db.labels_), ("HDBSCAN (min_cluster=15)", hdb.labels_)]:
        valid = labels != -1
        n_clust = len(set(labels[valid]))
        sil = float(silhouette_score(X_scaled[valid], labels[valid])) if n_clust >= 2 else float("nan")
        rows.append(
            {
                "method": name,
                "clusters": n_clust,
                "outliers_noise": int(np.sum(labels == -1)),
                "sil_non_noise": round(sil, 4) if not np.isnan(sil) else None,
            }
        )

    summary = {
        "kdist_q85": round(float(q85), 4),
        "kdist_q95": round(float(q95), 4),
        "kdist_q99": round(float(q99), 4),
        "table": pd.DataFrame(rows),
    }
    return summary, df.loc[hdb.labels_ == -1, ["customer_id", *RFM_COLS]].head(5)


# === SNIPPET: dendrogram_ward | Dựng cây phân cấp SciPy và so sánh Agglomerative linkage ===
def run_hierarchical_rfm(csv_path: Path = DATA_PATH) -> tuple[np.ndarray, pd.DataFrame]:
    """Dựng ma trận hợp nhất Ward của SciPy và đánh giá AgglomerativeClustering trên RFM."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X_scaled = StandardScaler().fit_transform(df[RFM_COLS])

    Z = linkage(X_scaled, method="ward")
    last_merges = np.round(Z[-6:, 2], 4)

    rows = []
    for link_type in ["ward", "complete", "average", "single"]:
        agg = AgglomerativeClustering(n_clusters=4, linkage=link_type)
        labels = agg.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        counts = np.bincount(labels).tolist()
        rows.append(
            {
                "linkage": link_type,
                "silhouette_k4": round(sil, 4),
                "cluster_sizes": str(counts),
            }
        )
    # Kiểm chứng đồng nhất giữa fcluster của SciPy và AgglomerativeClustering(ward)
    scipy_labels = fcluster(Z, t=4, criterion="maxclust")
    ward_labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X_scaled)
    assert adjusted_rand_score(scipy_labels, ward_labels) > 0.999
    return last_merges, pd.DataFrame(rows)


def main() -> None:
    print("=== 1. Dữ liệu phi cầu (make_moons + 6 ngoại lai): K-Means vs DBSCAN vs HDBSCAN ===")
    moons_df = compare_on_moons_with_outliers(SEED)
    print(moons_df.to_string(index=False))

    print("\n=== 2. Cụm khác mật độ: DBSCAN cố định eps vs HDBSCAN ===")
    var_df = compare_varying_density(SEED)
    print(var_df.to_string(index=False))

    print("\n=== 3. Áp dụng k-distance, DBSCAN và HDBSCAN trên customer_rfm.csv ===")
    rfm_sum, noise_head = run_density_clustering_on_rfm()
    print(f"Phân vị k-distance (k=5): q85={rfm_sum['kdist_q85']}, q95={rfm_sum['kdist_q95']}, q99={rfm_sum['kdist_q99']}")
    print(rfm_sum["table"].to_string(index=False))
    print("Ví dụ khách hàng bị HDBSCAN tách thành ngoại lai (-1):")
    print(noise_head.to_string(index=False))

    print("\n=== 4. Hierarchical Clustering & SciPy Dendrogram (Ward) trên customer_rfm.csv ===")
    merges, link_df = run_hierarchical_rfm()
    print("6 độ cao hợp nhất cuối cùng trên Ward dendrogram:", merges.tolist())
    print(link_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.2))
    from scipy.cluster.hierarchy import dendrogram
    df = pd.read_csv(DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL)
    Z_sample = linkage(StandardScaler().fit_transform(df[RFM_COLS].iloc[:80]), method="ward")
    dendrogram(Z_sample, truncate_mode="lastp", p=12, ax=ax)
    ax.set_title("Dendrogram rút gọn (Ward linkage, 80 khách hàng mẫu)")
    plt.close(fig)


if __name__ == "__main__":
    main()
