"""Lời giải tham khảo ML-23 (Dạng A, B, C, F): DBSCAN, HDBSCAN và Hierarchical Clustering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
RFM_COLS = ["recency_days", "frequency", "monetary_million", "avg_basket"]


def analyze_density_clustering_code() -> dict[str, object]:
    return {
        "noise_label_value": -1,
        "silhouette_noise_rule": "Phải lọc bỏ nhãn -1 trước khi tính silhouette_score vì -1 không phải một cụm.",
        "hdbscan_module": "sklearn.cluster.HDBSCAN",
        "why_hdbscan_over_dbscan": "HDBSCAN tự thích nghi với nhiều mức mật độ khác nhau mà không cần dò tham số eps thủ công.",
    }


def run_ward_rfm(df: pd.DataFrame) -> dict[str, float]:
    X_sc = StandardScaler().fit_transform(df[RFM_COLS])
    labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X_sc)
    counts = np.bincount(labels)
    return {
        "silhouette": round(float(silhouette_score(X_sc, labels)), 4),
        "min_cluster_size": int(np.min(counts)),
        "max_cluster_size": int(np.max(counts)),
    }


def fixed_hdbscan_moons() -> dict[str, object]:
    X_moons, _ = make_moons(n_samples=260, noise=0.06, random_state=SEED)
    outliers = np.array([[-1.6, 1.4], [2.4, 1.3], [0.5, -1.3], [-1.3, -0.8], [2.2, -0.9], [0.4, 1.7]])
    X_all = np.vstack([X_moons, outliers])
    X_sc = StandardScaler().fit_transform(X_all)

    labels = HDBSCAN(min_cluster_size=12, copy=True).fit_predict(X_sc)
    valid = labels != -1
    n_clusters = len(set(labels[valid]))
    sil = float(silhouette_score(X_sc[valid], labels[valid]))
    return {
        "clusters": n_clusters,
        "noise_points": int(np.sum(labels == -1)),
        "sil_non_noise": round(sil, 4),
    }


def compare_moons_algorithms() -> dict[str, float]:
    X_moons, y_moons = make_moons(n_samples=260, noise=0.06, random_state=SEED)
    outliers = np.array([[-1.6, 1.4], [2.4, 1.3], [0.5, -1.3], [-1.3, -0.8], [2.2, -0.9], [0.4, 1.7]])
    X_all = np.vstack([X_moons, outliers])
    X_sc = StandardScaler().fit_transform(X_all)
    n_in = len(X_moons)

    algos = {
        "KMeans": KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=SEED),
        "Agglomerative_Ward": AgglomerativeClustering(n_clusters=2, linkage="ward"),
        "DBSCAN": DBSCAN(eps=0.30, min_samples=5),
        "HDBSCAN": HDBSCAN(min_cluster_size=12, copy=True),
    }
    return {
        name: round(float(adjusted_rand_score(y_moons, est.fit_predict(X_sc)[:n_in])), 4)
        for name, est in algos.items()
    }


if __name__ == "__main__":
    df_rfm = pd.read_csv(ROOT / "datasets" / "customer_rfm.csv")
    print("EX1:", analyze_density_clustering_code())
    print("EX2:", run_ward_rfm(df_rfm))
    print("EX3:", fixed_hdbscan_moons())
    print("EX4:", compare_moons_algorithms())
