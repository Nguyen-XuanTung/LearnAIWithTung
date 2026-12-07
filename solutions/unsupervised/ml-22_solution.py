"""Lời giải tham khảo ML-22 (Dạng A, B, C, D): K-Means và phân nhóm khách hàng trên customer_rfm.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
RFM_COLS = ["recency_days", "frequency", "monetary_million", "avg_basket"]


def analyze_kmeans_rfm_code() -> dict[str, object]:
    return {
        "id_dropped": True,
        "scaler_before_kmeans": True,
        "init_strategy": "k-means++",
        "why_not_min_inertia": "Inertia luôn giảm đơn điệu về 0 khi K tiến tới n nên không thể chọn K chỉ bằng cực tiểu Inertia.",
    }


def run_kmeans_k5(df: pd.DataFrame) -> dict[str, float]:
    X_rfm = df[RFM_COLS].copy()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("km", KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=SEED)),
        ]
    )
    labels = pipe.fit_predict(X_rfm)
    X_sc = pipe.named_steps["scaler"].transform(X_rfm)
    counts = np.bincount(labels)
    return {
        "inertia": round(float(pipe.named_steps["km"].inertia_), 2),
        "silhouette": round(float(silhouette_score(X_sc, labels)), 4),
        "largest_cluster_size": int(np.max(counts)),
    }


def fixed_scaled_kmeans(df: pd.DataFrame) -> dict[str, float]:
    X_rfm = df[RFM_COLS].copy()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("km", KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=SEED)),
        ]
    )
    labels = pipe.fit_predict(X_rfm)
    X_sc = pipe.named_steps["scaler"].transform(X_rfm)
    counts = np.bincount(labels)
    return {
        "silhouette_scaled": round(float(silhouette_score(X_sc, labels)), 4),
        "min_cluster_size": int(np.min(counts)),
    }


def profile_and_assign_vip(df: pd.DataFrame) -> dict[str, float]:
    X_rfm = df[RFM_COLS].copy()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("km", KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=SEED)),
        ]
    )
    work = df.copy()
    work["cluster"] = pipe.fit_predict(X_rfm)
    new_cust = pd.DataFrame([{"recency_days": 5, "frequency": 30, "monetary_million": 38.0, "avg_basket": 1.27}])
    vip_cid = int(pipe.predict(new_cust)[0])
    vip_monetary = float(work.loc[work["cluster"] == vip_cid, "monetary_million"].mean())
    return {
        "vip_cluster_id": vip_cid,
        "vip_cluster_monetary_mean": round(vip_monetary, 2),
    }


if __name__ == "__main__":
    df_rfm = pd.read_csv(ROOT / "datasets" / "customer_rfm.csv")
    print("EX1:", analyze_kmeans_rfm_code())
    print("EX2:", run_kmeans_k5(df_rfm))
    print("EX3:", fixed_scaled_kmeans(df_rfm))
    print("EX4:", profile_and_assign_vip(df_rfm))
