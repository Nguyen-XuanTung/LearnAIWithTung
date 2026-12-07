"""ML-22: K-Means và phân nhóm khách hàng trên datasets/customer_rfm.csv."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "customer_rfm.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/customer_rfm.csv"
RFM_COLS = ["recency_days", "frequency", "monetary_million", "avg_basket"]


# === SNIPPET: prep | Đọc customer_rfm.csv và kiểm tra chênh lệch thang đo ===
def load_rfm_data(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc dữ liệu khách hàng RFM, tách riêng ID và ma trận đặc trưng số."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X_rfm = df[RFM_COLS].copy()
    return df, X_rfm


# === SNIPPET: scale_trap | Chứng minh tác động của StandardScaler trước K-Means ===
def compare_unscaled_vs_scaled(X_rfm: pd.DataFrame, k: int = 4) -> dict[str, float]:
    """So sánh phân cụm K-Means có và không có StandardScaler."""
    km_raw = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED)
    labels_raw = km_raw.fit_predict(X_rfm)

    pipe_scaled = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("km", KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED)),
        ]
    )
    labels_scaled = pipe_scaled.fit_predict(X_rfm)
    X_scaled = pipe_scaled.named_steps["scaler"].transform(X_rfm)

    return {
        "ari_raw_vs_scaled": round(float(adjusted_rand_score(labels_raw, labels_scaled)), 4),
        "sil_scaled_space_of_raw": round(float(silhouette_score(X_scaled, labels_raw)), 4),
        "sil_scaled_space_of_scaled": round(float(silhouette_score(X_scaled, labels_scaled)), 4),
    }


# === SNIPPET: elbow_silhouette | Quét số cụm K qua Inertia (Elbow) và Silhouette ===
def scan_k_elbow_silhouette(X_rfm: pd.DataFrame, k_min: int = 2, k_max: int = 8) -> pd.DataFrame:
    """Chạy Pipeline(StandardScaler + KMeans) qua nhiều giá trị K để tìm điểm gập Elbow và Silhouette."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_rfm)
    rows: list[dict[str, object]] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED)
        labels = km.fit_predict(X_scaled)
        rows.append(
            {
                "K": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: segment_profile | Huấn luyện KMeans chuẩn và diễn giải nghiệp vụ từng phân khúc ===
def build_customer_segments(df: pd.DataFrame, X_rfm: pd.DataFrame, n_clusters: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, Pipeline]:
    """Gắn nhãn cụm và tổng hợp chân dung khách hàng trên đơn vị gốc."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("km", KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=SEED)),
        ]
    )
    labels = pipe.fit_predict(X_rfm)

    work = df.copy()
    work["cluster"] = labels

    profile = (
        work.groupby("cluster")
        .agg(
            count=("customer_id", "count"),
            recency_mean=("recency_days", "mean"),
            frequency_mean=("frequency", "mean"),
            monetary_mean=("monetary_million", "mean"),
            avg_basket_mean=("avg_basket", "mean"),
            top_channel=("channel", lambda s: s.mode().iloc[0]),
        )
        .round(2)
        .sort_values("monetary_mean", ascending=False)
        .reset_index()
    )
    return work, profile, pipe


def main() -> None:
    df, X_rfm = load_rfm_data()
    print("=== 1. Khám phá thang đo trên dataset customer_rfm.csv ===")
    print(f"Kích thước bảng: {df.shape} | Cột RFM sử dụng: {RFM_COLS}")
    print("Độ lệch chuẩn từng cột (chưa chuẩn hóa):", X_rfm.std().round(3).to_dict())

    print("\n=== 2. Bẫy quên StandardScaler (K=4) ===")
    scale_cmp = compare_unscaled_vs_scaled(X_rfm, k=4)
    print(scale_cmp)

    print("\n=== 3. Khảo sát Elbow (Inertia) và Silhouette cho K = 2..8 ===")
    scan_df = scan_k_elbow_silhouette(X_rfm, 2, 8)
    print(scan_df.to_string(index=False))

    best_k = int(scan_df.loc[scan_df["silhouette"].idxmax(), "K"])
    print(f"\n=== 4. Chân dung phân khúc khách hàng tại K = {best_k} (hoặc K=4 theo nghiệp vụ) ===")
    _, profile_df, pipe = build_customer_segments(df, X_rfm, n_clusters=4)
    print(profile_df.to_string(index=False))

    # Dự đoán phân khúc cho một khách hàng mới qua Pipeline (tự động scale theo tập gốc)
    new_cust = pd.DataFrame([{"recency_days": 8, "frequency": 25, "monetary_million": 32.0, "avg_basket": 1.28}])
    new_cluster = int(pipe.predict(new_cust)[0])
    print(f"\nKhách hàng mới (recency=8, freq=25, monetary=32tr, basket=1.28tr) -> cụm {new_cluster}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(scan_df["K"], scan_df["inertia"], marker="o", color="#2563eb")
    axes[0].set_title("Đường cong Elbow (Inertia)")
    axes[0].set_xlabel("Số cụm K")
    axes[1].plot(scan_df["K"], scan_df["silhouette"], marker="s", color="#16a34a")
    axes[1].set_title("Silhouette Score theo K")
    axes[1].set_xlabel("Số cụm K")
    plt.close(fig)


if __name__ == "__main__":
    main()
