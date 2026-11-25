"""Lời giải bài tập ML-22: Cài đặt thuật toán Lloyd cho K-Means và chọn K bằng Silhouette."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score


def kmeans_lloyd(
    X: np.ndarray,
    initial_centroids: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Chạy thuật toán Lloyd cho K-Means từ tập tâm cụm khởi tạo cho trước."""
    X_arr = np.asarray(X, dtype=np.float64)
    centroids = np.asarray(initial_centroids, dtype=np.float64).copy()

    if X_arr.ndim != 2 or X_arr.shape[0] < 1:
        raise ValueError("X phải là mảng 2 chiều (n, d) với n >= 1.")
    n_samples, n_features = X_arr.shape
    if centroids.ndim != 2 or centroids.shape[1] != n_features:
        raise ValueError("initial_centroids phải có shape (K, d) khớp số chiều với X.")
    n_clusters = centroids.shape[0]
    if not (1 <= n_clusters <= n_samples):
        raise ValueError("Số cụm K phải nằm trong [1, n].")
    if max_iter < 1 or tol < 0.0:
        raise ValueError("max_iter phải >= 1 và tol phải >= 0.")

    labels = np.zeros(n_samples, dtype=np.int64)
    inertia = 0.0
    n_iter = 0

    for step in range(1, max_iter + 1):
        diff = X_arr[:, None, :] - centroids[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(dist_sq, axis=1)

        new_centroids = centroids.copy()
        for k in range(n_clusters):
            mask = new_labels == k
            if np.any(mask):
                new_centroids[k] = np.mean(X_arr[mask], axis=0)

        post_diff = X_arr - new_centroids[new_labels]
        inertia = float(np.sum(post_diff * post_diff))
        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))

        labels = new_labels
        centroids = new_centroids
        n_iter = step
        if shift <= tol:
            break

    return labels, centroids, inertia, n_iter


def choose_best_k_silhouette(
    X: np.ndarray,
    k_values: list[int],
    random_state: int = 42,
) -> tuple[int, dict[int, float]]:
    """Quét danh sách giá trị K và chọn K có hệ số Silhouette cao nhất."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 3:
        raise ValueError("X phải là mảng 2 chiều với tối thiểu 3 mẫu để tính Silhouette.")
    if not k_values:
        raise ValueError("Danh sách k_values không được rỗng.")

    n_samples = X_arr.shape[0]
    scores: dict[int, float] = {}
    best_k = k_values[0]
    best_score = -2.0

    for k in k_values:
        if not (2 <= k < n_samples):
            raise ValueError(f"Giá trị K={k} phải thỏa 2 <= K < n.")
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = km.fit_predict(X_arr)
        sil = float(silhouette_score(X_arr, labels))
        scores[k] = round(sil, 4)
        if sil > best_score:
            best_score = sil
            best_k = k

    return best_k, scores


if __name__ == "__main__":
    X_toy = np.array([
        [1.0, 1.0],
        [1.0, 3.0],
        [4.0, 2.0],
        [7.0, 6.0],
        [8.0, 8.0],
        [9.0, 7.0],
    ])
    init_c = np.array([[1.0, 1.0], [4.0, 2.0]])
    labels, centers, inertia, n_iter = kmeans_lloyd(X_toy, init_c, max_iter=50, tol=1e-6)
    print("Labels:", labels.tolist())
    print("Centers:", np.round(centers, 4).tolist())
    print(f"Inertia: {inertia:.4f}, n_iter: {n_iter}")

    X_blobs, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.7, random_state=42)
    best_k, sil_scores = choose_best_k_silhouette(X_blobs, [2, 3, 4, 5], random_state=42)
    print("Best K:", best_k)
    print("Silhouette scores:", sil_scores)
