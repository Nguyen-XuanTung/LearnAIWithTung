"""Lời giải bài tập ML-23: Khoảng cách liên kết phân cấp và thuật toán DBSCAN từ đầu."""

from __future__ import annotations

from collections import deque

import numpy as np


def cluster_linkage_distance(
    A: np.ndarray,
    B: np.ndarray,
    method: str = "ward",
) -> float:
    """Tính khoảng cách giữa hai cụm A (n_A, d) và B (n_B, d) theo tiêu chí linkage."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    if A_arr.ndim != 2 or B_arr.ndim != 2 or A_arr.shape[0] == 0 or B_arr.shape[0] == 0:
        raise ValueError("A và B phải là ma trận 2 chiều khác rỗng.")
    if A_arr.shape[1] != B_arr.shape[1]:
        raise ValueError("A và B phải có cùng số chiều đặc trưng d.")

    valid_methods = {"single", "complete", "average", "ward"}
    if method not in valid_methods:
        raise ValueError(f"method phải thuộc {sorted(valid_methods)}.")

    if method == "ward":
        n_a, n_b = A_arr.shape[0], B_arr.shape[0]
        mu_a = np.mean(A_arr, axis=0)
        mu_b = np.mean(B_arr, axis=0)
        delta_sse = (n_a * n_b / (n_a + n_b)) * float(np.sum((mu_a - mu_b) ** 2))
        return float(np.sqrt(2.0 * delta_sse))

    diff = A_arr[:, np.newaxis, :] - B_arr[np.newaxis, :, :]
    pairwise = np.sqrt(np.sum(diff * diff, axis=2))
    if method == "single":
        return float(np.min(pairwise))
    if method == "complete":
        return float(np.max(pairwise))
    return float(np.mean(pairwise))


def dbscan_fit_predict(
    X: np.ndarray,
    eps: float,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cài đặt thuật toán DBSCAN từ đầu, trả về (labels, core_mask)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("X phải là ma trận 2 chiều (n, d) với n >= 1.")
    if eps <= 0.0:
        raise ValueError("Tham số eps phải dương (> 0).")
    if min_samples < 1:
        raise ValueError("Tham số min_samples phải >= 1.")

    n = X_arr.shape[0]
    diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff * diff, axis=2))

    adj = dist_matrix <= eps
    core_mask = np.sum(adj, axis=1) >= min_samples

    labels = np.full(n, -1, dtype=np.int64)
    cluster_id = 0

    for i in range(n):
        if labels[i] != -1 or not core_mask[i]:
            continue
        labels[i] = cluster_id
        queue: deque[int] = deque([i])
        while queue:
            curr = queue.popleft()
            if not core_mask[curr]:
                continue
            for nb in np.flatnonzero(adj[curr]):
                if labels[nb] == -1:
                    labels[nb] = cluster_id
                    if core_mask[nb]:
                        queue.append(int(nb))
        cluster_id += 1

    return labels, core_mask


if __name__ == "__main__":
    cluster_a = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.4]])
    cluster_b = np.array([[3.0, 0.0], [3.0, 1.5], [4.2, 0.0]])
    for m in ["single", "complete", "average", "ward"]:
        print(f"linkage={m:<8} -> {cluster_linkage_distance(cluster_a, cluster_b, method=m):.4f}")

    X_pts = np.vstack([cluster_a, cluster_b, np.array([[7.0, 4.0]])])
    lbls, core = dbscan_fit_predict(X_pts, eps=1.6, min_samples=3)
    print("labels:", lbls.tolist())
    print("core_indices:", np.flatnonzero(core).tolist())
