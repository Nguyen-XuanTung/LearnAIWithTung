"""Lời giải bài tập ML-25: Cài đặt độ dài đường đi BST c(m) và Local Outlier Factor (LOF)."""

from __future__ import annotations

import math
import numpy as np


def expected_bst_path_length(m: int) -> float:
    """Tính độ dài đường đi trung bình lý thuyết c(m) trong cây tìm kiếm nhị phân chưa thành công."""
    if not isinstance(m, (int, np.integer)) or isinstance(m, bool) or int(m) < 0:
        raise ValueError("m phải là số nguyên không âm.")
    m_int = int(m)
    if m_int < 2:
        return 0.0
    if m_int == 2:
        return 1.0
    harmonic = math.log(m_int - 1) + float(np.euler_gamma)
    return float(2.0 * harmonic - (2.0 * (m_int - 1)) / m_int)


def compute_lof_scores(X: np.ndarray, k: int = 2) -> np.ndarray:
    """Tính vector chỉ số bất thường cục bộ LOF_k(p) cho từng mẫu trong ma trận X."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("X phải là ma trận 2D khác rỗng có dạng (n, d).")
    if not np.all(np.isfinite(arr)):
        raise ValueError("X không được chứa NaN hoặc Inf.")

    n = arr.shape[0]
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or int(k) < 1 or int(k) >= n:
        raise ValueError("k phải là số nguyên thỏa mãn 1 <= k < n.")
    k_int = int(k)

    # Bước 1: Tính ma trận khoảng cách Euclid (n, n)
    diff = arr[:, None, :] - arr[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))

    # Bước 2: Tìm k-distance và tập láng giềng N_k(i) cho từng điểm i
    k_dist = np.zeros(n, dtype=np.float64)
    neighbors: list[np.ndarray] = []
    for i in range(n):
        other_dists = np.delete(dist_matrix[i], i)
        k_dist[i] = float(np.partition(other_dists, k_int - 1)[k_int - 1])
        mask = (dist_matrix[i] <= k_dist[i] + 1e-12) & (np.arange(n) != i)
        neighbors.append(np.where(mask)[0])

    # Bước 3: Tính mật độ với tới cục bộ lrd_k(i)
    lrd = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nbrs = neighbors[i]
        reach_dists = np.maximum(k_dist[nbrs], dist_matrix[i, nbrs])
        mean_reach = float(np.mean(reach_dists))
        if mean_reach <= 1e-12:
            raise ValueError("Tồn tại cụm điểm trùng nhau hoàn toàn khiến khoảng cách với tới bằng 0.")
        lrd[i] = 1.0 / mean_reach

    # Bước 4: Tính chỉ số LOF_k(i) = trung bình tỷ số lrd_k(o) / lrd_k(i)
    lof = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nbrs = neighbors[i]
        lof[i] = float(np.mean(lrd[nbrs] / lrd[i]))
    return lof


if __name__ == "__main__":
    X_sample = np.array([[0.0], [1.0], [1.4], [3.0], [8.0]])
    c_8 = expected_bst_path_length(8)
    lof_vals = compute_lof_scores(X_sample, k=2)
    print(f"c(8): {round(c_8, 6)}")
    print(f"LOF: {[round(float(v), 6) for v in lof_vals]}")
