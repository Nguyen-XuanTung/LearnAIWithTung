"""Lời giải bài tập FND-04: Ma trận độ tương đồng Cosine theo cặp."""

from __future__ import annotations

import numpy as np


def pairwise_cosine_similarity(X: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine giữa mọi cặp vector hàng trong X (shape n x d)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Ma trận đầu vào phải là mảng 2 chiều khác rỗng.")
    norms = np.linalg.norm(arr, ord=2, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Không thể tính cosine similarity cho vector có chuẩn bằng 0.")
    normalized = arr / norms
    sim_matrix = normalized @ normalized.T
    return np.round(sim_matrix, 6)


if __name__ == "__main__":
    sample = np.array([[3.0, 4.0], [4.0, 3.0], [-4.0, 3.0]])
    print("Input shape:", sample.shape)
    print("Cosine similarity matrix:\n", pairwise_cosine_similarity(sample))
