"""Lời giải bài tập ML-07: Cài đặt hàm dự đoán KNN theo batch với chuẩn hóa tùy chọn."""

from __future__ import annotations

import numpy as np


def knn_predict_batch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    k: int = 3,
    metric: str = "euclidean",
    weights: str = "uniform",
    standardize: bool = False,
) -> np.ndarray:
    """Dự đoán nhãn phân loại KNN cho batch X_query (m, d) dựa trên X_train (n, d)."""
    tr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train)
    q = np.asarray(X_query, dtype=np.float64)

    if tr.ndim != 2 or q.ndim != 2 or y_arr.ndim != 1:
        raise ValueError("X_train và X_query phải là mảng 2 chiều, y_train phải là mảng 1 chiều.")
    if tr.shape[0] == 0 or q.shape[0] == 0:
        raise ValueError("X_train và X_query không được rỗng.")
    if tr.shape[0] != y_arr.shape[0]:
        raise ValueError("Số hàng của X_train phải bằng độ dài của y_train.")
    if tr.shape[1] != q.shape[1]:
        raise ValueError("Số đặc trưng của X_train và X_query phải khớp nhau.")
    if k < 1 or k > tr.shape[0]:
        raise ValueError("k phải nằm trong khoảng [1, n_train].")
    if metric not in ("euclidean", "manhattan"):
        raise ValueError("metric chỉ hỗ trợ 'euclidean' hoặc 'manhattan'.")
    if weights not in ("uniform", "distance"):
        raise ValueError("weights chỉ hỗ trợ 'uniform' hoặc 'distance'.")

    if standardize:
        # Chỉ ước lượng mean và std trên tập huấn luyện để tránh rò rỉ dữ liệu
        mean = np.mean(tr, axis=0)
        std = np.std(tr, axis=0)
        std = np.where(std == 0.0, 1.0, std)
        tr = (tr - mean) / std
        q = (q - mean) / std

    diff = q[:, np.newaxis, :] - tr[np.newaxis, :, :]
    if metric == "euclidean":
        dists = np.sqrt(np.sum(diff**2, axis=2))
    else:
        dists = np.sum(np.abs(diff), axis=2)

    nn_indices = np.argsort(dists, axis=1, kind="mergesort")[:, :k]
    classes = np.unique(y_arr)
    preds = np.empty(q.shape[0], dtype=y_arr.dtype)

    for i in range(q.shape[0]):
        idx = nn_indices[i]
        neighbor_labels = y_arr[idx]
        neighbor_dists = dists[i, idx]
        if weights == "uniform":
            w = np.ones(k, dtype=np.float64)
        else:
            zero_mask = neighbor_dists == 0.0
            w = zero_mask.astype(np.float64) if np.any(zero_mask) else 1.0 / neighbor_dists
        scores = np.array([np.sum(w[neighbor_labels == cls]) for cls in classes], dtype=np.float64)
        preds[i] = classes[int(np.argmax(scores))]

    return preds


if __name__ == "__main__":
    X_tr = np.array([
        [3.0, 3.5],
        [4.0, 4.0],
        [1.0, 3.0],
        [3.0, 0.0],
        [7.0, 3.0],
        [6.0, 7.0],
    ])
    y_tr = np.array([0, 1, 1, 0, 0, 1])
    X_q = np.array([[3.0, 3.0], [6.0, 6.0]])

    print("Uniform:", knn_predict_batch(X_tr, y_tr, X_q, k=3, weights="uniform").tolist())
    print("Distance:", knn_predict_batch(X_tr, y_tr, X_q, k=3, weights="distance").tolist())
