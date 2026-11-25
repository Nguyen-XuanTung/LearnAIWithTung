"""Lời giải bài tập ML-20: Cài đặt SMOTE nội suy láng giềng và tối ưu ngưỡng theo F-beta."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.neighbors import NearestNeighbors


def smote_minority_interpolate(
    X_min: np.ndarray,
    n_synthetic: int,
    k_neighbors: int = 3,
    seed: int = 42,
) -> np.ndarray:
    """Sinh n_synthetic mẫu tổng hợp bằng nội suy tuyến tính giữa các mẫu lớp thiểu số."""
    X_arr = np.asarray(X_min, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 2:
        raise ValueError("X_min phải là mảng 2 chiều (n_min, d) với n_min >= 2.")
    if n_synthetic < 0:
        raise ValueError("n_synthetic phải không âm (>= 0).")
    if k_neighbors < 1:
        raise ValueError("k_neighbors phải >= 1.")
    if n_synthetic == 0:
        return np.empty((0, X_arr.shape[1]), dtype=np.float64)

    n_min = X_arr.shape[0]
    k = min(k_neighbors, n_min - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(X_arr)
    # Bỏ cột 0 vì cột 0 là chính mẫu đang xét (khoảng cách bằng 0)
    neighbor_indices = nn.kneighbors(X_arr, return_distance=False)[:, 1:]

    rng = np.random.default_rng(seed)
    base_idx = rng.integers(0, n_min, size=n_synthetic)
    nn_rank = rng.integers(0, k, size=n_synthetic)
    lam = rng.random(size=(n_synthetic, 1))

    x_base = X_arr[base_idx]
    x_nn = X_arr[neighbor_indices[base_idx, nn_rank]]
    return x_base + lam * (x_nn - x_base)


def find_best_threshold_fbeta(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 1.0,
) -> tuple[float, float]:
    """Tìm ngưỡng phân loại tối đa hóa điểm F-beta từ đường cong Precision-Recall."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    if y_arr.ndim != 1 or p_arr.ndim != 1 or y_arr.shape[0] != p_arr.shape[0]:
        raise ValueError("y_true và y_prob phải là mảng 1 chiều có cùng độ dài.")
    if y_arr.shape[0] == 0:
        raise ValueError("Dữ liệu đầu vào không được rỗng.")
    if np.any(np.isnan(p_arr)):
        raise ValueError("y_prob không được chứa NaN.")
    if beta <= 0.0:
        raise ValueError("Tham số beta phải dương (> 0).")

    precisions, recalls, thresholds = precision_recall_curve(y_arr, p_arr)
    if len(thresholds) == 0:
        return 0.5, 0.0

    p = precisions[:-1]
    r = recalls[:-1]
    denom = (beta**2) * p + r
    num = (1.0 + beta**2) * p * r
    f_scores = np.divide(num, denom, out=np.zeros_like(denom), where=denom > 0.0)
    best_idx = int(np.argmax(f_scores))
    return float(thresholds[best_idx]), float(f_scores[best_idx])


if __name__ == "__main__":
    X_minor = np.array([[1.0, 2.0], [2.0, 4.0], [4.0, 3.0], [1.5, 2.5]])
    X_syn = smote_minority_interpolate(X_minor, n_synthetic=3, k_neighbors=2, seed=42)
    print("X_syn shape:", X_syn.shape)
    print("X_syn:", np.round(X_syn, 4).tolist())

    y_val = np.array([1, 0, 1, 0, 0, 0])
    p_val = np.array([0.90, 0.70, 0.60, 0.40, 0.20, 0.10])
    tau_f1, best_f1 = find_best_threshold_fbeta(y_val, p_val, beta=1.0)
    tau_f2, best_f2 = find_best_threshold_fbeta(y_val, p_val, beta=2.0)
    print(f"Best F1: tau={tau_f1:.2f}, score={best_f1:.4f}")
    print(f"Best F2: tau={tau_f2:.2f}, score={best_f2:.4f}")
