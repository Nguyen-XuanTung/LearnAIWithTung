"""Lời giải bài tập ML-10: Tìm cặp đặc trưng và ngưỡng chia tốt nhất trong CART."""

from __future__ import annotations

import numpy as np


def _impurity(y: np.ndarray, criterion: str) -> float:
    """Tính độ bất thuần Gini hoặc Entropy cho vector nhãn rời rạc."""
    if y.size == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / y.size
    if criterion == "gini":
        return float(1.0 - np.sum(probs**2))
    nonzero = probs[probs > 0.0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def find_best_split(
    X: np.ndarray,
    y: np.ndarray,
    criterion: str = "gini",
    min_samples_leaf: int = 1,
) -> tuple[int | None, float | None, float]:
    """Tìm (feature_idx, threshold, best_gain) tối đa hóa mức giảm độ bất thuần."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)

    if X_arr.ndim != 2 or y_arr.ndim != 1:
        raise ValueError("X phải là mảng 2 chiều (n, d) và y phải là mảng 1 chiều (n,).")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Số mẫu của X và y phải bằng nhau.")
    if X_arr.shape[0] < 2:
        raise ValueError("Cần ít nhất 2 mẫu dữ liệu để thực hiện phép chia.")
    if X_arr.shape[1] < 1:
        raise ValueError("X phải có ít nhất 1 đặc trưng.")
    if criterion not in ("gini", "entropy"):
        raise ValueError("criterion chỉ hỗ trợ 'gini' hoặc 'entropy'.")
    if min_samples_leaf < 1:
        raise ValueError("min_samples_leaf phải là số nguyên dương (>= 1).")

    n_samples, n_features = X_arr.shape
    parent_imp = _impurity(y_arr, criterion)
    best_gain = 0.0
    best_feature: int | None = None
    best_threshold: float | None = None

    for j in range(n_features):
        unique_vals = np.unique(X_arr[:, j])
        if unique_vals.size < 2:
            continue
        thresholds = 0.5 * (unique_vals[:-1] + unique_vals[1:])
        for t in thresholds:
            left_mask = X_arr[:, j] <= t
            n_left = int(np.sum(left_mask))
            n_right = n_samples - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue

            imp_left = _impurity(y_arr[left_mask], criterion)
            imp_right = _impurity(y_arr[~left_mask], criterion)
            weighted_imp = (n_left / n_samples) * imp_left + (n_right / n_samples) * imp_right
            gain = parent_imp - weighted_imp

            if gain > best_gain + 1e-12:
                best_gain = float(gain)
                best_feature = j
                best_threshold = float(t)

    return best_feature, best_threshold, best_gain


if __name__ == "__main__":
    X_sample = np.array([
        [2.0, 5.0],
        [3.0, 8.5],
        [4.0, 4.0],
        [5.0, 7.5],
        [6.0, 5.0],
        [7.0, 4.5],
        [8.0, 8.0],
        [9.0, 6.0],
    ])
    y_sample = np.array([0, 1, 0, 0, 0, 1, 1, 1])

    f_g, t_g, g_g = find_best_split(X_sample, y_sample, criterion="gini")
    f_e, t_e, g_e = find_best_split(X_sample, y_sample, criterion="entropy")
    print(f"Gini: feature={f_g}, threshold={t_g:.2f}, gain={g_g:.4f}")
    print(f"Entropy: feature={f_e}, threshold={t_e:.2f}, gain={g_e:.4f}")
