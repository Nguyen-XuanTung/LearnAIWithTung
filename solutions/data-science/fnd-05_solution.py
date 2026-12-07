"""Lời giải bài tập FND-05: Tính gradient bằng sai phân trung tâm."""

from __future__ import annotations

from typing import Callable

import numpy as np


def numerical_gradient(
    fn: Callable[[np.ndarray], float], theta: np.ndarray, h: float = 1e-5
) -> np.ndarray:
    """Tính vector gradient xấp xỉ của hàm vô hướng fn tại điểm theta."""
    arr = np.asarray(theta, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Tham số theta phải là mảng 1 chiều khác rỗng.")
    if h <= 0.0:
        raise ValueError("Bước sai phân h phải lớn hơn 0.")

    grad = np.zeros_like(arr, dtype=np.float64)
    for idx in range(arr.size):
        step = np.zeros_like(arr, dtype=np.float64)
        step[idx] = h
        grad[idx] = (fn(arr + step) - fn(arr - step)) / (2.0 * h)
    return grad


if __name__ == "__main__":
    sample_theta = np.array([1.0, -2.0, 3.0])

    def sample_fn(v: np.ndarray) -> float:
        return float(np.sum(v ** 2) + 2.0 * v[0] - 4.0 * v[1])

    print("Theta:", sample_theta.tolist())
    print("Numerical gradient:", np.round(numerical_gradient(sample_fn, sample_theta), 6))
