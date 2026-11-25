"""Lời giải bài tập ML-01: Đánh giá hàm mất mát MSE của mô hình tuyến tính."""

from __future__ import annotations

import numpy as np


def evaluate_linear_candidate(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
) -> float:
    """Tính MSE của dự đoán tuyến tính y_hat = X @ w + b và kiểm tra khớp kích thước."""
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X phải là ma trận 2D không rỗng có shape (n, d).")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y phải là vector 1D có độ dài bằng số hàng của X.")
    if w.ndim != 1 or w.shape[0] != X.shape[1]:
        raise ValueError("w phải là vector 1D có độ dài bằng số cột đặc trưng d của X.")

    y_hat = X @ w + b
    mse = float(np.mean((y - y_hat) ** 2))
    return round(mse, 6)


if __name__ == "__main__":
    X_sample = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_sample = np.array([3.0, 4.5, 6.5, 8.0])

    mse_rule = evaluate_linear_candidate(X_sample, y_sample, np.array([1.5]), 1.0)
    mse_learned = evaluate_linear_candidate(X_sample, y_sample, np.array([1.7]), 1.25)

    print("MSE ứng viên 1 (w=[1.5], b=1.0):", mse_rule)
    print("MSE ứng viên 2 (w=[1.7], b=1.25):", mse_learned)
