"""Lời giải bài tập DL-07: Cài đặt lượt xuôi và lan truyền ngược cho MLP 2 lớp."""

from __future__ import annotations

import numpy as np


def two_layer_relu_backward(
    X: np.ndarray,
    y: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    """Tính mất mát MSE (hệ số 1/2N) và gradient của W1, b1, W2, b2 bằng quy tắc dây chuyền."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    W1_arr = np.asarray(W1, dtype=np.float64)
    b1_arr = np.asarray(b1, dtype=np.float64)
    W2_arr = np.asarray(W2, dtype=np.float64)
    b2_arr = np.asarray(b2, dtype=np.float64)

    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("Ma trận X phải là mảng 2 chiều (N, d_in) với N >= 1.")
    if W1_arr.ndim != 2 or W2_arr.ndim != 2:
        raise ValueError("W1 và W2 phải là ma trận 2 chiều.")
    if X_arr.shape[1] != W1_arr.shape[0]:
        raise ValueError("Số cột của X phải khớp số hàng của W1.")
    if W1_arr.shape[1] != W2_arr.shape[0]:
        raise ValueError("Số cột của W1 phải khớp số hàng của W2.")
    if b1_arr.shape != (1, W1_arr.shape[1]) or b2_arr.shape != (1, W2_arr.shape[1]):
        raise ValueError("Kích thước bias b1 hoặc b2 phải có dạng (1, out_features).")
    if y_arr.shape != (X_arr.shape[0], W2_arr.shape[1]):
        raise ValueError("Kích thước y phải bằng (N, d_out).")

    n_samples = X_arr.shape[0]

    # 1. Lượt xuôi (forward pass) và lưu lại Z1, A1 cho lượt ngược
    Z1 = X_arr @ W1_arr + b1_arr
    A1 = np.maximum(0.0, Z1)
    y_hat = A1 @ W2_arr + b2_arr

    residual = y_hat - y_arr
    loss = float(0.5 * np.sum(residual ** 2) / n_samples)

    # 2. Lượt ngược (backward pass) theo quy tắc dây chuyền
    dL_dy_hat = residual / n_samples
    grad_W2 = A1.T @ dL_dy_hat
    grad_b2 = np.sum(dL_dy_hat, axis=0, keepdims=True)
    dL_dA1 = dL_dy_hat @ W2_arr.T

    # Cổng ReLU: đạo hàm bằng 1 tại Z1 > 0 và bằng 0 tại Z1 <= 0
    dL_dZ1 = dL_dA1 * (Z1 > 0.0).astype(np.float64)
    grad_W1 = X_arr.T @ dL_dZ1
    grad_b1 = np.sum(dL_dZ1, axis=0, keepdims=True)

    grads = {
        "W1": np.round(grad_W1, 6),
        "b1": np.round(grad_b1, 6),
        "W2": np.round(grad_W2, 6),
        "b2": np.round(grad_b2, 6),
    }
    return round(loss, 6), grads


if __name__ == "__main__":
    X_sample = np.array([[1.0, 2.0]])
    y_sample = np.array([[1.0]])
    W1_sample = np.array([[0.5, -0.5], [0.5, 0.2]])
    b1_sample = np.array([[0.0, 0.0]])
    W2_sample = np.array([[0.8], [-1.2]])
    b2_sample = np.array([[0.3]])

    loss_val, grad_dict = two_layer_relu_backward(
        X_sample, y_sample, W1_sample, b1_sample, W2_sample, b2_sample
    )
    print(f"Loss = {loss_val}")
    for key, val in grad_dict.items():
        print(f"grad_{key} = {val.tolist()}")
