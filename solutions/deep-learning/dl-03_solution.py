"""Lời giải bài tập DL-03: Lan truyền xuôi MLP 1 lớp ẩn hỗ trợ đầu vào (N, d) và (N, C, H, W)."""

from __future__ import annotations

import numpy as np


def mlp_forward_and_count(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Tính đầu ra lan truyền xuôi của MLP (ReLU ở lớp ẩn) và đếm tổng số tham số.

    Hỗ trợ X có shape (N, d) hoặc batch ảnh 4D có shape (N, C, H, W).
    """
    if X.ndim == 2:
        X_flat = X.astype(np.float64)
    elif X.ndim == 4:
        if min(X.shape) <= 0:
            raise ValueError("Các chiều của batch ảnh (N, C, H, W) phải dương.")
        X_flat = X.reshape(X.shape[0], -1).astype(np.float64)
    else:
        raise ValueError("X phải có 2 chiều (N, d) hoặc 4 chiều (N, C, H, W).")

    if X_flat.shape[0] == 0 or X_flat.shape[1] == 0:
        raise ValueError("X không được rỗng.")

    d = X_flat.shape[1]
    if W1.ndim != 2 or W1.shape[0] != d:
        raise ValueError("W1 phải có shape (d, h) khớp với số đặc trưng sau làm phẳng.")
    h = W1.shape[1]
    if h == 0:
        raise ValueError("Số neuron lớp ẩn h phải lớn hơn 0.")
    if b1.ndim != 1 or b1.shape[0] != h:
        raise ValueError("b1 phải là vector 1D có shape (h,).")
    if W2.ndim != 2 or W2.shape[0] != h or W2.shape[1] == 0:
        raise ValueError("W2 phải có shape (h, K) với K > 0.")
    k = W2.shape[1]
    if b2.ndim != 1 or b2.shape[0] != k:
        raise ValueError("b2 phải là vector 1D có shape (K,).")

    # Lớp ẩn với hàm kích hoạt ReLU
    hidden = np.maximum(0.0, X_flat @ W1 + b1)
    # Lớp đầu ra tuyến tính (logits)
    logits = np.round(hidden @ W2 + b2, 6)
    total_params = int(W1.size + b1.size + W2.size + b2.size)
    return logits, total_params


if __name__ == "__main__":
    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    W1_xor = np.array([[1.0, 1.0], [1.0, 1.0]])
    b1_xor = np.array([0.0, -1.0])
    W2_xor = np.array([[1.0], [-2.0]])
    b2_xor = np.array([0.0])

    out_xor, params_xor = mlp_forward_and_count(X_xor, W1_xor, b1_xor, W2_xor, b2_xor)
    print("XOR output:", out_xor.ravel().tolist(), "params:", params_xor)

    X_img = np.ones((2, 1, 2, 2), dtype=np.float32)
    W1_img = np.full((4, 3), 0.5)
    b1_img = np.zeros(3)
    W2_img = np.ones((3, 2))
    b2_img = np.array([0.1, -0.1])

    out_img, params_img = mlp_forward_and_count(X_img, W1_img, b1_img, W2_img, b2_img)
    print("Image batch output shape:", out_img.shape, "params:", params_img)
