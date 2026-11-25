"""Lời giải bài tập DL-06: Cài đặt lan truyền xuôi MLP 2 tầng kèm bộ đệm và kiểm tra shape."""

from __future__ import annotations

import numpy as np


def mlp_forward_with_cache(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Tính lan truyền xuôi qua mạng MLP 2 tầng (Linear -> ReLU -> Linear) và trả về cache.

    Tham số:
        X: Ma trận đầu vào shape (N, d_in).
        W1: Ma trận trọng số tầng 1 shape (h, d_in).
        b1: Vector bias tầng 1 shape (h,).
        W2: Ma trận trọng số tầng 2 shape (K, h).
        b2: Vector bias tầng 2 shape (K,).
    """
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X phải là ma trận 2D không rỗng có shape (N, d_in).")
    if W1.ndim != 2 or W1.shape[0] == 0 or W1.shape[1] != X.shape[1]:
        raise ValueError("W1 phải có shape (h, d_in) với h >= 1 và khớp số cột của X.")
    if b1.ndim != 1 or b1.shape[0] != W1.shape[0]:
        raise ValueError("b1 phải là vector 1D có độ dài bằng số hàng h của W1.")
    if W2.ndim != 2 or W2.shape[0] == 0 or W2.shape[1] != W1.shape[0]:
        raise ValueError("W2 phải có shape (K, h) với K >= 1 và khớp số chiều ẩn h.")
    if b2.ndim != 1 or b2.shape[0] != W2.shape[0]:
        raise ValueError("b2 phải là vector 1D có độ dài bằng số lớp K của W2.")

    # Tầng ẩn 1: biến đổi tuyến tính theo quy ước hàng X @ W1.T + b1 rồi qua ReLU
    Z1 = X @ W1.T + b1
    A1 = np.maximum(0.0, Z1)

    # Tầng đầu ra tạo logits thô Z2
    logits = A1 @ W2.T + b2

    # Tính xác suất Softmax ổn định số học bằng cách trừ max theo hàng (LogSumExp)
    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    exp_shifted = np.exp(shifted)
    probs = exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)

    cache = {"X": X, "Z1": Z1, "A1": A1, "logits": logits}
    return logits, probs, cache


if __name__ == "__main__":
    X_sample = np.array([[1.0, 2.0], [2.0, -1.0]], dtype=np.float64)
    W1_sample = np.array([[0.5, -0.5], [1.0, 0.5]], dtype=np.float64)
    b1_sample = np.array([0.0, -0.5], dtype=np.float64)
    W2_sample = np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float64)
    b2_sample = np.array([0.0, 0.5], dtype=np.float64)

    logits, probs, cache = mlp_forward_with_cache(
        X_sample, W1_sample, b1_sample, W2_sample, b2_sample
    )
    print("Logits:", np.round(logits, 4).tolist())
    print("Probs:", np.round(probs, 4).tolist())
    print("Cache keys:", sorted(cache.keys()))
