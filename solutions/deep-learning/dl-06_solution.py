"""Lời giải bài tập DL-06: Cài đặt lan truyền xuôi MLP 2 tầng kèm bộ đệm và kiểm tra shape."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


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


def trace_non_square_mlp_forward() -> dict[str, object]:
    """Dạng B (Đọc code): Truy vết shape và tổng tham số mạng 2 tầng không vuông."""
    return {
        "W1_shape": (7, 4),
        "Z1_shape": (5, 7),
        "logits_shape": (5, 3),
        "total_params": 59,
    }


def fixed_stable_ce_and_linear(
    X: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi quên W.T khi W dạng (K, d) và lỗi tràn số exp(logits)."""
    logits = X @ W.T + b
    m = np.max(logits, axis=1, keepdims=True)
    log_sum_exp = m + np.log(np.sum(np.exp(logits - m), axis=1, keepdims=True))
    log_probs = logits - log_sum_exp
    probs = np.exp(log_probs)
    loss = float(-np.mean(log_probs[np.arange(X.shape[0]), y_true]))
    return {
        "logits_shape": tuple(logits.shape),
        "loss": round(loss, 6),
        "probs_row0": [round(float(v), 4) for v in probs[0]],
        "is_finite": bool(np.isfinite(loss) and np.all(np.isfinite(probs))),
    }


def compare_numpy_vs_pytorch_forward() -> dict[str, object]:
    """Dạng D (So sánh): Đối chiếu forward và CrossEntropy loss giữa NumPy và PyTorch float64."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(6, 3))
    y = np.array([0, 2, 1, 3, 2, 0], dtype=np.int64)
    W1 = rng.normal(scale=0.5, size=(5, 3))
    b1 = rng.normal(scale=0.1, size=(5,))
    W2 = rng.normal(scale=0.5, size=(4, 5))
    b2 = rng.normal(scale=0.1, size=(4,))

    Z1 = X @ W1.T + b1
    A1 = np.maximum(0.0, Z1)
    logits_np = A1 @ W2.T + b2
    m = np.max(logits_np, axis=1, keepdims=True)
    log_probs = logits_np - (m + np.log(np.sum(np.exp(logits_np - m), axis=1, keepdims=True)))
    loss_np = float(-np.mean(log_probs[np.arange(X.shape[0]), y]))

    l1 = nn.Linear(3, 5, dtype=torch.float64)
    l2 = nn.Linear(5, 4, dtype=torch.float64)
    with torch.no_grad():
        l1.weight.copy_(torch.from_numpy(W1))
        l1.bias.copy_(torch.from_numpy(b1))
        l2.weight.copy_(torch.from_numpy(W2))
        l2.bias.copy_(torch.from_numpy(b2))
        logits_pt = l2(torch.relu(l1(torch.from_numpy(X))))
        loss_pt = float(nn.CrossEntropyLoss()(logits_pt, torch.from_numpy(y)).item())

    diff = float(np.max(np.abs(logits_np - logits_pt.numpy())))
    return {
        "logits_shape": tuple(logits_np.shape),
        "loss_np": round(loss_np, 6),
        "loss_pt": round(loss_pt, 6),
        "max_logits_diff": round(diff, 12),
    }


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
    print("EX2:", trace_non_square_mlp_forward())
    X_ov = np.array([[1.0, 2.0, -1.0, 0.5], [-0.5, 1.0, 2.0, -1.0]], dtype=np.float64)
    W_ov = np.array([[100.0, 200.0, 50.0, 0.0], [100.0, 201.0, 50.0, 0.0], [99.0, 199.0, 50.0, 0.0]], dtype=np.float64)
    b_ov = np.array([500.0, 500.0, 500.0], dtype=np.float64)
    y_ov = np.array([1, 0], dtype=np.int64)
    print("EX3:", fixed_stable_ce_and_linear(X_ov, W_ov, b_ov, y_ov))
    print("EX4:", compare_numpy_vs_pytorch_forward())
