"""Lời giải bài tập DL-05: Cài đặt Cross-Entropy và BCEWithLogitsLoss ổn định số học bằng NumPy."""

from __future__ import annotations

import numpy as np


def cross_entropy_logits(
    logits: np.ndarray,
    targets: np.ndarray,
    label_smoothing: float = 0.0,
) -> float:
    """Tính trung bình Cross-Entropy Loss từ raw logits (N, C) bằng thủ thuật LogSumExp."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)

    if z.ndim != 2 or y.ndim != 1:
        raise ValueError("logits phải là mảng 2D (N, C) và targets phải là mảng 1D (N,).")
    if z.shape[0] == 0 or z.shape[0] != y.shape[0]:
        raise ValueError("Số mẫu của logits và targets phải khớp nhau và lớn hơn 0.")
    n_samples, n_classes = z.shape
    if n_classes < 2:
        raise ValueError("Số lớp C phải >= 2.")
    if np.any((y < 0) | (y >= n_classes)):
        raise ValueError("Nhãn targets phải là số nguyên trong đoạn [0, C - 1].")
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError("label_smoothing phải thuộc khoảng [0.0, 1.0).")

    # Dịch chuyển theo giá trị lớn nhất mỗi hàng để exp(z - m) luôn <= 1.0, tránh tràn số
    m = np.max(z, axis=1, keepdims=True)
    log_sum_exp = m + np.log(np.sum(np.exp(z - m), axis=1, keepdims=True))
    log_probs = z - log_sum_exp

    if label_smoothing == 0.0:
        return float(-np.mean(log_probs[np.arange(n_samples), y]))

    smooth_targets = np.full_like(log_probs, label_smoothing / n_classes)
    smooth_targets[np.arange(n_samples), y] += 1.0 - label_smoothing
    return float(-np.mean(np.sum(smooth_targets * log_probs, axis=1)))


def bce_with_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    """Tính trung bình Binary Cross-Entropy trực tiếp từ raw logits ổn định số học."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)

    if z.size == 0 or z.shape != y.shape:
        raise ValueError("logits và targets phải khác rỗng và có cùng kích thước.")
    if np.any((y < 0.0) | (y > 1.0)):
        raise ValueError("targets cho bài toán nhị phân phải nằm trong [0.0, 1.0].")

    loss = np.maximum(z, 0.0) - y * z + np.log1p(np.exp(-np.abs(z)))
    return float(np.mean(loss))


if __name__ == "__main__":
    logits_ce = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 1.0]])
    targets_ce = np.array([0, 2])
    logits_ext = np.array([[1000.0, 999.0, 998.0], [-1000.0, -1001.0, -999.0]])
    logits_bce = np.array([5.0, -4.0, 0.0])
    targets_bce = np.array([1.0, 0.0, 1.0])

    print("ce:", round(cross_entropy_logits(logits_ce, targets_ce), 6))
    print("ce_smooth:", round(cross_entropy_logits(logits_ce, targets_ce, label_smoothing=0.1), 6))
    print("ce_extreme:", round(cross_entropy_logits(logits_ext, targets_ce), 6))
    print("bce:", round(bce_with_logits(logits_bce, targets_bce), 6))
