"""Lời giải bài tập DL-04: Cài đặt các hàm kích hoạt và Softmax ổn định số học."""

from __future__ import annotations

import numpy as np


def activate_and_normalize(
    logits: np.ndarray, kind: str = "relu", negative_slope: float = 0.01
) -> np.ndarray:
    """Áp dụng hàm kích hoạt hoặc Softmax theo trục cuối cho tensor NumPy bất kỳ chiều."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError("Mảng đầu vào logits phải có ít nhất 1 chiều và không được rỗng.")
    if negative_slope < 0.0:
        raise ValueError("Hệ số negative_slope phải không âm.")

    valid_kinds = {"relu", "leaky_relu", "sigmoid", "gelu", "softmax"}
    if kind not in valid_kinds:
        raise ValueError(f"Hàm kích hoạt không hợp lệ: {kind}")

    if kind == "relu":
        out = np.maximum(0.0, arr)
    elif kind == "leaky_relu":
        out = np.where(arr >= 0.0, arr, negative_slope * arr)
    elif kind == "sigmoid":
        pos_mask = arr >= 0.0
        out = np.empty_like(arr, dtype=np.float64)
        out[pos_mask] = 1.0 / (1.0 + np.exp(-arr[pos_mask]))
        exp_neg = np.exp(arr[~pos_mask])
        out[~pos_mask] = exp_neg / (1.0 + exp_neg)
    elif kind == "gelu":
        c = np.sqrt(2.0 / np.pi)
        out = 0.5 * arr * (1.0 + np.tanh(c * (arr + 0.044715 * (arr ** 3))))
    else:
        shifted = arr - np.max(arr, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        out = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

    return np.round(out, 6)


if __name__ == "__main__":
    sample = np.array([[-2.0, -0.8, 0.5], [1000.0, 1001.0, 999.0]])
    print("ReLU:", activate_and_normalize(sample[0], kind="relu").tolist())
    print("LeakyReLU:", activate_and_normalize(sample[0], kind="leaky_relu", negative_slope=0.1).tolist())
    print("GELU:", activate_and_normalize(sample[0], kind="gelu").tolist())
    print("Softmax:", activate_and_normalize(sample, kind="softmax").tolist())
