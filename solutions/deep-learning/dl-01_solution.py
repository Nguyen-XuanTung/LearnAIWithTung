"""Lời giải bài tập DL-01: Lan truyền xuôi qua lớp biểu diễn ẩn và chuẩn hóa Tensor đầu vào."""

from __future__ import annotations

import numpy as np


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Tính hàm Sigmoid ổn định số học theo từng nhánh dấu để tránh tràn số."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def forward_representation_batch(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính biểu diễn ẩn ReLU và xác suất dự đoán cho một mini-batch (N, d_in)."""
    X_arr = np.asarray(X, dtype=np.float64)
    W1_arr = np.asarray(W1, dtype=np.float64)
    b1_arr = np.asarray(b1, dtype=np.float64)
    W2_arr = np.asarray(W2, dtype=np.float64)
    b2_arr = np.asarray(b2, dtype=np.float64)

    if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] < 1:
        raise ValueError("X phải là mảng 2 chiều (N, d_in) với N >= 1 và d_in >= 1.")
    if W1_arr.ndim != 2 or W1_arr.shape[0] < 1 or W1_arr.shape[1] != X_arr.shape[1]:
        raise ValueError("W1 phải có shape (d_hidden, d_in) khớp với số cột của X.")
    d_hidden = W1_arr.shape[0]
    if b1_arr.shape != (d_hidden,):
        raise ValueError("b1 phải có shape (d_hidden,).")
    if W2_arr.shape != (1, d_hidden):
        raise ValueError("W2 phải có shape (1, d_hidden).")
    if b2_arr.shape != (1,):
        raise ValueError("b2 phải có shape (1,).")

    # Dùng quy ước trọng số hàng (d_out, d_in) giống nn.Linear của PyTorch: Z = X @ W^T + b
    hidden = np.maximum(0.0, X_arr @ W1_arr.T + b1_arr)
    logits = hidden @ W2_arr.T + b2_arr
    probs = _stable_sigmoid(logits)
    return hidden, probs


def standardize_tensor_batch(
    arr: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, tuple[int, ...], float]:
    """Chuẩn hóa mảng đầu vào theo quy ước Tensor Deep Learning và trả về (tensor, shape, mean)."""
    raw = np.asarray(arr)
    if mode == "tabular":
        if raw.ndim != 2 or min(raw.shape) < 1:
            raise ValueError("Chế độ 'tabular' yêu cầu mảng 2 chiều (N, d) khác rỗng.")
        tensor = raw.astype(np.float32)
    elif mode == "image":
        if raw.ndim != 4 or min(raw.shape) < 1 or raw.shape[3] not in (1, 3):
            raise ValueError("Chế độ 'image' yêu cầu mảng 4 chiều (N, H, W, C) với C bằng 1 hoặc 3.")
        # Đổi trục từ (N, H, W, C) sang chuẩn channel-first (N, C, H, W) của PyTorch
        tensor = np.transpose(raw, (0, 3, 1, 2)).astype(np.float32)
        if np.issubdtype(raw.dtype, np.integer):
            tensor = tensor / 255.0
    elif mode == "sequence":
        if raw.ndim != 3 or min(raw.shape) < 1:
            raise ValueError("Chế độ 'sequence' yêu cầu mảng 3 chiều (N, T, d_model) khác rỗng.")
        tensor = raw.astype(np.float32)
    else:
        raise ValueError("mode phải là một trong ba giá trị: 'tabular', 'image', 'sequence'.")

    return tensor, tuple(int(dim) for dim in tensor.shape), float(np.mean(tensor))


if __name__ == "__main__":
    X_hand = np.array([[-2.0], [0.0], [2.0]])
    W1_hand = np.array([[1.0], [-1.0]])
    b1_hand = np.array([-1.0, -1.0])
    W2_hand = np.array([[4.0, 4.0]])
    b2_hand = np.array([-2.0])

    H_out, probs_out = forward_representation_batch(X_hand, W1_hand, b1_hand, W2_hand, b2_hand)
    print("Hidden H:", H_out.tolist())
    print("Probs:", [round(float(v), 4) for v in probs_out.ravel()])

    img_hwc = np.full((2, 4, 4, 3), 255, dtype=np.uint8)
    _, img_shape, img_mean = standardize_tensor_batch(img_hwc, mode="image")
    seq_arr = np.ones((2, 5, 8), dtype=np.float64)
    _, seq_shape, seq_mean = standardize_tensor_batch(seq_arr, mode="sequence")
    print(f"Image NCHW shape={img_shape}, mean={img_mean:.4f}")
    print(f"Sequence shape={seq_shape}, mean={seq_mean:.4f}")
