"""Lời giải bài tập DL-18: Cài đặt Scaled Dot-Product Attention, Padding Mask và Causal Mask bằng NumPy."""

from __future__ import annotations

import numpy as np


def _softmax_stable(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    """Tính Softmax ổn định số học, trả về 0.0 cho các hàng bị che toàn bộ (-inf)."""
    scores_arr = np.asarray(scores, dtype=np.float64)
    all_masked = np.all(np.isneginf(scores_arr), axis=axis, keepdims=True)
    safe_scores = np.where(all_masked, 0.0, scores_arr)
    row_max = np.max(safe_scores, axis=axis, keepdims=True)
    exp_scores = np.exp(safe_scores - row_max)
    exp_sum = np.sum(exp_scores, axis=axis, keepdims=True)
    probs = exp_scores / np.where(exp_sum == 0.0, 1.0, exp_sum)
    return np.where(all_masked, 0.0, probs)


def create_causal_mask(seq_len: int) -> np.ndarray:
    """Trả về causal mask boolean kích thước (seq_len, seq_len): True nếu j <= i."""
    if seq_len <= 0:
        raise ValueError("seq_len phải lớn hơn 0.")
    return np.tril(np.ones((seq_len, seq_len), dtype=bool), k=0)


def create_padding_mask(lengths: np.ndarray, max_len: int) -> np.ndarray:
    """Trả về padding mask boolean kích thước (N, 1, max_len): True là token hợp lệ."""
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    if lengths_arr.ndim != 1 or lengths_arr.size == 0 or max_len <= 0:
        raise ValueError("lengths phải là mảng 1 chiều khác rỗng và max_len phải > 0.")
    if np.any(lengths_arr < 0) or np.any(lengths_arr > max_len):
        raise ValueError("Mỗi phần tử trong lengths phải nằm trong [0, max_len].")
    positions = np.arange(max_len)[None, :]
    valid = positions < lengths_arr[:, None]
    return valid[:, None, :]


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính Scaled Dot-Product Attention cho đầu vào (T, d) hoặc (N, T, d)."""
    q_arr = np.asarray(Q, dtype=np.float64)
    k_arr = np.asarray(K, dtype=np.float64)
    v_arr = np.asarray(V, dtype=np.float64)

    if q_arr.ndim not in (2, 3) or k_arr.ndim != q_arr.ndim or v_arr.ndim != q_arr.ndim:
        raise ValueError("Q, K, V phải cùng có 2 chiều (T, d) hoặc 3 chiều (N, T, d).")
    if q_arr.shape[-1] != k_arr.shape[-1]:
        raise ValueError("Chiều d_k của Q và K phải bằng nhau.")
    if k_arr.shape[-2] != v_arr.shape[-2]:
        raise ValueError("Số lượng token T_k của K và V phải bằng nhau.")
    if q_arr.ndim == 3 and not (q_arr.shape[0] == k_arr.shape[0] == v_arr.shape[0]):
        raise ValueError("Batch size N của Q, K, V phải khớp nhau.")
    if q_arr.shape[-1] == 0 or q_arr.shape[-2] == 0 or k_arr.shape[-2] == 0:
        raise ValueError("Kích thước các trục của Q, K, V phải lớn hơn 0.")

    d_k = q_arr.shape[-1]
    scores = np.matmul(q_arr, np.swapaxes(k_arr, -1, -2)) / np.sqrt(float(d_k))

    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.dtype == bool:
            scores = np.where(mask_arr, scores, -np.inf)
        else:
            scores = scores + mask_arr.astype(np.float64)

    attn_weights = _softmax_stable(scores, axis=-1)
    output = np.matmul(attn_weights, v_arr)
    return output, attn_weights


if __name__ == "__main__":
    Q_sample = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 2.0]])
    K_sample = np.array([[2.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 2.0, 0.0]])
    V_sample = np.array([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]])

    causal = create_causal_mask(3)
    out, weights = scaled_dot_product_attention(Q_sample, K_sample, V_sample, mask=causal)
    pad_m = create_padding_mask(np.array([2, 3]), max_len=3)
    print("weights_shape:", weights.shape)
    print("weights_row1:", np.round(weights[1], 4).tolist())
    print("output_row1:", np.round(out[1], 4).tolist())
    print("pad_mask_shape:", pad_m.shape)
    print("pad_mask_row0:", pad_m[0, 0].tolist())
