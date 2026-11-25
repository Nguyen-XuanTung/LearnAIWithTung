"""Lời giải bài tập DL-19: Cài đặt Multi-Head Self-Attention bằng NumPy thuần."""

from __future__ import annotations

import numpy as np


def _stable_softmax(x: np.ndarray) -> np.ndarray:
    """Tính softmax ổn định số học dọc theo trục cuối cùng."""
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def multi_head_self_attention_numpy(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    num_heads: int,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Thực hiện Multi-Head Self-Attention trên mảng x kích thước (N, T, d_model).

    Quy ước ma trận trọng số theo nn.Linear: phép chiếu là X @ W^T (không cộng bias).
    Trả về (output, attn_weights) với kích thước (N, T, d_model) và (N, num_heads, T, T),
    làm tròn 6 chữ số thập phân.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    wq_arr = np.asarray(w_q, dtype=np.float64)
    wk_arr = np.asarray(w_k, dtype=np.float64)
    wv_arr = np.asarray(w_v, dtype=np.float64)
    wo_arr = np.asarray(w_o, dtype=np.float64)

    if x_arr.ndim != 3 or x_arr.shape[0] < 1 or x_arr.shape[1] < 1 or x_arr.shape[2] < 1:
        raise ValueError("Đầu vào x phải là mảng 3 chiều (N, T, d_model) với N >= 1, T >= 1, d_model >= 1.")
    batch_size, seq_len, d_model = x_arr.shape

    if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads <= 0 or d_model % num_heads != 0:
        raise ValueError(f"num_heads phải là số nguyên dương và là ước của d_model ({d_model}).")
    head_dim = d_model // num_heads

    for name, mat in (("w_q", wq_arr), ("w_k", wk_arr), ("w_v", wv_arr), ("w_o", wo_arr)):
        if mat.shape != (d_model, d_model):
            raise ValueError(f"Ma trận {name} phải có kích thước ({d_model}, {d_model}).")

    # 1. Chiếu tuyến tính Q, K, V theo quy ước X @ W^T: (N, T, d_model)
    q_proj = x_arr @ wq_arr.T
    k_proj = x_arr @ wk_arr.T
    v_proj = x_arr @ wv_arr.T

    # 2. Tách thành num_heads không gian con: (N, T, h, d_k) -> (N, h, T, d_k)
    q = q_proj.reshape(batch_size, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    k = k_proj.reshape(batch_size, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    v = v_proj.reshape(batch_size, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)

    # 3. Tính điểm tương đồng đã co giãn bởi sqrt(d_k): (N, h, T, T)
    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(float(head_dim))

    if causal:
        # Tam giác trên nghiêm ngặt (k > q) nhận -inf để token hiện tại không nhìn thấy tương lai
        causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(causal_mask[None, None, :, :], -np.inf, scores)

    attn_weights = _stable_softmax(scores)

    # 4. Tổng có trọng số và ghép các head lại: (N, h, T, d_k) -> (N, T, d_model)
    context = np.matmul(attn_weights, v)
    concat = context.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, d_model)
    output = concat @ wo_arr.T

    return np.round(output, 6), np.round(attn_weights, 6)


if __name__ == "__main__":
    x_sample = np.array([[[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 2.0, 0.0]]], dtype=np.float64)
    eye4 = np.eye(4, dtype=np.float64)
    out, weights = multi_head_self_attention_numpy(
        x_sample, eye4, eye4, eye4, eye4, num_heads=2, causal=True
    )
    print("output =", out.tolist())
    print("head0_token1 =", weights[0, 0, 1].tolist())
    print("head1_token1 =", weights[0, 1, 1].tolist())
