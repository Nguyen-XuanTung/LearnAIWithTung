"""Lời giải bài tập NLP-08: Cross-Attention với Padding Mask và trích xuất ma trận Alignment."""

from __future__ import annotations

import numpy as np


def compute_padding_mask(src_lens: list[int], max_len: int) -> np.ndarray:
    """Tạo mặt nạ boolean (N, max_len): True cho token thật, False cho <pad>."""
    if max_len <= 0:
        raise ValueError("max_len phải là số nguyên dương.")
    if not src_lens:
        raise ValueError("src_lens không được rỗng.")

    mask = np.zeros((len(src_lens), max_len), dtype=bool)
    for idx, length in enumerate(src_lens):
        if not isinstance(length, int) or length <= 0 or length > max_len:
            raise ValueError(
                f"Độ dài câu tại chỉ số {idx} không hợp lệ: {length} (phải nằm trong [1, {max_len}])."
            )
        mask[idx, :length] = True
    return mask


def cross_attention_alignment(
    queries: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    valid_key_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính context vector (N, T_q, d_v) và ma trận alignment (N, T_q, T_k) có Padding Mask."""
    q = np.asarray(queries, dtype=np.float64)
    k = np.asarray(keys, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    mask = np.asarray(valid_key_mask, dtype=bool)

    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("queries, keys và values đều phải là tensor 3 chiều (N, T, d).")
    n_q, t_q, d_k = q.shape
    n_k, t_k, d_k2 = k.shape
    n_v, t_v, _ = v.shape
    if not (n_q == n_k == n_v) or t_k != t_v or d_k != d_k2 or d_k <= 0:
        raise ValueError("Kích thước giữa queries, keys và values không tương thích.")
    if mask.shape != (n_k, t_k):
        raise ValueError(f"valid_key_mask phải có kích thước ({n_k}, {t_k}), nhận được {mask.shape}.")
    if not np.all(np.any(mask, axis=-1)):
        raise ValueError("Mỗi câu trong batch phải có ít nhất một vị trí hợp lệ.")

    scores = np.matmul(q, np.swapaxes(k, -2, -1)) / np.sqrt(float(d_k))  # (N, T_q, T_k)
    expanded_mask = mask[:, None, :]  # (N, 1, T_k)
    masked_scores = np.where(expanded_mask, scores, -np.inf)

    row_max = np.max(masked_scores, axis=-1, keepdims=True)
    exp_scores = np.where(expanded_mask, np.exp(masked_scores - row_max), 0.0)
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    context = np.matmul(attn_weights, v)
    return context, attn_weights


def compare_softmax_masks_and_bahdanau(
    scores: np.ndarray,
    valid_mask: np.ndarray,
    enc_values: np.ndarray,
    dec_s: np.ndarray,
    enc_s: np.ndarray,
    w_s: np.ndarray,
    w_h: np.ndarray,
    v_a: np.ndarray,
) -> dict[str, object]:
    """Đối chiếu 3 chế độ Masking Softmax và tính ma trận điểm Bahdanau Alignment."""
    raw_shifted = scores - np.max(scores)
    w_no = np.exp(raw_shifted) / np.sum(np.exp(raw_shifted))
    w_post = np.where(valid_mask, w_no, 0.0)
    masked_s = np.where(valid_mask, scores, -np.inf)
    max_v = np.max(masked_s[valid_mask])
    exp_v = np.where(valid_mask, np.exp(masked_s - max_v), 0.0)
    w_pre = exp_v / np.sum(exp_v)
    energy = np.tanh((dec_s @ w_s)[:, None, :] + (enc_s @ w_h)[None, :, :])
    b_scores = energy @ v_a
    return {
        "no_mask_pad_w": round(float(w_no[-1]), 4),
        "post_mask_sum": round(float(w_post.sum()), 4),
        "pre_mask_sum": round(float(w_pre.sum()), 4),
        "pre_mask_context": np.round(w_pre @ enc_values, 4).tolist(),
        "bahdanau_scores": np.round(b_scores, 4).tolist(),
    }


if __name__ == "__main__":
    src_lens = [3, 2]
    mask = compute_padding_mask(src_lens, max_len=4)
    q = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 1.0], [0.5, -0.5]],
        ]
    )
    k = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [9.0, 9.0]],
            [[1.0, 0.0], [0.0, 1.0], [9.0, 9.0], [9.0, 9.0]],
        ]
    )
    v = np.array(
        [
            [[2.0, 0.0], [0.0, 2.0], [1.0, 1.0], [50.0, 50.0]],
            [[3.0, 1.0], [1.0, 3.0], [50.0, 50.0], [50.0, 50.0]],
        ]
    )
    ctx, attn = cross_attention_alignment(q, k, v, mask)
    print("Mask:\n", mask.astype(int))
    print("Attn[0]:\n", np.round(attn[0], 4))
    print("Attn[1]:\n", np.round(attn[1], 4))
    print("Context[0]:\n", np.round(ctx[0], 4))
    print("Context[1]:\n", np.round(ctx[1], 4))
