"""Lời giải bài tập NLP-10: Cài đặt Masked Self-Attention (BERT/GPT) và hàm mất mát MLM/CLM."""

from __future__ import annotations

import numpy as np


def masked_self_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    pad_mask: np.ndarray,
    is_causal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính Scaled Dot-Product Self-Attention có hỗ trợ padding mask và causal mask.

    Args:
        q, k, v: Mảng NumPy kích thước (T, d_k).
        pad_mask: Mảng boolean kích thước (T,), True tại vị trí [PAD].
        is_causal: False cho BERT (2 chiều), True cho GPT (che tương lai j > i).

    Returns:
        weights: Ma trận trọng số chú ý (T, T).
        output: Ma trận đầu ra (T, d_k).
    """
    if q.ndim != 2 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k, v phải là mảng 2D có cùng kích thước (T, d_k).")
    seq_len, d_k = q.shape
    if pad_mask.shape != (seq_len,):
        raise ValueError("pad_mask phải có kích thước (T,).")

    scores = (q @ k.T) / np.sqrt(float(d_k))
    blocked = np.broadcast_to(pad_mask.astype(bool)[None, :], (seq_len, seq_len)).copy()
    if is_causal:
        future_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        blocked = blocked | future_mask

    masked_scores = np.where(blocked, -np.inf, scores)
    row_max = np.max(masked_scores, axis=-1, keepdims=True)
    # Tránh NaN nếu một hàng bị che toàn bộ cột
    safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
    exp_scores = np.where(blocked, 0.0, np.exp(masked_scores - safe_max))
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    weights = np.where(denom > 0.0, exp_scores / np.maximum(denom, 1e-12), 0.0)
    output = weights @ v
    return weights, output


def compute_lm_loss(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
) -> tuple[float, float]:
    """Tính Cross-Entropy trung bình trên các vị trí hợp lệ (targets != ignore_index) và Perplexity."""
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits phải có dạng (T, V) và targets có dạng (T,).")

    valid_idx = np.where(targets != ignore_index)[0]
    if len(valid_idx) == 0:
        return 0.0, 1.0

    valid_logits = logits[valid_idx]
    valid_targets = targets[valid_idx]
    shifted = valid_logits - np.max(valid_logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    losses = -log_probs[np.arange(len(valid_targets)), valid_targets]
    mean_loss = float(np.mean(losses))
    perplexity = float(np.exp(mean_loss))
    return mean_loss, perplexity


if __name__ == "__main__":
    qkv = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 2.0, 2.0, 0.0],
            [5.0, 5.0, 5.0, 5.0],
        ],
        dtype=np.float64,
    )
    pad_mask = np.array([False, False, False, True])

    w_bert, o_bert = masked_self_attention(qkv, qkv, qkv, pad_mask, is_causal=False)
    w_gpt, o_gpt = masked_self_attention(qkv, qkv, qkv, pad_mask, is_causal=True)
    print("BERT weights[1]:", np.round(w_bert[1], 4).tolist())
    print("GPT  weights[1]:", np.round(w_gpt[1], 4).tolist())
    print("BERT output[1] :", np.round(o_bert[1], 4).tolist())
    print("GPT  output[1] :", np.round(o_gpt[1], 4).tolist())

    mlm_logits = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 2.0, 0.0],
            [5.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    mlm_targets = np.array([-100, -100, 2, -100])
    loss_mlm, ppl_mlm = compute_lm_loss(mlm_logits, mlm_targets)
    print(f"MLM loss={loss_mlm:.4f}, ppl={ppl_mlm:.4f}")
