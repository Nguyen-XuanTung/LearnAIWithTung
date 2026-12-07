"""Lời giải tham khảo DL-18 (4 dạng bài tập): Cơ chế Attention với PyTorch."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def analyze_attention_mechanics() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích Scaled Dot-Product Attention và hai loại mask."""
    return {
        "scale_divisor": "sqrt(d_k)",
        "softmax_dim": -1,
        "causal_keeps": "j <= i",
        "sdpa_bool_mask_true_means": "attend (allow)",
    }


def compute_sdpa_with_weights(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    is_causal: bool = False,
    valid_key_mask: torch.Tensor | None = None,
) -> dict[str, object]:
    """Dạng B (Chỉnh sửa code): Tính Attention vừa trả weights vừa đối chiếu F.scaled_dot_product_attention."""
    d_k = Q.shape[-1]
    t_q, t_k = Q.shape[-2], K.shape[-2]
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(float(d_k))

    combined_mask = torch.ones((Q.shape[0], t_q, t_k), dtype=torch.bool, device=Q.device)
    if is_causal:
        causal = torch.tril(torch.ones((t_q, t_k), dtype=torch.bool, device=Q.device))
        combined_mask = combined_mask & causal.unsqueeze(0)
    if valid_key_mask is not None:
        combined_mask = combined_mask & valid_key_mask[:, None, :].bool()

    weights = torch.softmax(scores.masked_fill(~combined_mask, float("-inf")), dim=-1)
    manual_out = weights @ V
    pytorch_out = F.scaled_dot_product_attention(Q, K, V, attn_mask=combined_mask)
    max_diff = float(torch.max(torch.abs(manual_out - pytorch_out)).item())
    return {
        "out_shape": tuple(pytorch_out.shape),
        "weights_shape": tuple(weights.shape),
        "row0_sum": round(float(weights[0, 0].sum().item()), 4),
        "last_col_masked_zero": bool(valid_key_mask is not None and torch.allclose(weights[:, :, -1], torch.zeros_like(weights[:, :, -1]))),
        "max_diff_sdpa": round(max_diff, 7),
    }


def fixed_attention_bugs(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, valid_keys: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa 3 lỗi thiếu chia sqrt(d_k), softmax(dim=-2) và mask điền 0 thay vì -inf."""
    d_k = Q.shape[-1]
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(float(d_k))
    mask = valid_keys[:, None, :].expand(-1, Q.shape[1], -1).bool()
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ V
    return {
        "row_sums": [round(float(x), 4) for x in weights[0].sum(dim=-1)],
        "padded_weight": round(float(weights[0, 0, -1].item()), 6),
        "out_shape": tuple(out.shape),
    }


def compare_unscaled_vs_scaled_dot_product(d_k: int = 64) -> dict[str, float]:
    """Dạng D (So sánh): Đo độ bão hòa max attention weight khi bỏ chia sqrt(d_k) ở chiều d_k=64."""
    torch.manual_seed(42)
    Q = torch.randn(16, 10, d_k)
    K = torch.randn(16, 10, d_k)
    dots = Q @ K.transpose(-2, -1)
    w_unscaled = torch.softmax(dots, dim=-1)
    w_scaled = torch.softmax(dots / math.sqrt(float(d_k)), dim=-1)
    return {
        "raw_std": round(float(dots.std().item()), 4),
        "scaled_std": round(float((dots / math.sqrt(float(d_k))).std().item()), 4),
        "unscaled_mean_max_weight": round(float(w_unscaled.max(dim=-1).values.mean().item()), 4),
        "scaled_mean_max_weight": round(float(w_scaled.max(dim=-1).values.mean().item()), 4),
    }


if __name__ == "__main__":
    print("EX1:", analyze_attention_mechanics())
    torch.manual_seed(42)
    Q_t = torch.randn(2, 4, 8)
    K_t = torch.randn(2, 4, 8)
    V_t = torch.randn(2, 4, 6)
    v_mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    print("EX2:", compute_sdpa_with_weights(Q_t, K_t, V_t, is_causal=True, valid_key_mask=v_mask))
    print("EX3:", fixed_attention_bugs(Q_t, K_t, V_t, v_mask))
    print("EX4:", compare_unscaled_vs_scaled_dot_product(d_k=64))
