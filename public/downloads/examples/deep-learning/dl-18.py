"""DL-18: Cơ chế Attention ở mức trực giác với PyTorch (F.scaled_dot_product_attention và Mask)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: qkv_and_sdpa_pytorch | Scaled Dot-Product Attention và F.scaled_dot_product_attention ===
def inspect_qkv_and_sdpa() -> dict:
    """Đối chiếu công thức QKV thủ công với F.scaled_dot_product_attention và vai trò chia sqrt(d_k)."""
    print("=== 1. Scaled Dot-Product Attention: công thức thủ công vs PyTorch 2.x ===")
    Q = torch.tensor([[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 2.0]]], dtype=torch.float32)
    K = torch.tensor([[[2.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 2.0, 0.0]]], dtype=torch.float32)
    V = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]]], dtype=torch.float32)

    d_k = Q.shape[-1]
    scores = (Q @ K.transpose(-2, -1)) / np.sqrt(float(d_k))
    weights = torch.softmax(scores, dim=-1)
    manual_out = weights @ V
    sdpa_out = F.scaled_dot_product_attention(Q, K, V)

    print(f"Shape Q={tuple(Q.shape)}, V={tuple(V.shape)} -> out={tuple(sdpa_out.shape)}, weights={tuple(weights.shape)}")
    print(f"Tính tay khớp F.scaled_dot_product_attention (sai lệch < 1e-6): {torch.allclose(manual_out, sdpa_out, atol=1e-6)}")
    print(f"Điểm số dòng 1 (đã chia sqrt(4) = 2): {[round(float(v), 4) for v in scores[0, 1]]}")
    print(f"Trọng số attention dòng 1: {[round(float(v), 4) for v in weights[0, 1]]} (tổng={weights[0, 1].sum().item():.1f})")
    print(f"Đầu ra dòng 1: {[round(float(v), 4) for v in manual_out[0, 1]]}")
    for i in range(3):
        print(f"  trọng số dòng {i}: {[round(float(v), 2) for v in weights[0, i]]}")

    # Lý do phải chia cho sqrt(d_k) khi d_k lớn (ví dụ d_k=64)
    torch.manual_seed(SEED)
    q_big = torch.randn(32, 8, 64)
    k_big = torch.randn(32, 8, 64)
    raw_dots = q_big @ k_big.transpose(-2, -1)
    scaled_dots = raw_dots / np.sqrt(64.0)
    w_raw = torch.softmax(raw_dots, dim=-1)
    w_scaled = torch.softmax(scaled_dots, dim=-1)
    print(
        f"Khi d_k=64 -> std(raw)={raw_dots.std().item():.2f}, max_attn={w_raw.max(dim=-1).values.mean().item():.4f} | "
        f"std(scaled)={scaled_dots.std().item():.2f}, max_attn={w_scaled.max(dim=-1).values.mean().item():.4f}"
    )
    return {"weights": weights[0].tolist()}


def softmax_saturation_by_dk(d_ks: tuple[int, ...] = (4, 16, 64, 256)) -> dict:
    """Trọng số lớn nhất trung bình của mỗi hàng (8 key) khi không chia và khi chia sqrt(d_k)."""
    print("Trọng số lớn nhất trung bình mỗi hàng, 8 key ngẫu nhiên:")
    raw_max, scaled_max = [], []
    for d_k in d_ks:
        torch.manual_seed(SEED)
        q = torch.randn(32, 8, d_k)
        k = torch.randn(32, 8, d_k)
        dots = q @ k.transpose(-2, -1)
        raw_max.append(torch.softmax(dots, dim=-1).max(dim=-1).values.mean().item())
        scaled_max.append(torch.softmax(dots / np.sqrt(float(d_k)), dim=-1).max(dim=-1).values.mean().item())
        print(f"  d_k={d_k:3d}  không chia {raw_max[-1]:.2f}  có chia {scaled_max[-1]:.2f}")
    return {"d_k": list(d_ks), "raw": raw_max, "scaled": scaled_max}


# === SNIPPET: padding_and_causal_masks | Causal Mask và Padding Mask trong Attention ===
def inspect_causal_and_padding_masks() -> None:
    """Minh họa is_causal=True (che tương lai) và key_padding_mask (che <PAD>)."""
    print("\n=== 2. Causal Mask và Padding Mask với F.scaled_dot_product_attention ===")
    torch.manual_seed(SEED)
    Q = torch.randn(2, 4, 8)
    K = torch.randn(2, 4, 8)
    V = torch.randn(2, 4, 8)

    # A. Causal mask (mô hình tự hồi quy): mỗi vị trí i chỉ nhìn được j <= i
    out_causal = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    causal_bool = torch.tril(torch.ones((4, 4), dtype=torch.bool))
    scores_c = (Q @ K.transpose(-2, -1)) / np.sqrt(8.0)
    w_causal = torch.softmax(scores_c.masked_fill(~causal_bool, float("-inf")), dim=-1)
    print(f"Causal mask khớp is_causal=True của PyTorch: {torch.allclose(out_causal, w_causal @ V, atol=1e-6)}")
    for i in range(4):
        print(f"  causal, hàng {i}: {[round(float(x), 2) for x in w_causal[0, i]]}")

    # B. Padding mask: mẫu 0 dài 2 ([T, T, F, F]), mẫu 1 dài 3 ([T, T, T, F])
    valid_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])  # (N, T_k)
    attn_mask = valid_mask[:, None, :].expand(-1, 4, -1)  # (N, T_q, T_k), True = được chú ý
    out_pad = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)
    scores_p = ((Q @ K.transpose(-2, -1)) / np.sqrt(8.0)).masked_fill(~attn_mask, float("-inf"))
    w_pad = torch.softmax(scores_p, dim=-1)
    print(f"Padding mask mẫu 0 (chỉ 2 token thật): cột PAD weights={[round(float(x), 4) for x in w_pad[0, 0, 2:]]}")
    print(f"Output shape với padding mask: {tuple(out_pad.shape)}")


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    set_seed(SEED)
    inspect_qkv_and_sdpa()
    softmax_saturation_by_dk()
    inspect_causal_and_padding_masks()


if __name__ == "__main__":
    main()
