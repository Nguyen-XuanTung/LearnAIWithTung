"""DL-18: Cơ chế Attention ở mức trực giác với PyTorch (F.scaled_dot_product_attention và Mask)."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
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
def inspect_qkv_and_sdpa() -> None:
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

    diff = float(torch.max(torch.abs(manual_out - sdpa_out)).item())
    print(f"Shape Q={tuple(Q.shape)}, V={tuple(V.shape)} -> out={tuple(sdpa_out.shape)}, weights={tuple(weights.shape)}")
    print(f"Sai lệch tối đa giữa tính tay và F.scaled_dot_product_attention: {diff:.2e}")
    print(f"Trọng số attention dòng 1: {[round(float(v), 4) for v in weights[0, 1]]} (tổng={weights[0, 1].sum().item():.1f})")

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
    diff_c = float(torch.max(torch.abs(out_causal - (w_causal @ V))).item())
    print(f"Causal mask: hàng 0 weights={[round(float(x), 4) for x in w_causal[0, 0]]} | diff với PyTorch={diff_c:.2e}")

    # B. Padding mask: mẫu 0 dài 2 ([T, T, F, F]), mẫu 1 dài 3 ([T, T, T, F])
    valid_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])  # (N, T_k)
    attn_mask = valid_mask[:, None, :].expand(-1, 4, -1)  # (N, T_q, T_k), True = được chú ý
    out_pad = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)
    scores_p = ((Q @ K.transpose(-2, -1)) / np.sqrt(8.0)).masked_fill(~attn_mask, float("-inf"))
    w_pad = torch.softmax(scores_p, dim=-1)
    print(f"Padding mask mẫu 0 (chỉ 2 token thật): cột PAD weights={[round(float(x), 4) for x in w_pad[0, 0, 2:]]}")
    print(f"Output shape với padding mask: {tuple(out_pad.shape)}")


# === SNIPPET: attention_heatmap_plot | Tự chú ý theo ngữ cảnh và vẽ Attention Heatmap ===
def run_contextual_attention_heatmap() -> None:
    """Chạy Self-Attention một lớp trên câu ngắn và trực quan hóa bản đồ nhiệt (non-GUI)."""
    print("\n=== 3. Bản đồ nhiệt Attention và trực quan hóa matplotlib ===")
    tokens = ["Tôi", "chuyển", "tiền", "nhanh", "<PAD>"]
    torch.manual_seed(SEED)
    emb = nn.Embedding(len(tokens), 8)
    ids = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
    x = emb(ids)  # (1, 5, 8)

    w_q = nn.Linear(8, 8, bias=False)
    w_k = nn.Linear(8, 8, bias=False)
    w_v = nn.Linear(8, 8, bias=False)
    q, k, v = w_q(x), w_k(x), w_v(x)

    valid_keys = torch.tensor([[True, True, True, True, False]])  # Bỏ qua <PAD> ở vị trí 4
    attn_mask = valid_keys[:, None, :].expand(-1, 5, -1)
    scores = ((q @ k.transpose(-2, -1)) / np.sqrt(8.0)).masked_fill(~attn_mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)[0].detach().numpy()
    ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    print(f"Context shape={tuple(ctx.shape)} | Tổng trọng số từ 'chuyển'={weights[1].sum():.1f} | Trọng số vào <PAD>={weights[1, 4]:.4f}")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(weights, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(tokens)), tokens)
    ax.set_yticks(range(len(tokens)), tokens)
    ax.set_title("Self-Attention Weights (Masked <PAD>)")
    plt.close(fig)
    print("Đã dựng và đóng Attention Heatmap thành công ở chế độ non-GUI.")


def main() -> None:
    set_seed(SEED)
    inspect_qkv_and_sdpa()
    inspect_causal_and_padding_masks()
    run_contextual_attention_heatmap()


if __name__ == "__main__":
    main()
