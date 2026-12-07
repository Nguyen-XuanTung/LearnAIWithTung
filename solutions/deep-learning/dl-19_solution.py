"""Lời giải tham khảo DL-19 (4 dạng bài tập): Kiến trúc Transformer và nn.Transformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def analyze_transformer_block() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích Multi-Head Attention, Pre-LN và quy ước mask PyTorch."""
    return {
        "head_dim": 8,  # d_model=32, num_heads=4 -> d_k = 32 // 4 = 8
        "pre_ln_flag": "norm_first=True",
        "key_padding_mask_true_means": "ignored (padded)",
        "needs_positional_encoding": True,
    }


class PreLNTransformerClassifier(nn.Module):
    """Dạng B (Chỉnh sửa code): Embedding + Positional Encoding + Pre-LN TransformerEncoder + Masked Pooling."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_classes: int,
        max_len: int = 32,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model phải chia hết cho nhead.")
        self.pad_id = pad_id
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        pad_mask = token_ids == self.pad_id
        x = self.emb(token_ids) + self.pe[:, : token_ids.size(1), :]
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


def fixed_transformer_masks(token_ids: torch.Tensor, pad_id: int = 0) -> dict[str, object]:
    """Dạng C (Debug): Sửa 3 lỗi thiếu batch_first=True, đảo ngược src_key_padding_mask và không chia hết nhead."""
    torch.manual_seed(42)
    d_model, nhead = 16, 4
    emb = nn.Embedding(20, d_model, padding_idx=pad_id)
    enc = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=32,
        dropout=0.0,
        batch_first=True,
        norm_first=True,
    )
    enc.eval()
    # Quy ước PyTorch: True nghĩa là vị trí <PAD> bị bỏ qua
    src_key_padding_mask = token_ids == pad_id
    with torch.no_grad():
        h = enc(emb(token_ids), src_key_padding_mask=src_key_padding_mask)
    return {
        "out_shape": tuple(h.shape),
        "pad_positions_sample0": int(src_key_padding_mask[0].sum().item()),
        "head_dim": d_model // nhead,
    }


def run_causal_transformer_probe() -> dict[str, object]:
    """Dạng D (Áp dụng): Kiểm chứng Causal Mask trong TransformerEncoderLayer chặn rò rỉ tương lai."""
    torch.manual_seed(42)
    layer = nn.TransformerEncoderLayer(
        d_model=16,
        nhead=4,
        dim_feedforward=32,
        dropout=0.0,
        batch_first=True,
        norm_first=True,
    )
    layer.eval()
    x = torch.randn(2, 6, 16)
    x_mod = x.clone()
    x_mod[:, -1, :] += 5.0  # Thay đổi duy nhất token cuối cùng t=5
    causal_mask = nn.Transformer.generate_square_subsequent_mask(6)
    with torch.no_grad():
        y_orig = layer(x, src_mask=causal_mask, is_causal=True)
        y_mod = layer(x_mod, src_mask=causal_mask, is_causal=True)
    diff_past = float(torch.max(torch.abs(y_orig[:, :5, :] - y_mod[:, :5, :])).item())
    diff_last = float(torch.max(torch.abs(y_orig[:, 5, :] - y_mod[:, 5, :])).item())
    return {
        "out_shape": tuple(y_orig.shape),
        "past_tokens_max_diff": round(diff_past, 7),
        "last_token_changed": diff_last > 0.1,
    }


if __name__ == "__main__":
    print("EX1:", analyze_transformer_block())
    torch.manual_seed(42)
    clf = PreLNTransformerClassifier(vocab_size=20, d_model=16, nhead=4, num_classes=3, pad_id=0)
    clf.eval()
    with torch.no_grad():
        logits = clf(torch.tensor([[1, 5, 7, 0, 0], [3, 4, 8, 9, 0]]))
    print("EX2:", {"logits_shape": tuple(logits.shape), "params": sum(p.numel() for p in clf.parameters())})
    print("EX3:", fixed_transformer_masks(torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0]]), pad_id=0))
    print("EX4:", run_causal_transformer_probe())
