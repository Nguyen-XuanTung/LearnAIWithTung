"""DL-19: Kiến trúc Transformer và nn.Transformer trong PyTorch."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: positional_encoding_and_mha | Positional Encoding, tính hoán vị và MultiheadAttention ===
class SinusoidalPositionalEncoding(nn.Module):
    """Mã hóa vị trí sin/cos cố định để tiêm thông tin thứ tự token vào Transformer."""

    def __init__(self, d_model: int, max_len: int = 64) -> None:
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


def inspect_pe_and_mha() -> None:
    """Kiểm chứng tính bất biến hoán vị khi thiếu PE và tách head trong nn.MultiheadAttention."""
    print("=== 1. Positional Encoding và nn.MultiheadAttention(batch_first=True) ===")
    torch.manual_seed(SEED)
    d_model, nhead = 16, 4
    mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
    x = torch.randn(1, 5, d_model)
    x_swapped = x[:, [2, 0, 4, 1, 3], :]

    mha.eval()
    with torch.no_grad():
        out_orig, w_avg = mha(x, x, x)
        out_swap, _ = mha(x_swapped, x_swapped, x_swapped)
        _, w_heads = mha(x, x, x, average_attn_weights=False)
        # Không có PE: token hoán vị cho đầu ra đúng bằng hoán vị tương ứng (chỉ khác ở mức làm tròn)
        perm_same = torch.allclose(out_orig[:, [2, 0, 4, 1, 3], :], out_swap, atol=1e-6)

        pe = SinusoidalPositionalEncoding(d_model=d_model, max_len=16)
        x_pe = pe(x)
        x_swap_pe = pe(x_swapped)
        out_pe, _ = mha(x_pe, x_pe, x_pe)
        out_swap_pe, _ = mha(x_swap_pe, x_swap_pe, x_swap_pe)
        pe_same = torch.allclose(out_pe[:, [2, 0, 4, 1, 3], :], out_swap_pe, atol=1e-6)
        pe_diff = float(torch.max(torch.abs(out_pe[:, [2, 0, 4, 1, 3], :] - out_swap_pe)).item())

    print(f"MHA output={tuple(out_orig.shape)} | weights(avg)={tuple(w_avg.shape)} | weights(per-head)={tuple(w_heads.shape)}")
    print(f"Không PE: hoán vị đầu vào thì đầu ra hoán vị y hệt: {perm_same}")
    print(f"Có PE: đầu ra hoán vị y hệt: {pe_same} (lệch tối đa {pe_diff:.4f})")


def pe_table(d_model: int = 4, positions: int = 4) -> None:
    """Tính mã hóa vị trí bằng công thức (float64) và đối chiếu với buffer của lớp SinusoidalPositionalEncoding."""
    rows = []
    for p in range(positions):
        row = []
        for i in range(0, d_model, 2):
            angle = p / 10000 ** (i / d_model)
            row += [math.sin(angle), math.cos(angle)]
        rows.append(row)
    pe = SinusoidalPositionalEncoding(d_model=d_model, max_len=positions).pe[0]
    same = torch.allclose(pe, torch.tensor(rows, dtype=torch.float32), atol=1e-6)
    print(f"PE với d_model={d_model}: [sin(p), cos(p), sin(p/100), cos(p/100)] | khớp lớp PyTorch: {same}")
    for p, row in enumerate(rows):
        print(f"  p={p}: {[round(v, 4) for v in row]}")


# === SNIPPET: transformer_encoder_pre_ln | TransformerEncoderLayer (Pre-LN) và Causal/Padding Mask ===
def inspect_encoder_masks_and_pre_ln() -> None:
    """Minh họa quy ước key_padding_mask (True=bỏ qua) và causal mask trong TransformerEncoderLayer."""
    print("\n=== 2. nn.TransformerEncoderLayer (Pre-LN) với Padding Mask và Causal Mask ===")
    torch.manual_seed(SEED)
    layer = nn.TransformerEncoderLayer(
        d_model=32,
        nhead=4,
        dim_feedforward=64,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,  # Pre-LN giúp ổn định gradient khi đào tạo mạng sâu
    )
    encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
    encoder.eval()

    x = torch.randn(2, 6, 32)
    # Lưu ý PyTorch: src_key_padding_mask đặt True tại vị trí <PAD> cần che bỏ
    pad_mask = torch.tensor([[False, False, False, False, True, True], [False, False, False, True, True, True]])
    causal_mask = nn.Transformer.generate_square_subsequent_mask(6)

    with torch.no_grad():
        out_pad = encoder(x, src_key_padding_mask=pad_mask)
        out_causal_1 = encoder(x, mask=causal_mask, is_causal=True)
        # Thử sửa token cuối (t=5): do causal mask, vị trí t=0..4 không thay đổi
        x_perturbed = x.clone()
        x_perturbed[:, 5, :] = x_perturbed[:, 5, :] + 10.0
        out_causal_2 = encoder(x_perturbed, mask=causal_mask, is_causal=True)
        leak_future_diff = float(torch.max(torch.abs(out_causal_1[:, :5, :] - out_causal_2[:, :5, :])).item())

    print(f"TransformerEncoder (Pre-LN, 2 lớp) output={tuple(out_pad.shape)} | params={sum(p.numel() for p in encoder.parameters()):,}")
    print(f"Kiểm chứng Causal Mask khi thay đổi token tương lai t=5 -> sai lệch tại t=0..4: {leak_future_diff:.2e}")


# === SNIPPET: sequence_transformer_demo | Phân loại chuỗi có padding bằng Pre-LN Transformer ===
class MiniTransformerClassifier(nn.Module):
    """Bộ phân loại chuỗi dùng Embedding + PE + TransformerEncoder(Pre-LN) + Masked Mean Pooling."""

    def __init__(
        self, vocab_size: int = 20, d_model: int = 32, nhead: int = 4, num_classes: int = 3, pad_id: int = 0, use_pe: bool = True
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # use_pe=False bỏ mã hóa vị trí: mô hình chỉ còn thấy tập token, không thấy thứ tự
        self.pe = SinusoidalPositionalEncoding(d_model, max_len=32) if use_pe else nn.Identity()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        pad_mask = token_ids == self.pad_id  # True ở vị trí <PAD>
        x = self.pe(self.emb(token_ids))
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


def make_order_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """240 chuỗi dài 5 đến 10, đệm 0 tới 12. Lớp 0 có 1 trước 2, lớp 1 có 2 trước 1, lớp 2 có 3 trước 1."""
    rng = np.random.default_rng(SEED)
    n_samples, max_len = 240, 12
    tokens = np.zeros((n_samples, max_len), dtype=np.int64)
    labels = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        cls_id = i % 3
        labels[i] = cls_id
        seq_len = int(rng.integers(5, 11))
        seq = rng.integers(4, 19, size=seq_len)
        if cls_id == 0:
            seq[1], seq[seq_len - 2] = 1, 2
        elif cls_id == 1:
            seq[1], seq[seq_len - 2] = 2, 1
        else:
            seq[1], seq[seq_len - 2] = 3, 1
        tokens[i, :seq_len] = seq
    return (torch.from_numpy(tokens[:180]), torch.from_numpy(labels[:180]),
            torch.from_numpy(tokens[180:]), torch.from_numpy(labels[180:]))


def train_classifier(use_pe: bool, seed: int) -> tuple[MiniTransformerClassifier, float, list[float]]:
    """35 bước AdamW toàn batch; trả về mô hình, train loss cuối và độ chính xác validation theo từng lớp."""
    X_tr, y_tr, X_va, y_va = make_order_dataset()
    torch.manual_seed(seed)
    model = MiniTransformerClassifier(vocab_size=20, d_model=32, nhead=4, num_classes=3, pad_id=0, use_pe=use_pe)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()
    for _ in range(35):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = crit(model(X_tr), y_tr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(X_va).argmax(dim=1)
    per_class = [float((pred[y_va == c] == c).float().mean().item()) for c in range(3)]
    return model, float(loss.item()), per_class


def train_transformer_classifier_demo(seeds: tuple[int, ...] = (42, 0, 1, 2, 3)) -> dict:
    """So sánh có và không có mã hóa vị trí trên bài toán chỉ phân biệt được nhờ thứ tự."""
    print("\n=== 3. Huấn luyện MiniTransformerClassifier trên chuỗi có <PAD>, có và không có PE ===")
    model, loss, _ = train_classifier(True, SEED)
    print(f"MiniTransformerClassifier params={sum(p.numel() for p in model.parameters()):,}")
    print(f"Val Acc theo lớp, trung bình {len(seeds)} seed:")
    print(f"  {'':<10}  lớp 0  lớp 1  lớp 2")
    result = {}
    for use_pe in (True, False):
        runs = [train_classifier(use_pe, seed)[2] for seed in seeds]
        per_class = [float(np.mean([r[c] for r in runs])) for c in range(3)]
        name = "Có PE" if use_pe else "Không PE"
        result[name] = per_class
        print(f"  {name:<10}  {per_class[0]:5.2f}  {per_class[1]:5.2f}  {per_class[2]:5.2f}")
    return result


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    set_seed(SEED)
    inspect_pe_and_mha()
    pe_table()
    inspect_encoder_masks_and_pre_ln()
    train_transformer_classifier_demo()


if __name__ == "__main__":
    main()
