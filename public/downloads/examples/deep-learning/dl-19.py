"""DL-19: Kiến trúc Transformer (Positional Encoding, Multi-Head Attention và Transformer Block)."""

from __future__ import annotations

import math
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn

SEED = 42


# === SNIPPET: positional_encoding | Cài đặt Positional Encoding dạng sin/cos từ đầu ===
def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """Tạo ma trận Positional Encoding kích thước (1, max_len, d_model) theo Vaswani et al. (2017)."""
    if max_len <= 0 or d_model <= 0 or d_model % 2 != 0:
        raise ValueError("max_len > 0 và d_model phải là số nguyên dương chẵn.")

    # Chỉ số vị trí pos dạng (max_len, 1) và chỉ số chiều chẵn 2i dạng (1, d_model // 2)
    positions = torch.arange(max_len, dtype=torch.float64).unsqueeze(1)
    even_indices = torch.arange(0, d_model, 2, dtype=torch.float64).unsqueeze(0)

    # Dùng log-space để tính 1 / 10000^(2i / d_model) ổn định số học hơn lũy thừa trực tiếp
    div_term = torch.exp(even_indices * (-math.log(10000.0) / d_model))
    angles = positions * div_term

    pe = torch.zeros(max_len, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    # Thêm chiều batch ở trục 0 để broadcast tự động với tensor (N, T, d_model)
    return pe.unsqueeze(0)


# === SNIPPET: multi_head_attention | Cài đặt Multi-Head Attention và cơ chế che (padding & causal mask) ===
class MultiHeadAttentionScratch(nn.Module):
    """Cài đặt Multi-Head Attention trên tensor (N, T, d_model) và hỗ trợ mask chuẩn PyTorch."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) phải chia hết cho num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Gộp phép chiếu của cả h head vào 3 lớp Linear duy nhất để tận dụng nhân ma trận song song
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, len_q, _ = query.shape
        len_k = key.shape[1]

        # 1. Chiếu tuyến tính: (N, T, d_model) -> (N, T, d_model)
        # 2. Tách thành h head và hoán vị trục: (N, T, h, d_k) -> (N, h, T, d_k)
        q = self.w_q(query).view(batch_size, len_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(key).view(batch_size, len_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(value).view(batch_size, len_k, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Scaled Dot-Product Attention song song trên tất cả (N, h)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Áp dụng causal mask hoặc mask tùy chỉnh dạng (T_q, T_k), trong đó True nghĩa là bị che
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            else:
                scores = scores + attn_mask.unsqueeze(0).unsqueeze(0)

        # Áp dụng padding mask dạng (N, T_k), trong đó True đánh dấu vị trí token đệm <PAD>
        if key_padding_mask is not None:
            if key_padding_mask.all(dim=-1).any():
                raise ValueError("Mỗi chuỗi trong batch cần có ít nhất một token hợp lệ (không bị mask toàn bộ).")
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_dropped = self.dropout(attn_weights)

        # 4. Tổng có trọng số với V: (N, h, T_q, d_k), sau đó ghép lại thành (N, T_q, d_model)
        context = torch.matmul(attn_dropped, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, len_q, self.d_model)
        output = self.w_o(context)
        return output, attn_weights


# === SNIPPET: transformer_block | Khối Transformer Pre-LN (Add & Norm + FFN) và đối chiếu PyTorch ===
class TransformerEncoderBlock(nn.Module):
    """Một tầng Transformer Encoder hỗ trợ chọn Pre-LN (mặc định) hoặc Post-LN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pre_ln: bool = True,
    ) -> None:
        super().__init__()
        self.pre_ln = pre_ln
        self.self_attn = MultiHeadAttentionScratch(d_model, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        # Position-wise FFN áp dụng độc lập lên trục cuối d_model của từng token
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pre_ln:
            # Pre-LN: chuẩn hóa trước khi vào nhánh con giúp nhánh residual giữ đường truyền gradient sạch
            x_norm = self.norm1(x)
            attn_out, attn_weights = self.self_attn(
                x_norm, x_norm, x_norm, key_padding_mask=key_padding_mask, attn_mask=attn_mask
            )
            x = x + self.dropout1(attn_out)
            x = x + self.dropout2(self.ffn(self.norm2(x)))
        else:
            # Post-LN: đúng theo bài báo gốc Vaswani et al. (2017)
            attn_out, attn_weights = self.self_attn(
                x, x, x, key_padding_mask=key_padding_mask, attn_mask=attn_mask
            )
            x = self.norm1(x + self.dropout1(attn_out))
            x = self.norm2(x + self.dropout2(self.ffn(x)))
        return x, attn_weights


def verify_against_pytorch_api() -> None:
    """Sao chép trọng số sang nn.MultiheadAttention để kiểm chứng độ khớp số học."""
    torch.manual_seed(SEED)
    batch_size, seq_len, d_model, num_heads = 2, 5, 16, 4

    scratch_mha = MultiHeadAttentionScratch(d_model, num_heads, dropout=0.0).double()
    pt_mha = nn.MultiheadAttention(d_model, num_heads, dropout=0.0, batch_first=True).double()

    # PyTorch gộp W_q, W_k, W_v vào in_proj_weight kích thước (3*d_model, d_model)
    with torch.no_grad():
        pt_mha.in_proj_weight.copy_(
            torch.cat([scratch_mha.w_q.weight, scratch_mha.w_k.weight, scratch_mha.w_v.weight], dim=0)
        )
        pt_mha.in_proj_bias.copy_(
            torch.cat([scratch_mha.w_q.bias, scratch_mha.w_k.bias, scratch_mha.w_v.bias], dim=0)
        )
        pt_mha.out_proj.weight.copy_(scratch_mha.w_o.weight)
        pt_mha.out_proj.bias.copy_(scratch_mha.w_o.bias)

    x = torch.randn(batch_size, seq_len, d_model, dtype=torch.float64)
    causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    padding_mask = torch.tensor(
        [[False, False, False, False, True], [False, False, False, True, True]], dtype=torch.bool
    )

    scratch_mha.eval()
    pt_mha.eval()
    with torch.no_grad():
        out_scratch, w_scratch = scratch_mha(x, x, x, key_padding_mask=padding_mask, attn_mask=causal_mask)
        out_pt, w_pt = pt_mha(
            x, x, x, key_padding_mask=padding_mask, attn_mask=causal_mask, average_attn_weights=False
        )

    diff_out = (out_scratch - out_pt).abs().max().item()
    diff_w = (w_scratch - w_pt).abs().max().item()
    print("=== ĐỐI CHIẾU VỚI PYTORCH nn.MultiheadAttention ===")
    print(f"Đầu vào (N, T, d_model): {tuple(x.shape)} | Đầu ra: {tuple(out_scratch.shape)} | Trọng số attention: {tuple(w_scratch.shape)}")
    print(f"Sai lệch tối đa đầu ra: {diff_out:.2e} | Sai lệch tối đa attention weights: {diff_w:.2e}")

    # Kiểm tra khối TransformerEncoderBlock qua một bước tensor chuẩn (N, T, d_model)
    block = TransformerEncoderBlock(d_model=16, num_heads=4, d_ff=64, dropout=0.0, pre_ln=True).double()
    block.eval()
    with torch.no_grad():
        block_out, _ = block(x, key_padding_mask=padding_mask)
    print(f"Đầu ra TransformerEncoderBlock: {tuple(block_out.shape)}")


# === SNIPPET: hand_example | Đối chiếu ví dụ tính bằng tay PE, 2-Head Causal Attention và LayerNorm ===
def run_hand_calculated_example() -> None:
    """Chạy đúng ví dụ tính bằng tay trong bài học để kiểm chứng từng con số."""
    print("\n=== VÍ DỤ TÍNH BẰNG TAY: POSITIONAL ENCODING (T=3, d_model=4) ===")
    pe = sinusoidal_positional_encoding(max_len=3, d_model=4)[0]
    for pos in range(3):
        vals = [round(v, 6) for v in pe[pos].tolist()]
        print(f"pos={pos}: {vals}")

    # Kiểm chứng tính chất dịch vị trí tuyến tính: PE[pos + 1] là phép xoay của PE[pos]
    k_step = 1
    d_model = 4
    reconstructed = torch.zeros_like(pe[1])
    for i in range(d_model // 2):
        omega = 1.0 / (10000.0 ** (2 * i / d_model))
        c, s = math.cos(omega * k_step), math.sin(omega * k_step)
        reconstructed[2 * i] = c * pe[1, 2 * i] + s * pe[1, 2 * i + 1]
        reconstructed[2 * i + 1] = -s * pe[1, 2 * i] + c * pe[1, 2 * i + 1]
    shift_err = (reconstructed - pe[2]).abs().max().item()
    print(f"Sai số biểu diễn tuyến tính PE[2] từ PE[1] (k=1): {shift_err:.2e}")

    print("\n=== VÍ DỤ TÍNH BẰNG TAY: 2-HEAD CAUSAL ATTENTION + ADD & LAYERNORM ===")
    # X có kích thước (N=1, T=2, d_model=4), h=2 head => head_dim = 2
    x_hand = torch.tensor([[[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 2.0, 0.0]]], dtype=torch.float64)
    mha = MultiHeadAttentionScratch(d_model=4, num_heads=2, dropout=0.0).double()
    with torch.no_grad():
        eye4 = torch.eye(4, dtype=torch.float64)
        zero4 = torch.zeros(4, dtype=torch.float64)
        for layer in (mha.w_q, mha.w_k, mha.w_v, mha.w_o):
            layer.weight.copy_(eye4)
            layer.bias.copy_(zero4)

    causal_mask = torch.triu(torch.ones(2, 2, dtype=torch.bool), diagonal=1)
    ln = nn.LayerNorm(4, eps=1e-5).double()
    mha.eval()
    ln.eval()
    with torch.no_grad():
        mha_out, attn_w = mha(x_hand, x_hand, x_hand, attn_mask=causal_mask)
        res_out = x_hand + mha_out
        ln_out = ln(res_out)

    print("Attention Head 0 (token 1 -> [token 0, token 1]):", [round(v, 6) for v in attn_w[0, 0, 1].tolist()])
    print("Attention Head 1 (token 1 -> [token 0, token 1]):", [round(v, 6) for v in attn_w[0, 1, 1].tolist()])
    print("MHA output (1, 2, 4):", np.round(mha_out[0].numpy(), 6).tolist())
    print("Sau Residual (X + MHA):", np.round(res_out[0].numpy(), 6).tolist())
    print("Sau LayerNorm (Post-LN):", np.round(ln_out[0].numpy(), 6).tolist())


# === SNIPPET: permutation_and_sequence_task | Thực nghiệm bất biến hoán vị và bài toán phụ thuộc thứ tự ===
class MiniTransformerClassifier(nn.Module):
    """Mô hình Transformer Encoder phân loại chuỗi có tùy chọn bật/tắt Positional Encoding."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        num_heads: int = 4,
        d_ff: int = 64,
        num_layers: int = 2,
        max_len: int = 32,
        num_classes: int = 2,
        use_pe: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_pe = use_pe
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        # Khởi tạo std = 1/sqrt(d_model) để sau khi nhân sqrt(d_model), thang đo embedding ~ 1.0 cân bằng với PE
        nn.init.normal_(self.embedding.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        pe = sinusoidal_positional_encoding(max_len, d_model).float()
        # register_buffer lưu PE cùng mô hình nhưng không coi là tham số cần gradient
        self.register_buffer("pe", pe)
        self.layers = nn.ModuleList(
            [TransformerEncoderBlock(d_model, num_heads, d_ff, dropout=dropout, pre_ln=True) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (N, T), padding_idx = 0
        seq_len = tokens.shape[1]
        padding_mask = tokens == 0
        # Nhân sqrt(d_model) giúp biên độ embedding cân bằng với giá trị sin/cos trong [-1, 1]
        x = self.embedding(tokens) * math.sqrt(self.d_model)
        if self.use_pe:
            x = x + self.pe[:, :seq_len, :]

        for layer in self.layers:
            x, _ = layer(x, key_padding_mask=padding_mask)

        x = self.norm(x)
        # Chỉ lấy trung bình trên các token thật (không phải <PAD>) trước khi phân loại
        valid_mask = (~padding_mask).unsqueeze(-1).float()
        pooled = (x * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)


def make_order_dataset(
    n_samples: int,
    max_len: int = 16,
    vocab_size: int = 20,
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tạo chuỗi có độ dài ngẫu nhiên: nhãn 1 nếu token A(2) đứng trước token B(3), nhãn 0 nếu ngược lại."""
    rng = np.random.default_rng(seed)
    tokens = np.zeros((n_samples, max_len), dtype=np.int64)
    labels = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        length = int(rng.integers(6, max_len + 1))
        # Chọn các token nhiễu trong [4, vocab_size - 1], chừa 0 cho <PAD>, 2 cho A, 3 cho B
        seq = rng.integers(4, vocab_size, size=length)
        pos1, pos2 = sorted(rng.choice(length, size=2, replace=False).tolist())
        if i % 2 == 0:
            seq[pos1], seq[pos2] = 2, 3  # A đứng trước B -> nhãn 1
            labels[i] = 1
        else:
            seq[pos1], seq[pos2] = 3, 2  # B đứng trước A -> nhãn 0
            labels[i] = 0
        tokens[i, :length] = seq

    return torch.from_numpy(tokens), torch.from_numpy(labels)


def run_experiments() -> None:
    """Chạy hai thí nghiệm: tính chất hoán vị và bài toán phân loại nhạy thứ tự."""
    torch.manual_seed(SEED)
    # Lưu ý: torch.manual_seed cố định bộ sinh ngẫu nhiên CPU hiện tại,
    # nhưng tính tất định tuyệt đối giữa các backend phần cứng hoặc GPU khác nhau không được đảm bảo.

    # 1. Kiểm tra bất biến hoán vị khi thiếu Positional Encoding
    model_no_pe = MiniTransformerClassifier(vocab_size=20, use_pe=False, dropout=0.0)
    model_with_pe = MiniTransformerClassifier(vocab_size=20, use_pe=True, dropout=0.0)
    model_no_pe.eval()
    model_with_pe.eval()

    seq_a = torch.tensor([[2, 5, 7, 3, 9, 0, 0, 0]], dtype=torch.long)
    seq_b = torch.tensor([[3, 5, 7, 2, 9, 0, 0, 0]], dtype=torch.long)  # Hoán đổi vị trí token 2 và 3
    with torch.no_grad():
        diff_no_pe = (model_no_pe(seq_a) - model_no_pe(seq_b)).abs().max().item()
        diff_with_pe = (model_with_pe(seq_a) - model_with_pe(seq_b)).abs().max().item()

    print("\n=== THÍ NGHIỆM 1: HOÁN ĐỔI THỨ TỰ TOKEN A VÀ B ===")
    print(f"Không có Positional Encoding | Độ lệch logits khi đảo A-B: {diff_no_pe:.2e}")
    print(f"Có Positional Encoding       | Độ lệch logits khi đảo A-B: {diff_with_pe:.4f}")

    # 2. Huấn luyện trên tập dữ liệu phân loại phụ thuộc thứ tự (A trước B vs B trước A)
    X_train, y_train = make_order_dataset(240, max_len=12, vocab_size=16, seed=SEED)
    X_val, y_val = make_order_dataset(120, max_len=12, vocab_size=16, seed=SEED + 1)

    print("\n=== THÍ NGHIỆM 2: PHÂN LOẠI CHUỖI NHẠY THỨ TỰ (A TRƯỚC B vs B TRƯỚC A) ===")
    for use_pe in (False, True):
        torch.manual_seed(SEED)
        model = MiniTransformerClassifier(
            vocab_size=16, d_model=24, num_heads=4, d_ff=48, num_layers=1, max_len=12, use_pe=use_pe, dropout=0.0
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        for _epoch in range(20):
            model.train()
            perm = torch.randperm(X_train.shape[0])
            for start in range(0, X_train.shape[0], 64):
                idx = perm[start : start + 64]
                optimizer.zero_grad()
                logits = model(X_train[idx])
                loss = criterion(logits, y_train[idx])
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, y_val).item()
            val_acc = (val_logits.argmax(dim=1) == y_val).float().mean().item()

        tag = "Có PE   " if use_pe else "Không PE"
        print(f"{tag} | val_loss = {val_loss:.4f} | val_acc = {val_acc * 100:.2f}%")


if __name__ == "__main__":
    verify_against_pytorch_api()
    run_hand_calculated_example()
    run_experiments()
