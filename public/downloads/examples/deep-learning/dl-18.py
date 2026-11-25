"""DL-18: Cơ chế Attention (Scaled Dot-Product Attention, Masking và Self-Attention)."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU.

    Lưu ý: PyTorch không đảm bảo tính tái lập tuyệt đối 100% giữa các phiên bản
    hoặc khi chuyển đổi giữa các backend phần cứng khác nhau (CPU so với GPU).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: scaled_dot_product_scratch | Cài đặt Scaled Dot-Product Attention và Masking bằng NumPy ===
def softmax_stable(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    """Tính Softmax ổn định số học, xử lý an toàn trường hợp cả hàng bị che (-inf)."""
    scores_arr = np.asarray(scores, dtype=np.float64)
    # Kiểm tra các hàng bị che toàn bộ (-inf) để tránh tạo ra NaN khi trừ max
    all_masked = np.all(np.isneginf(scores_arr), axis=axis, keepdims=True)
    safe_scores = np.where(all_masked, 0.0, scores_arr)
    row_max = np.max(safe_scores, axis=axis, keepdims=True)
    shifted = safe_scores - row_max
    exp_scores = np.exp(shifted)
    exp_sum = np.sum(exp_scores, axis=axis, keepdims=True)
    probs = exp_scores / np.where(exp_sum == 0.0, 1.0, exp_sum)
    return np.where(all_masked, 0.0, probs)


def create_causal_mask(seq_len: int) -> np.ndarray:
    """Tạo causal mask dạng boolean (T, T): True là được phép chú ý (j <= i), False là che tương lai."""
    if seq_len <= 0:
        raise ValueError("seq_len phải là số nguyên dương.")
    return np.tril(np.ones((seq_len, seq_len), dtype=bool), k=0)


def create_padding_mask(lengths: np.ndarray, max_len: int) -> np.ndarray:
    """Tạo padding mask dạng boolean (N, 1, max_len): True là token thật, False là <pad>."""
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    if lengths_arr.ndim != 1 or lengths_arr.size == 0 or max_len <= 0:
        raise ValueError("lengths phải là mảng 1 chiều khác rỗng và max_len phải > 0.")
    if np.any(lengths_arr < 0) or np.any(lengths_arr > max_len):
        raise ValueError("Mỗi phần tử trong lengths phải nằm trong [0, max_len].")
    positions = np.arange(max_len)[None, :]
    valid = positions < lengths_arr[:, None]
    return valid[:, None, :]


def scaled_dot_product_attention_numpy(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính Scaled Dot-Product Attention bằng NumPy cho tensor (T, d) hoặc (N, T, d).

    Quy ước mask:
    - Nếu mask là mảng boolean: True = giữ lại, False = che (gán -inf trước Softmax).
    - Nếu mask là mảng số thực: cộng trực tiếp mask vào điểm thô (ví dụ 0.0 giữ, -np.inf che).
    """
    q_arr = np.asarray(Q, dtype=np.float64)
    k_arr = np.asarray(K, dtype=np.float64)
    v_arr = np.asarray(V, dtype=np.float64)

    if q_arr.ndim not in (2, 3) or k_arr.ndim != q_arr.ndim or v_arr.ndim != q_arr.ndim:
        raise ValueError("Q, K, V phải cùng có 2 chiều (T, d) hoặc 3 chiều (N, T, d).")
    if q_arr.shape[-1] != k_arr.shape[-1]:
        raise ValueError(f"Chiều d_k không khớp: Q có {q_arr.shape[-1]}, K có {k_arr.shape[-1]}.")
    if k_arr.shape[-2] != v_arr.shape[-2]:
        raise ValueError(f"Số token T_k của K ({k_arr.shape[-2]}) và V ({v_arr.shape[-2]}) phải bằng nhau.")
    if q_arr.ndim == 3 and not (q_arr.shape[0] == k_arr.shape[0] == v_arr.shape[0]):
        raise ValueError("Batch size N của Q, K, V phải khớp nhau.")

    d_k = q_arr.shape[-1]
    if d_k == 0 or q_arr.shape[-2] == 0 or k_arr.shape[-2] == 0:
        raise ValueError("Các chiều kích thước của Q, K, V phải > 0.")

    # Bước 1: Tính điểm tương đồng (..., T_q, T_k) và chia cho sqrt(d_k) để ổn định phương sai
    scores = np.matmul(q_arr, np.swapaxes(k_arr, -1, -2)) / np.sqrt(float(d_k))

    # Bước 2: Áp dụng mask trước Softmax để các vị trí bị che có trọng số bằng 0
    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.dtype == bool:
            scores = np.where(mask_arr, scores, -np.inf)
        else:
            scores = scores + mask_arr.astype(np.float64)

    # Bước 3: Chuẩn hóa theo hàng (trục T_k) thành phân phối xác suất
    attn_weights = softmax_stable(scores, axis=-1)
    # Bước 4: Tổng hợp có trọng số các vector Value -> (..., T_q, d_v)
    output = np.matmul(attn_weights, v_arr)
    return output, attn_weights


def verify_hand_example_and_pytorch() -> None:
    """Kiểm chứng ví dụ tính bằng tay (3 token, d_k=4, d_v=2) và đối chiếu PyTorch."""
    print("=== 1. Kiểm chứng ví dụ tính bằng tay và đối chiếu PyTorch ===")
    Q_hand = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 2.0]])
    K_hand = np.array([[2.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 2.0, 0.0]])
    V_hand = np.array([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]])

    out_unmasked, w_unmasked = scaled_dot_product_attention_numpy(Q_hand, K_hand, V_hand)
    causal_mask = create_causal_mask(3)
    out_causal, w_causal = scaled_dot_product_attention_numpy(Q_hand, K_hand, V_hand, mask=causal_mask)

    print("Trọng số Attention (không mask):")
    print(np.round(w_unmasked, 4))
    print("Đầu ra (không mask):")
    print(np.round(out_unmasked, 4))
    print("Trọng số Attention (Causal Mask):")
    print(np.round(w_causal, 4))
    print("Đầu ra (Causal Mask):")
    print(np.round(out_causal, 4))

    # Đối chiếu tensor 3D (N=2, T_q=4, T_k=5, d_k=8, d_v=6) có kết hợp Padding + Causal Mask với PyTorch
    rng = set_seed(SEED)
    Q_np = rng.normal(size=(2, 4, 8))
    K_np = rng.normal(size=(2, 5, 8))
    V_np = rng.normal(size=(2, 5, 6))
    pad_mask = create_padding_mask(np.array([3, 5]), max_len=5)  # (2, 1, 5)
    tril_mask = np.tril(np.ones((4, 5), dtype=bool))[None, :, :]  # (1, 4, 5)
    combined_mask = pad_mask & tril_mask

    out_np, w_np = scaled_dot_product_attention_numpy(Q_np, K_np, V_np, mask=combined_mask)

    q_pt = torch.from_numpy(Q_np)
    k_pt = torch.from_numpy(K_np)
    v_pt = torch.from_numpy(V_np)
    mask_pt = torch.from_numpy(combined_mask)
    # PyTorch F.scaled_dot_product_attention nhận boolean attn_mask: True = được phép chú ý
    out_pt = F.scaled_dot_product_attention(q_pt, k_pt, v_pt, attn_mask=mask_pt).numpy()

    max_diff = float(np.max(np.abs(out_np - out_pt)))
    row_sums_ok = bool(np.allclose(w_np.sum(axis=-1), 1.0))
    print(f"Tổng trọng số mỗi hàng = 1.0: {row_sums_ok} | Sai lệch max so với PyTorch SDPA: {max_diff:.2e}")


# === SNIPPET: scaling_variance_demo | Thí nghiệm lý do chia căn bậc hai d_k ===
def demonstrate_sqrt_dk_scaling() -> None:
    """Chứng minh thực nghiệm: không chia sqrt(d_k) làm phương sai tăng theo d_k và bão hòa gradient Softmax."""
    print("\n=== 2. Thực nghiệm vai trò của hệ số chia 1 / sqrt(d_k) ===")
    rng = set_seed(SEED)
    num_trials = 5000
    seq_len = 16

    for d_k in (4, 16, 64, 256, 1024):
        q = rng.normal(0.0, 1.0, size=(num_trials, d_k))
        k = rng.normal(0.0, 1.0, size=(num_trials, d_k))
        raw_dots = np.sum(q * k, axis=-1)
        scaled_dots = raw_dots / np.sqrt(float(d_k))

        torch.manual_seed(SEED)
        q_t = torch.randn(256, seq_len, d_k)
        k_t = torch.randn(256, seq_len, d_k)
        v_t = torch.randn(1, 1, seq_len)
        raw_scores = torch.bmm(q_t, k_t.transpose(1, 2))

        logits_unscaled = raw_scores.detach().requires_grad_(True)
        probs_unscaled = F.softmax(logits_unscaled, dim=-1)
        max_w_unscaled = float(probs_unscaled.max(dim=-1).values.mean().item())
        (probs_unscaled * v_t).sum(dim=-1).mean().backward()
        grad_unscaled = float(logits_unscaled.grad.norm(dim=-1).mean().item())

        logits_scaled = (raw_scores / np.sqrt(float(d_k))).detach().requires_grad_(True)
        probs_scaled = F.softmax(logits_scaled, dim=-1)
        max_w_scaled = float(probs_scaled.max(dim=-1).values.mean().item())
        (probs_scaled * v_t).sum(dim=-1).mean().backward()
        grad_scaled = float(logits_scaled.grad.norm(dim=-1).mean().item())

        print(
            f"d_k={d_k:4d} | Var(q.k)={np.var(raw_dots):7.2f} (scaled={np.var(scaled_dots):.3f}) | "
            f"max_w unscaled={max_w_unscaled:.3f} vs scaled={max_w_scaled:.3f} | "
            f"||grad|| unscaled={grad_unscaled:.3e} vs scaled={grad_scaled:.3e}"
        )


# === SNIPPET: self_attention_masking_training | Huấn luyện Self-Attention truy xuất có điều kiện và Padding Mask ===
PAD_ID = 0
QUERY_A = 1
QUERY_B = 2
A_NEG, A_POS = 3, 4
B_NEG, B_POS = 5, 6
VOCAB_SIZE = 20
MAX_LEN = 16


def build_conditional_retrieval_dataset(
    n_samples: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tạo bài toán truy xuất theo ngữ cảnh trên chuỗi độ dài biến thiên (6..14).

    - Vị trí 0 chứa token Truy vấn (QUERY_A=1 hoặc QUERY_B=2).
    - Phần thân chuỗi chứa CẢ hai token đánh giá cho Chủ đề A ({3, 4}) và Chủ đề B ({5, 6})
      nằm rải rác giữa các token nhiễu ({7..19}), phần dư đệm bằng PAD_ID=0.
    - Nhãn y = 1 nếu đánh giá của đúng chủ đề được hỏi là tích cực, ngược lại y = 0.
    """
    rng = np.random.default_rng(seed)
    tokens = np.full((n_samples, MAX_LEN), PAD_ID, dtype=np.int64)
    lengths = rng.integers(6, 15, size=n_samples)
    labels = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        L = int(lengths[i])
        seq = rng.integers(7, VOCAB_SIZE, size=L)
        query_tok = int(rng.choice([QUERY_A, QUERY_B]))
        a_tok = int(rng.choice([A_NEG, A_POS]))
        b_tok = int(rng.choice([B_NEG, B_POS]))

        pos_a, pos_b = rng.choice(np.arange(1, L), size=2, replace=False)
        seq[0] = query_tok
        seq[pos_a] = a_tok
        seq[pos_b] = b_tok
        tokens[i, :L] = seq

        if query_tok == QUERY_A:
            labels[i] = 1 if a_tok == A_POS else 0
        else:
            labels[i] = 1 if b_tok == B_POS else 0

    return torch.from_numpy(tokens), torch.from_numpy(lengths), torch.from_numpy(labels)


class MeanPoolClassifier(nn.Module):
    """Mô hình đối chứng cộng trung bình embedding: không thể ghép cặp Query ở vị trí 0 với đúng token đích."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 24, num_classes: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        valid = (x != PAD_ID).unsqueeze(-1).float()  # (N, T, 1)
        h = self.emb(x) * valid  # (N, T, d_model)
        pooled = h.sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)  # (N, d_model)
        return self.head(pooled)


class MaskedSelfAttentionClassifier(nn.Module):
    """Dùng Self-Attention có Padding Mask để Query ở vị trí 0 truy xuất đúng token chủ đề."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 24, num_classes: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, num_classes)
        self.d_k = d_model

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # valid_mask: (N, T) với True tại vị trí token thật, False tại <pad>
        valid_mask = x != PAD_ID
        h = self.emb(x)  # (N, T, d_model)

        Q = self.w_q(h)
        K = self.w_k(h)
        V = self.w_v(h)

        # Che toàn bộ các cột Key là <pad> bằng -inf trước Softmax
        key_mask = valid_mask.unsqueeze(1).clone()  # (N, 1, T)
        scores = torch.bmm(Q, K.transpose(1, 2)) / np.sqrt(float(self.d_k))  # (N, T, T)
        scores = scores.masked_fill(~key_mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)  # (N, T, T)

        context = torch.bmm(attn_weights, V)  # (N, T, d_model)
        # Đọc vector ngữ cảnh tại vị trí Query (t = 0) để phân loại
        logits = self.head(context[:, 0, :])
        if return_weights:
            return logits, attn_weights
        return logits


def evaluate_classifier(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """Đánh giá loss và accuracy ở chế độ eval() với torch.no_grad()."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        logits = model(x)
        loss = float(criterion(logits, y).item())
        acc = float((logits.argmax(dim=1) == y).float().mean().item())
    return loss, acc


def train_and_inspect_attention() -> None:
    """Huấn luyện và so sánh MeanPoolClassifier với MaskedSelfAttentionClassifier."""
    print("\n=== 3. Huấn luyện Self-Attention truy xuất có điều kiện và Padding Mask ===")
    set_seed(SEED)
    x_train, _, y_train = build_conditional_retrieval_dataset(1500, seed=SEED)
    x_val, len_val, y_val = build_conditional_retrieval_dataset(400, seed=SEED + 1)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)

    trained_models: dict[str, nn.Module] = {}
    for name, builder in [
        ("MeanPool", MeanPoolClassifier),
        ("MaskedSelfAttn", MaskedSelfAttentionClassifier),
    ]:
        torch.manual_seed(SEED)
        model = builder()
        optimizer = torch.optim.Adam(model.parameters(), lr=8e-3)
        criterion = nn.CrossEntropyLoss()

        for _ in range(15):
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

        val_loss, val_acc = evaluate_classifier(model, x_val, y_val)
        n_params = sum(p.numel() for p in model.parameters())
        trained_models[name] = model
        print(f"{name:14s} | params={n_params:5d} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

    # Soi bản đồ trọng số Attention từ vị trí Query 0 trên một mẫu ngắn (L <= 7)
    attn_model = trained_models["MaskedSelfAttn"]
    assert isinstance(attn_model, MaskedSelfAttentionClassifier)
    attn_model.eval()
    short_indices = torch.where(len_val <= 7)[0]
    sample_idx = int(short_indices[0].item())
    x_sample = x_val[sample_idx : sample_idx + 1]
    L_sample = int(len_val[sample_idx].item())

    with torch.no_grad():
        logits, attn_weights = attn_model(x_sample, return_weights=True)
    pred = int(logits.argmax(dim=1).item())
    true_label = int(y_val[sample_idx].item())
    row0_weights = attn_weights[0, 0].numpy()
    pad_mass = float(row0_weights[L_sample:].sum())

    print(f"\nMẫu kiểm tra (L={L_sample}, nhãn thật={true_label}, dự đoán={pred}):")
    print("  Token IDs      :", x_sample[0, :L_sample].tolist(), "+ PAD x", MAX_LEN - L_sample)
    print("  Attn từ Q[0]   :", [round(float(w), 4) for w in row0_weights[:L_sample]])
    print(f"  Trọng số <pad> : {pad_mass:.6f} | Đỉnh Attention tại vị trí t={int(np.argmax(row0_weights[:L_sample]))}")


def main() -> None:
    verify_hand_example_and_pytorch()
    demonstrate_sqrt_dk_scaling()
    train_and_inspect_attention()


if __name__ == "__main__":
    main()
