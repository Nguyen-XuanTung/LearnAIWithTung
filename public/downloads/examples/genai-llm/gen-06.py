"""GEN-06: Fine-tuning LLM, LoRA (W + BA) và PEFT thực hành nhẹ bằng PyTorch."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


# === SNIPPET: lora_layer | Cài đặt lớp LoRALinear chuẩn W_0 + (alpha/r) * B @ A trong PyTorch ===
class LoRALinear(nn.Module):
    """Lớp tuyến tính đóng băng W_0 và chỉ huấn luyện hai ma trận hạng thấp A, B."""

    def __init__(self, base_layer: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank phải là số nguyên dương.")
        self.base = base_layer
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.merged = False

        in_f = base_layer.in_features
        out_f = base_layer.out_features
        self.lora_A = nn.Parameter(torch.randn(rank, in_f) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            delta = (x @ self.lora_A.t()) @ self.lora_B.t()
            out = out + self.scaling * delta
        return out

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Gộp Delta W vào trọng số gốc để suy luận không tốn thêm phép tính."""
        if not self.merged:
            self.base.weight.add_(self.scaling * (self.lora_B @ self.lora_A))
            self.merged = True


# === SNIPPET: lora_backbone | Mô hình nền đóng băng gắn Adapter LoRA giảm > 95% tham số ===
class MiniLLMClassifier(nn.Module):
    """Mô phỏng mô hình ngôn ngữ đã tiền huấn luyện có thể gắn LoRA vào khối ẩn."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_classes: int = 2) -> None:
        super().__init__()
        self.proj_in = nn.Linear(in_dim, hidden_dim)
        self.ffn_up = nn.Linear(hidden_dim, hidden_dim)
        self.ffn_down = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.proj_in(x))
        h = h + F.gelu(self.ffn_down(F.gelu(self.ffn_up(h))))
        return self.head(h)


def attach_lora_adapters(model: MiniLLMClassifier, rank: int = 2, alpha: float = 4.0) -> MiniLLMClassifier:
    """Đóng băng toàn bộ backbone và chỉ mở LoRA cho các tầng chiếu + đầu phân loại."""
    for p in model.parameters():
        p.requires_grad = False
    model.proj_in = LoRALinear(model.proj_in, rank=rank, alpha=alpha)  # type: ignore[assignment]
    model.ffn_up = LoRALinear(model.ffn_up, rank=rank, alpha=alpha)    # type: ignore[assignment]
    model.ffn_down = LoRALinear(model.ffn_down, rank=rank, alpha=alpha)  # type: ignore[assignment]
    model.head = LoRALinear(model.head, rank=rank, alpha=alpha)        # type: ignore[assignment]
    return model


def count_parameters(model: nn.Module) -> tuple[int, int, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_pct = 100.0 * (total - trainable) / max(1, total)
    return trainable, total, frozen_pct


# === SNIPPET: lora_train_eval | Huấn luyện LoRA trên product_reviews_vi.csv và gộp trọng số ===
def train_classifier(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int = 45,
    lr: float = 0.005,
) -> list[float]:
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def main() -> None:
    set_seed(SEED)
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    # Dùng character 3-4 gram để chia sẻ hình vị trên 21 câu train -> generalization tốt trên 7 câu test
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=256)
    X_tr = torch.tensor(vec.fit_transform(train_df["text"]).toarray(), dtype=torch.float32)
    X_te = torch.tensor(vec.transform(test_df["text"]).toarray(), dtype=torch.float32)
    y_tr = torch.tensor(train_df["sentiment"].to_numpy(), dtype=torch.long)
    y_te = torch.tensor(test_df["sentiment"].to_numpy(), dtype=torch.long)

    print("=== 1. Chuẩn bị dữ liệu product_reviews_vi.csv (GroupShuffleSplit chống leakage) ===")
    print(f"Train: {len(train_df)} dòng ({train_df['text'].nunique()} câu) | Test: {len(test_df)} dòng ({test_df['text'].nunique()} câu)")

    set_seed(SEED)
    full_model = MiniLLMClassifier(in_dim=X_tr.shape[1], hidden_dim=128, num_classes=2)
    full_train, full_total, full_frozen = count_parameters(full_model)
    full_losses = train_classifier(full_model, X_tr, y_tr, epochs=45, lr=0.002)
    full_model.eval()
    with torch.no_grad():
        full_pred = full_model(X_te).argmax(dim=1).numpy()

    set_seed(SEED)
    lora_model = MiniLLMClassifier(in_dim=X_tr.shape[1], hidden_dim=128, num_classes=2)
    lora_model.eval()
    with torch.no_grad():
        out_base = lora_model(X_te[:4])
    attach_lora_adapters(lora_model, rank=2, alpha=4.0)
    lora_model.eval()
    with torch.no_grad():
        out_init = lora_model(X_te[:4])
    init_diff = float((out_base - out_init).abs().max().item())

    lora_train, lora_total, lora_frozen = count_parameters(lora_model)
    lora_losses = train_classifier(lora_model, X_tr, y_tr, epochs=45, lr=0.008)

    lora_model.eval()
    with torch.no_grad():
        logits_unmerged = lora_model(X_te)
    lora_pred = logits_unmerged.argmax(dim=1).numpy()

    for mod in (lora_model.proj_in, lora_model.ffn_up, lora_model.ffn_down, lora_model.head):
        if isinstance(mod, LoRALinear):
            mod.merge_weights()
    with torch.no_grad():
        logits_merged = lora_model(X_te)
    merge_diff = float((logits_unmerged - logits_merged).abs().max().item())

    print("\n=== 2. So sánh Full Fine-tuning vs LoRA (r=2, alpha=4) ===")
    print(f"Kiểm chứng bước 0 (B=0) max_diff = {init_diff:.8f}")
    print(f"Kiểm chứng gộp trọng số merge_weights() max_diff = {merge_diff:.8f}")
    print(
        f"Full FT: trainable={full_train:,}/{full_total:,} (frozen {full_frozen:.2f}%) | "
        f"Test Acc={accuracy_score(y_te.numpy(), full_pred):.4f}, Macro-F1={f1_score(y_te.numpy(), full_pred, average='macro'):.4f}"
    )
    print(
        f"LoRA r=2: trainable={lora_train:,}/{lora_total:,} (frozen {lora_frozen:.2f}%) | "
        f"Test Acc={accuracy_score(y_te.numpy(), lora_pred):.4f}, Macro-F1={f1_score(y_te.numpy(), lora_pred, average='macro'):.4f}"
    )

    print("\n=== 3. Ước lượng VRAM cho mô hình 7B tham số ===")
    print("  - Full Fine-tuning (FP16 + AdamW): ~112 GB VRAM (trọng số + gradient + optimizer states)")
    print("  - LoRA FP16 (r=8, ~0.6% params) : ~16 GB VRAM (chỉ lưu gradient/AdamW cho adapter)")
    print("  - QLoRA 4-bit NF4 + LoRA        : ~6 GB VRAM (chạy vừa GPU Colab T4 16GB)")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(full_losses, label="Full FT Loss", color="#2563eb")
    ax.plot(lora_losses, label="LoRA (r=2) Loss", color="#16a34a", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Đường cong huấn luyện Full FT vs LoRA")
    ax.legend()
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
