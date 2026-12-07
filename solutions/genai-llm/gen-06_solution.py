"""Lời giải đầy đủ cho bài tập GenAI-06: Fine-tuning LLM, LoRA và PEFT."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

LOCAL_CSV = Path("datasets/product_reviews_vi.csv")
RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 4, alpha: int = 8) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base_linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, r))
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_linear(x) + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)

    def merge_weights(self) -> nn.Linear:
        merged = nn.Linear(
            self.base_linear.in_features,
            self.base_linear.out_features,
            bias=self.base_linear.bias is not None,
        )
        with torch.no_grad():
            delta_w = self.scaling * (self.lora_B @ self.lora_A)
            merged.weight.copy_(self.base_linear.weight + delta_w)
            if self.base_linear.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base_linear.bias)
        return merged


def estimate_training_vram_gb(num_params_b: float, mode: str, trainable_ratio: float = 0.01) -> float:
    if mode == "full_fp16":
        return round(num_params_b * (2.0 + 2.0 + 12.0), 2)
    if mode == "lora_fp16":
        trainable_b = num_params_b * trainable_ratio
        return round(num_params_b * 2.0 + trainable_b * (2.0 + 12.0), 2)
    if mode == "qlora_4bit":
        trainable_b = num_params_b * trainable_ratio
        return round(num_params_b * 0.6 + trainable_b * (2.0 + 12.0), 2)
    raise ValueError(f"Mode không hợp lệ: {mode}")


def main() -> None:
    torch.manual_seed(42)

    # Bài 1 & 2: LoRALinear + merge_weights
    base = nn.Linear(64, 64)
    x = torch.randn(8, 64)
    lora = LoRALinear(copy.deepcopy(base), r=4, alpha=8)
    with torch.no_grad():
        diff_step0 = float((base(x) - lora(x)).abs().max().item())
    assert diff_step0 < 1e-6

    with torch.no_grad():
        lora.lora_B.fill_(0.05)
        merged = lora.merge_weights()
        diff_merge = float((lora(x) - merged(x)).abs().max().item())
    assert diff_merge < 1e-4
    print(f"Ex1&2 step0_diff={diff_step0:.2e} | merge_diff={diff_merge:.2e}")

    # Bài 3: Kiểm chứng lỗi A=0, B=0 làm triệt tiêu gradient B
    broken = LoRALinear(nn.Linear(16, 8), r=2, alpha=4)
    with torch.no_grad():
        broken.lora_A.zero_()
    inp = torch.randn(4, 16)
    loss_broken = (broken(inp) ** 2).mean()
    loss_broken.backward()
    assert broken.lora_B.grad is not None and float(broken.lora_B.grad.abs().max().item()) == 0.0

    fixed = LoRALinear(nn.Linear(16, 8), r=2, alpha=4)
    loss_fixed = (fixed(inp) ** 2).mean()
    loss_fixed.backward()
    grad_b_max = float(fixed.lora_B.grad.abs().max().item())
    assert grad_b_max > 0.0
    print(f"Ex3 A=0->B.grad=0.0 | A~N(0,0.02)->B.grad_max={grad_b_max:.4f}")

    # Bài 4: Chạy LoRA trên product_reviews_vi.csv (GroupShuffleSplit)
    df = pd.read_csv(LOCAL_CSV if LOCAL_CSV.exists() else RAW_URL)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=256)
    X_tr = torch.tensor(vec.fit_transform(tr_df["text"]).toarray(), dtype=torch.float32)
    X_te = torch.tensor(vec.transform(te_df["text"]).toarray(), dtype=torch.float32)
    y_tr = torch.tensor(tr_df["sentiment"].to_numpy(), dtype=torch.long)
    y_te = te_df["sentiment"].to_numpy()

    class ResidualLoRAClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_in = LoRALinear(nn.Linear(256, 128), r=2, alpha=4)
            self.ffn_up = LoRALinear(nn.Linear(128, 128), r=2, alpha=4)
            self.ffn_down = LoRALinear(nn.Linear(128, 128), r=2, alpha=4)
            self.head = LoRALinear(nn.Linear(128, 2), r=2, alpha=4)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.proj_in(inp))
            h = h + F.gelu(self.ffn_down(F.gelu(self.ffn_up(h))))
            return self.head(h)

    net = ResidualLoRAClassifier()
    total_p = sum(p.numel() for p in net.parameters())
    train_p = sum(p.numel() for p in net.parameters() if p.requires_grad)
    frozen_pct = 100.0 * (1.0 - train_p / total_p)

    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.015, weight_decay=1e-2)
    for _ in range(60):
        opt.zero_grad()
        loss = F.cross_entropy(net(X_tr), y_tr)
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        preds = net(X_te).argmax(dim=-1).numpy()
    acc = accuracy_score(y_te, preds)
    f1 = f1_score(y_te, preds, average="macro")
    assert frozen_pct > 95.0
    print(f"Ex4 frozen={frozen_pct:.2f}% | Test Acc={acc:.4f} | Macro-F1={f1:.4f}")

    # Bài 5: Ước lượng VRAM 7B
    vrams = {m: estimate_training_vram_gb(7.0, m, trainable_ratio=0.006) for m in ("full_fp16", "lora_fp16", "qlora_4bit")}
    print("Ex5 VRAM 7B (GB):", vrams)


if __name__ == "__main__":
    main()
