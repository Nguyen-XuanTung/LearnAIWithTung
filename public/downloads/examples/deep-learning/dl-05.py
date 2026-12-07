"""DL-05: Hàm mất mát PyTorch - MSE, L1/SmoothL1, BCEWithLogits và CrossEntropy."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[2] / "datasets"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets"


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: regression_losses | So sánh MSELoss, L1Loss và SmoothL1Loss khi có ngoại lai ===
def inspect_regression_losses() -> None:
    """Kiểm chứng độ nhạy với ngoại lai giữa MSELoss, L1Loss và SmoothL1Loss."""
    print("=== 1. Hàm mất mát hồi quy: MSELoss vs L1Loss vs SmoothL1Loss ===")
    y_true = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    y_clean = torch.tensor([1.2, 1.9, 3.1, 3.8], dtype=torch.float32)
    y_outlier = torch.tensor([1.2, 1.9, 3.1, 14.0], dtype=torch.float32)

    mse = nn.MSELoss()
    l1 = nn.L1Loss()
    smooth_l1 = nn.SmoothL1Loss(beta=1.0)

    print(
        f"Sạch        -> MSE={mse(y_clean, y_true).item():.4f} | "
        f"L1={l1(y_clean, y_true).item():.4f} | SmoothL1={smooth_l1(y_clean, y_true).item():.4f}"
    )
    print(
        f"Ngoại lai+10-> MSE={mse(y_outlier, y_true).item():.4f} | "
        f"L1={l1(y_outlier, y_true).item():.4f} | SmoothL1={smooth_l1(y_outlier, y_true).item():.4f}"
    )


# === SNIPPET: classification_logits_losses | BCEWithLogitsLoss (pos_weight) và CrossEntropyLoss ===
def inspect_classification_losses() -> None:
    """Kiểm tra dtype, shape, pos_weight trên telecom_churn và ignore_index/label_smoothing."""
    print("\n=== 2. BCEWithLogitsLoss và CrossEntropyLoss trong PyTorch ===")
    churn_path = DATA_DIR / "telecom_churn.csv"
    df = pd.read_csv(churn_path if churn_path.exists() else f"{GITHUB_RAW_BASE}/telecom_churn.csv")
    y_churn = df["churn"].to_numpy(dtype=np.float32)
    n_pos = float((y_churn == 1.0).sum())
    n_neg = float((y_churn == 0.0).sum())
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

    # Giả lập logits (N, 1) cùng dtype float32 với target (N, 1)
    torch.manual_seed(SEED)
    logits_bin = torch.randn(len(y_churn), 1, dtype=torch.float32)
    targets_bin = torch.from_numpy(y_churn).unsqueeze(1)
    bce_plain = nn.BCEWithLogitsLoss()(logits_bin, targets_bin).item()
    bce_weighted = nn.BCEWithLogitsLoss(pos_weight=pos_weight)(logits_bin, targets_bin).item()
    print(f"telecom_churn (pos={int(n_pos)}, neg={int(n_neg)}, pos_weight={pos_weight.item():.4f})")
    print(f"  BCEWithLogitsLoss thường={bce_plain:.4f} | có pos_weight={bce_weighted:.4f}")

    # CrossEntropyLoss nhận logits (N, C) float32 và target (N,) torch.long
    hand_logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 1.0]], dtype=torch.float32)
    hand_targets = torch.tensor([0, 2], dtype=torch.long)
    ce_val = nn.CrossEntropyLoss()(hand_logits, hand_targets).item()
    print(f"CrossEntropyLoss (2 mẫu, 3 lớp): {ce_val:.6f}")

    # Chuỗi (N=1, T=3, C=3) có padding (-100) và label smoothing
    seq_logits = torch.tensor([[[2.0, 0.5, -1.0], [0.1, 2.0, 0.2], [5.0, 5.0, 5.0]]], dtype=torch.float32)
    seq_targets = torch.tensor([[0, 1, -100]], dtype=torch.long)
    ce_ignore = nn.CrossEntropyLoss(ignore_index=-100)(seq_logits.view(-1, 3), seq_targets.view(-1)).item()
    ce_smooth = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)(
        seq_logits.view(-1, 3), seq_targets.view(-1)
    ).item()
    print(f"Chuỗi (1, 3, 3) ignore_index=-100 -> CE={ce_ignore:.6f} | label_smoothing(0.1)={ce_smooth:.6f}")


# === SNIPPET: double_softmax_trap | Tác hại của Double Softmax / Double Sigmoid và thực nghiệm huấn luyện ===
class TinyClassifier(nn.Module):
    """MLP 2 lớp xuất raw logits (N, C)."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 16, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def demonstrate_double_activation_trap() -> None:
    """So sánh truyền raw logits vs xác suất đã Softmax/Sigmoid vào hàm loss PyTorch."""
    print("\n=== 3. Bẫy Double Softmax / Double Sigmoid ===")
    logits = torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([0], dtype=torch.long)

    loss_ok = nn.CrossEntropyLoss()(logits, target)
    loss_ok.backward()
    grad_ok = [round(float(v), 6) for v in logits.grad[0]]

    logits.grad.zero_()
    loss_bad = nn.CrossEntropyLoss()(F.softmax(logits, dim=-1), target)
    loss_bad.backward()
    grad_bad = [round(float(v), 6) for v in logits.grad[0]]

    print(f"Raw logits -> CrossEntropyLoss : loss={loss_ok.item():.6f} | grad={grad_ok}")
    print(f"Double Softmax (bị nén 2 lần)  : loss={loss_bad.item():.6f} | grad={grad_bad}")

    z_bin = torch.tensor([5.0], dtype=torch.float32)
    y_bin = torch.tensor([1.0], dtype=torch.float32)
    print(
        f"BCEWithLogitsLoss đúng={nn.BCEWithLogitsLoss()(z_bin, y_bin).item():.6f} | "
        f"Double Sigmoid={nn.BCEWithLogitsLoss()(torch.sigmoid(z_bin), y_bin).item():.6f}"
    )

    # Thực nghiệm huấn luyện MLP 3 lớp
    rng = np.random.default_rng(SEED)
    centers = np.array([[2.0, 0.5, -1.0, 0.0], [-1.5, 2.0, 0.5, 1.0], [0.0, -2.0, 1.5, -1.0]], dtype=np.float32)
    X_np = np.vstack([rng.normal(loc=c, scale=0.85, size=(60, 4)).astype(np.float32) for c in centers])
    y_np = np.repeat(np.arange(3, dtype=np.int64), 60)
    X_tr, X_va, y_tr, y_va = train_test_split(X_np, y_np, test_size=0.25, stratify=y_np, random_state=SEED)
    X_tr_t, y_tr_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    X_va_t, y_va_t = torch.from_numpy(X_va), torch.from_numpy(y_va)

    for use_double in (False, True):
        torch.manual_seed(SEED)
        model = TinyClassifier(4, 16, 3)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        crit = nn.CrossEntropyLoss()
        first_l, last_l = 0.0, 0.0
        for ep in range(70):
            model.train()
            opt.zero_grad(set_to_none=True)
            out = model(X_tr_t)
            loss = crit(F.softmax(out, dim=-1) if use_double else out, y_tr_t)
            loss.backward()
            opt.step()
            if ep == 0:
                first_l = float(loss.item())
            last_l = float(loss.item())
        model.eval()
        with torch.no_grad():
            acc = float((model(X_va_t).argmax(dim=1) == y_va_t).float().mean().item())
        tag = "Double Softmax (sai)" if use_double else "Raw logits (đúng)   "
        print(f"  {tag} | train_loss {first_l:.4f} -> {last_l:.4f} | val_acc={acc:.4f}")


def main() -> None:
    set_seed(SEED)
    inspect_regression_losses()
    inspect_classification_losses()
    demonstrate_double_activation_trap()


if __name__ == "__main__":
    main()
