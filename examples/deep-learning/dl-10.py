"""DL-10: Optimizer, Learning Rate, Batch Size và Epoch trong PyTorch."""

from __future__ import annotations

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


def make_anisotropic_dataset(rng: np.random.Generator) -> tuple[DataLoader, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tạo dữ liệu phân loại 4 lớp có thang đo đặc trưng lệch (0.2x đến 5.0x)."""
    n_per_class = 160
    centers = np.array(
        [
            [1.8, 0.3, -1.2, 0.6],
            [-1.8, 0.4, 1.0, -0.4],
            [0.2, 1.8, 0.8, 1.2],
            [-0.2, -1.8, -0.9, -1.0],
        ],
        dtype=np.float32,
    )
    scales = np.array([4.0, 0.4, 2.0, 0.5], dtype=np.float32)
    X_list = [rng.normal(loc=c * scales, scale=0.8 * scales, size=(n_per_class, 4)).astype(np.float32) for c in centers]
    X_np = np.vstack(X_list)
    y_np = np.repeat(np.arange(4, dtype=np.int64), n_per_class)
    perm = rng.permutation(len(X_np))
    X_np, y_np = X_np[perm], y_np[perm]

    split = int(0.75 * len(X_np))
    X_tr, y_tr = torch.from_numpy(X_np[:split]), torch.from_numpy(y_np[:split])
    X_va, y_va = torch.from_numpy(X_np[split:]), torch.from_numpy(y_np[split:])
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    return loader, X_tr, y_tr, X_va, y_va


def build_mlp() -> nn.Module:
    return nn.Sequential(
        nn.Linear(4, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )


# === SNIPPET: optimizers_comparison | So sánh SGD, Momentum, Adam và AdamW trong PyTorch ===
def compare_optimizers(rng: np.random.Generator) -> None:
    """Đối chiếu SGD, SGD+Momentum, Adam và AdamW (decoupled weight decay)."""
    print("=== 1. So sánh SGD, Momentum, Adam và AdamW trên dữ liệu lệch thang đo ===")
    _, X_tr, y_tr, X_va, y_va = make_anisotropic_dataset(rng)
    criterion = nn.CrossEntropyLoss()

    configs = [
        ("SGD(lr=0.02)", lambda p: torch.optim.SGD(p, lr=0.02)),
        ("SGD+Mom(0.9)", lambda p: torch.optim.SGD(p, lr=0.02, momentum=0.9)),
        ("Adam(lr=5e-3, wd=0.02)", lambda p: torch.optim.Adam(p, lr=5e-3, weight_decay=0.02)),
        ("AdamW(lr=5e-3, wd=0.02)", lambda p: torch.optim.AdamW(p, lr=5e-3, weight_decay=0.02)),
    ]

    for name, opt_fn in configs:
        torch.manual_seed(SEED)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
        model = build_mlp()
        opt = opt_fn(model.parameters())
        for _ in range(25):
            model.train()
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(bx), by)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(X_va)
            val_loss = float(criterion(val_logits, y_va).item())
            val_acc = float((val_logits.argmax(dim=1) == y_va).float().mean().item())
            param_norm = float(torch.sqrt(sum(p.detach().pow(2).sum() for p in model.parameters())).item())
        print(f"  {name:<25} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | ||theta||_2={param_norm:.2f}")


# === SNIPPET: lr_and_batch_size_sweep | Ảnh hưởng của Learning Rate và Batch Size ===
def sweep_lr_and_batch_size(rng: np.random.Generator) -> None:
    """Khảo sát Learning Rate (quá cao, vừa, quá thấp) và Batch Size (16, 64, 256)."""
    print("\n=== 2. Khảo sát Learning Rate và Batch Size (20 epochs) ===")
    _, X_tr, y_tr, X_va, y_va = make_anisotropic_dataset(rng)
    criterion = nn.CrossEntropyLoss()

    print("[Learning Rate sweep với AdamW, batch_size=64]")
    for lr in (5e-1, 5e-3, 1e-4):
        torch.manual_seed(SEED)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
        model = build_mlp()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(20):
            model.train()
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                criterion(model(bx), by).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(X_va)
            v_loss = float(criterion(logits, y_va).item())
            v_acc = float((logits.argmax(dim=1) == y_va).float().mean().item())
        print(f"  lr={lr:<7} | val_loss={v_loss:.4f} | val_acc={v_acc:.4f}")

    print("[Batch Size sweep với AdamW lr=5e-3, 20 epochs]")
    for bs in (16, 64, 256):
        torch.manual_seed(SEED)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=bs, shuffle=True)
        model = build_mlp()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)
        t0 = time.perf_counter()
        updates = 0
        for _ in range(20):
            model.train()
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                criterion(model(bx), by).backward()
                opt.step()
                updates += 1
        dt = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            logits = model(X_va)
            v_loss = float(criterion(logits, y_va).item())
            v_acc = float((logits.argmax(dim=1) == y_va).float().mean().item())
        print(f"  batch_size={bs:<3} | total_updates={updates:<4} | val_loss={v_loss:.4f} | val_acc={v_acc:.4f} | time={dt:.3f}s")


# === SNIPPET: lr_scheduler_warmup_cosine | LinearLR Warmup + CosineAnnealingLR với SequentialLR ===
def demonstrate_lr_scheduler(rng: np.random.Generator) -> None:
    """Kết hợp LinearLR warmup (5 epoch) + CosineAnnealingLR (25 epoch) và kiểm tra đồ thị."""
    print("\n=== 3. Warmup + CosineAnnealingLR qua SequentialLR (30 epochs) ===")
    _, X_tr, y_tr, X_va, y_va = make_anisotropic_dataset(rng)
    torch.manual_seed(SEED)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    model = build_mlp()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.02)

    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=5)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-4)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[5])

    lrs, val_losses = [], []
    for epoch in range(1, 31):
        lrs.append(float(optimizer.param_groups[0]["lr"]))
        model.train()
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            criterion(model(bx), by).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_losses.append(float(criterion(model(X_va), y_va).item()))

    model.eval()
    with torch.no_grad():
        final_acc = float((model(X_va).argmax(dim=1) == y_va).float().mean().item())
    print(f"LR các mốc [ep1, ep5, ep15, ep30]: {[round(lrs[i], 5) for i in (0, 4, 14, 29)]}")
    print(f"Kết quả cuối epoch 30: val_loss={val_losses[-1]:.4f} | val_acc={final_acc:.4f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, 31), lrs, label="Learning Rate")
    ax.set_xlabel("Epoch")
    plt.close(fig)


def main() -> None:
    rng = set_seed(SEED)
    compare_optimizers(rng)
    sweep_lr_and_batch_size(rng)
    demonstrate_lr_scheduler(rng)


if __name__ == "__main__":
    main()
