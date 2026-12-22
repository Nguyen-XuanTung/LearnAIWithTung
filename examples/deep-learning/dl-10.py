"""DL-10: Optimizer, Learning Rate, Batch Size và Epoch trong PyTorch."""

from __future__ import annotations

import time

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


# === SNIPPET: gd_on_parabola | Gradient descent trên f(w) = w² với ba learning rate ===
def gd_on_parabola(lrs: tuple[float, ...] = (0.05, 0.4, 1.1), steps: int = 8) -> dict[float, list[float]]:
    """Mỗi bước w <- w - lr * f'(w), với f(w) = w² nên f'(w) = 2w; bắt đầu từ w = 1."""
    print("=== 1. Gradient descent trên f(w) = w², bắt đầu từ w = 1 ===")
    paths: dict[float, list[float]] = {}
    for lr in lrs:
        w = 1.0
        path = [w]
        for _ in range(steps):
            w = w - lr * 2 * w
            path.append(w)
        paths[lr] = path
        first = [round(v, 4) for v in path[1:4]]
        print(f"  lr={lr:<4} | w sau 1, 2, 3 bước: {first} | sau {steps} bước: w={path[-1]:.4f}")
    return paths


# === SNIPPET: optimizers_comparison | So sánh SGD, Momentum, Adam và AdamW trong PyTorch ===
def compare_optimizers(rng: np.random.Generator) -> None:
    """Đối chiếu SGD, SGD+Momentum, Adam và AdamW (decoupled weight decay)."""
    print("\n=== 2. So sánh SGD, Momentum, Adam và AdamW trên dữ liệu lệch thang đo ===")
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


# === SNIPPET: valley_paths | SGD và Momentum của torch.optim trên thung lũng hẹp ===
def valley_paths(steps: int = 30) -> dict[str, list[tuple[float, float]]]:
    """Tối ưu f(x, y) = (x² + 25y²) / 2 từ điểm (-8, 1): theo y dốc gấp 25 lần theo x."""
    print("\n=== 3. SGD và Momentum trên thung lũng hẹp f(x, y) = (x² + 25y²)/2 ===")
    configs = [
        ("SGD lr=0.03", lambda p: torch.optim.SGD(p, lr=0.03)),
        ("SGD lr=0.07", lambda p: torch.optim.SGD(p, lr=0.07)),
        ("SGD lr=0.03, momentum=0.8", lambda p: torch.optim.SGD(p, lr=0.03, momentum=0.8)),
    ]
    paths: dict[str, list[tuple[float, float]]] = {}
    for name, make in configs:
        point = torch.tensor([-8.0, 1.0], requires_grad=True)
        opt = make([point])
        path = [(-8.0, 1.0)]
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            f = 0.5 * (point[0] ** 2 + 25 * point[1] ** 2)
            f.backward()
            opt.step()
            x, y = (float(v) for v in point.detach())
            path.append((x, y))
        paths[name] = path
        x, y = path[-1]
        f_end = 0.5 * (x * x + 25 * y * y)
        print(f"  {name:<26} | y sau 1, 2 bước: {path[1][1]:+.2f}, {path[2][1]:+.2f} | sau {steps} bước: x={x:+.2f}, f={f_end:.3f}")
    return paths


# === SNIPPET: lr_and_batch_size_sweep | Ảnh hưởng của Learning Rate và Batch Size ===
def sweep_lr_and_batch_size(rng: np.random.Generator) -> dict[float, list[float]]:
    """Khảo sát Learning Rate (quá cao, vừa, quá thấp) và Batch Size (16, 64, 256)."""
    print("\n=== 4. Khảo sát Learning Rate và Batch Size (20 epochs) ===")
    _, X_tr, y_tr, X_va, y_va = make_anisotropic_dataset(rng)
    criterion = nn.CrossEntropyLoss()

    print("[Learning Rate sweep với AdamW, batch_size=64]")
    curves: dict[float, list[float]] = {}
    for lr in (5e-1, 5e-3, 1e-4):
        curve: list[float] = []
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
            # val_loss sau mỗi epoch, tính trên cả tensor nên không rút số ngẫu nhiên nào
            model.eval()
            with torch.no_grad():
                curve.append(float(criterion(model(X_va), y_va).item()))
        curves[lr] = curve
        model.eval()
        with torch.no_grad():
            logits = model(X_va)
            v_loss = float(criterion(logits, y_va).item())
            v_acc = float((logits.argmax(dim=1) == y_va).float().mean().item())
        print(f"  lr={lr:<7} | val_loss={v_loss:.4f} | val_acc={v_acc:.4f}")

    print("[Batch Size sweep với AdamW lr=5e-3, 20 epochs]")
    timings: list[str] = []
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
        print(f"  batch_size={bs:<3} | total_updates={updates:<4} | val_loss={v_loss:.4f} | val_acc={v_acc:.4f}")
        timings.append(f"batch {bs}: {dt:.3f}s")
    # Thời gian đổi theo máy, nên in riêng một dòng
    print(f"  Thời gian CPU cho 20 epoch: {', '.join(timings)}")
    return curves


# === SNIPPET: lr_scheduler_warmup_cosine | LinearLR Warmup + CosineAnnealingLR với SequentialLR ===
def demonstrate_lr_scheduler(rng: np.random.Generator) -> list[float]:
    """Kết hợp LinearLR warmup (5 epoch) + CosineAnnealingLR (25 epoch), trả về learning rate từng epoch."""
    print("\n=== 5. Warmup + CosineAnnealingLR qua SequentialLR (30 epochs) ===")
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

    return lrs


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    rng = set_seed(SEED)
    gd_on_parabola()
    compare_optimizers(rng)
    valley_paths()
    sweep_lr_and_batch_size(rng)
    demonstrate_lr_scheduler(rng)


if __name__ == "__main__":
    main()
