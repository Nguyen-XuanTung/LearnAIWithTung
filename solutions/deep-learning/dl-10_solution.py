"""Lời giải tham khảo DL-10 (4 dạng bài tập): Optimizer, Learning Rate, Batch Size và Epoch."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def analyze_batch_and_scheduler() -> dict[str, object]:
    """Dạng A (Đọc code): Tính số bước cập nhật mỗi epoch và hành vi AdamW/SequentialLR."""
    # N=500, batch_size=64, drop_last=False -> ceil(500 / 64) = 8 steps/epoch
    return {
        "steps_per_epoch": math.ceil(500 / 64),
        "total_updates_20_epochs": math.ceil(500 / 64) * 20,
        "adamw_decoupled_wd": True,
        "scheduler_step_unit": "epoch",
    }


def build_warmup_cosine_schedule() -> list[float]:
    """Dạng B (Chỉnh sửa code): Tạo lịch LinearLR (4 epoch) + CosineAnnealingLR (16 epoch)."""
    p = nn.Parameter(torch.zeros(2, 2))
    opt = torch.optim.AdamW([p], lr=0.01, weight_decay=0.01)
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.2, total_iters=4)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1e-4)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup, cosine], milestones=[4])

    lrs: list[float] = []
    for _ in range(20):
        lrs.append(round(float(opt.param_groups[0]["lr"]), 5))
        opt.step()
        sched.step()
    return [lrs[0], lrs[3], lrs[9], lrs[19]]


def fixed_optimizer_and_scheduler_bugs(X: torch.Tensor, y: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi tạo lại optimizer trong vòng lặp epoch và gọi scheduler.step() mỗi batch."""
    torch.manual_seed(42)
    loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=False)
    model = nn.Sequential(nn.Linear(X.shape[1], 16), nn.ReLU(), nn.Linear(16, 2))
    criterion = nn.CrossEntropyLoss()

    # Khởi tạo optimizer và scheduler MỘT LẦN ngoài vòng lặp epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-3)

    final_loss = 0.0
    for _ in range(10):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
        scheduler.step()  # Gọi 1 lần cuối mỗi epoch

    return {
        "final_lr": round(float(optimizer.param_groups[0]["lr"]), 5),
        "final_loss": round(final_loss, 4),
    }


def compare_pytorch_optimizers(X_tr: torch.Tensor, y_tr: torch.Tensor, X_va: torch.Tensor, y_va: torch.Tensor) -> dict[str, float]:
    """Dạng D (So sánh): So sánh SGD, SGD+Momentum, Adam và AdamW trên cùng dữ liệu."""
    criterion = nn.CrossEntropyLoss()
    results: dict[str, float] = {}
    configs = [
        ("SGD", lambda params: torch.optim.SGD(params, lr=0.02)),
        ("Momentum", lambda params: torch.optim.SGD(params, lr=0.02, momentum=0.9)),
        ("Adam", lambda params: torch.optim.Adam(params, lr=0.01, weight_decay=0.02)),
        ("AdamW", lambda params: torch.optim.AdamW(params, lr=0.01, weight_decay=0.02)),
    ]
    for name, opt_fn in configs:
        torch.manual_seed(42)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=False)
        model = nn.Sequential(nn.Linear(X_tr.shape[1], 24), nn.ReLU(), nn.Linear(24, 2))
        opt = opt_fn(model.parameters())
        for _ in range(20):
            model.train()
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                criterion(model(bx), by).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(X_va).argmax(dim=1) == y_va).float().mean().item())
        results[name] = round(acc, 4)
    return results


if __name__ == "__main__":
    print("EX1:", analyze_batch_and_scheduler())
    print("EX2:", build_warmup_cosine_schedule())
    torch.manual_seed(42)
    X_all = torch.randn(160, 4) * torch.tensor([3.0, 0.5, 2.0, 0.3])
    y_all = (X_all[:, 0] - 2.0 * X_all[:, 1] > 0).long()
    print("EX3:", fixed_optimizer_and_scheduler_bugs(X_all[:120], y_all[:120]))
    print("EX4:", compare_pytorch_optimizers(X_all[:120], y_all[:120], X_all[120:], y_all[120:]))
