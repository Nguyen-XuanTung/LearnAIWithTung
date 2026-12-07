"""Lời giải tham khảo DL-09 (4 dạng bài tập): Vòng lặp huấn luyện chuẩn trong PyTorch và Debug Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def analyze_training_loop_contract() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích vòng lặp train/eval và checkpoint."""
    return {
        "zero_grad_set_to_none": True,
        "eval_needs_no_grad": True,
        "weighted_loss_reason": "Batch cuối có thể ít hơn batch_size nên phải nhân loss.item() * bs rồi chia tổng mẫu.",
        "safe_torch_load_flag": "weights_only=True",
    }


def evaluate_weighted_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> dict[str, float]:
    """Dạng B (Chỉnh sửa code): Viết hàm đánh giá có model.eval(), torch.no_grad() và weighted loss."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            bs = yb.size(0)
            total_loss += float(loss.item()) * bs
            total_correct += int((logits.argmax(dim=1) == yb).sum().item())
            total_samples += bs
    return {
        "val_loss": round(total_loss / total_samples, 4),
        "val_acc": round(total_correct / total_samples, 4),
    }


def fixed_training_loop_bugs(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
) -> dict[str, object]:
    """Dạng C (Debug): Sửa 3 lỗi giữ đồ thị loss trong list, quên model.train() và trung bình thô."""
    torch.manual_seed(42)
    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=24, shuffle=False)
    val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=24, shuffle=False)

    model = nn.Sequential(nn.Linear(X_tr.shape[1], 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 2))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    loss_history: list[float] = []
    for _ in range(10):
        model.train()  # Phải bật lại train() ở đầu mỗi epoch
        tot_l, tot_n = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tot_l += float(loss.item()) * xb.size(0)  # Lưu float, không giữ tensor loss
            tot_n += xb.size(0)
        loss_history.append(round(tot_l / tot_n, 4))

    val_metrics = evaluate_weighted_epoch(model, val_loader, criterion)
    return {
        "first_epoch_loss": loss_history[0],
        "last_epoch_loss": loss_history[-1],
        "val_loss": val_metrics["val_loss"],
        "val_acc": val_metrics["val_acc"],
    }


def overfit_one_batch_sanity_check() -> dict[str, object]:
    """Dạng D (Áp dụng): Kiểm tra kiến trúc bằng bài test Overfit-1-batch (8 mẫu)."""
    torch.manual_seed(42)
    bx = torch.randn(8, 6)
    by = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)

    model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 3))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    model.train()
    init_loss, final_loss = 0.0, 0.0
    for step in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        if step == 0:
            init_loss = float(loss.item())
        final_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        acc = float((model(bx).argmax(dim=1) == by).float().mean().item())
    return {
        "init_loss": round(init_loss, 4),
        "final_loss": round(final_loss, 4),
        "batch_acc": round(acc, 4),
        "sanity_passed": final_loss < 0.05 and acc == 1.0,
    }


if __name__ == "__main__":
    print("EX1:", analyze_training_loop_contract())
    torch.manual_seed(42)
    dummy_m = nn.Sequential(nn.Linear(4, 2))
    dummy_loader = DataLoader(TensorDataset(torch.randn(10, 4), torch.tensor([0, 1] * 5)), batch_size=4)
    print("EX2:", evaluate_weighted_epoch(dummy_m, dummy_loader, nn.CrossEntropyLoss()))
    torch.manual_seed(42)
    X_all = torch.randn(60, 4)
    y_all = (X_all[:, 0] + X_all[:, 1] > 0).long()
    print("EX3:", fixed_training_loop_bugs(X_all[:40], y_all[:40], X_all[40:], y_all[40:]))
    print("EX4:", overfit_one_batch_sanity_check())
