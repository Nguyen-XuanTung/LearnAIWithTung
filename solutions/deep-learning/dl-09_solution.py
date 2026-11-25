"""Lời giải bài tập DL-09: Xây dựng hàm đánh giá và vòng lặp huấn luyện kèm checkpoint chuẩn PyTorch."""

from __future__ import annotations

import io
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float]:
    """Đánh giá model ở chế độ eval() trong torch.no_grad(), trả về (loss, accuracy) có trọng số theo số mẫu."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            batch_size = int(y_batch.size(0))
            total_loss += float(loss.item()) * batch_size
            total_correct += int((logits.argmax(dim=1) == y_batch).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("DataLoader đánh giá không được rỗng.")
    return total_loss / total_samples, total_correct / total_samples


def train_with_best_checkpoint(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
) -> dict[str, float | int]:
    """Huấn luyện mô hình qua số epoch cho trước, lưu checkpoint tốt nhất trong RAM và khôi phục lại."""
    if epochs < 1:
        raise ValueError("Số epoch phải lớn hơn hoặc bằng 1.")

    best_val_loss = float("inf")
    best_epoch = 0
    best_buffer = io.BytesIO()

    for epoch in range(1, epochs + 1):
        model.train()
        seen_samples = 0
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            seen_samples += int(y_batch.size(0))

        if seen_samples == 0:
            raise ValueError("DataLoader huấn luyện không được rỗng.")

        val_loss, _ = evaluate_model(model, val_loader, criterion)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_buffer = io.BytesIO()
            torch.save(
                {
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                best_buffer,
            )

    best_buffer.seek(0)
    checkpoint = torch.load(best_buffer, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_val_loss, final_val_acc = evaluate_model(model, val_loader, criterion)

    return {
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
        "final_val_loss": round(float(final_val_loss), 6),
        "final_val_acc": round(float(final_val_acc), 6),
    }


if __name__ == "__main__":
    torch.manual_seed(42)
    X_tr = torch.randn(40, 4)
    y_tr = (X_tr[:, 0] + X_tr[:, 1] > 0).long()
    X_va = torch.randn(14, 4)
    y_va = (X_va[:, 0] + X_va[:, 1] > 0).long()

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=False)
    val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=8, shuffle=False)

    net = nn.Sequential(
        nn.Linear(4, 12),
        nn.BatchNorm1d(12),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(12, 2),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    crit = nn.CrossEntropyLoss()

    summary = train_with_best_checkpoint(net, train_loader, val_loader, crit, opt, epochs=12)
    print("summary:", summary)
