"""Lời giải bài tập DL-08: Cài đặt nn.Module và một bước cập nhật Autograd trong PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn


class MiniMLP(nn.Module):
    """Mạng MLP 2 lớp (Linear -> ReLU -> Linear) trả về raw logits."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        if in_dim <= 0 or hidden_dim <= 0 or out_dim < 2:
            raise ValueError("in_dim, hidden_dim phải > 0 và out_dim phải >= 2.")
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("Tensor đầu vào x phải có dạng 2D (N, in_dim) với N >= 1.")
        return self.fc2(self.act(self.fc1(x)))


def run_single_sgd_step(
    model: MiniMLP,
    X: torch.Tensor,
    y: torch.Tensor,
    lr: float = 0.1,
) -> tuple[float, tuple[int, ...]]:
    """Thực hiện đúng 1 bước forward, CrossEntropyLoss, backward và cập nhật SGD."""
    if not isinstance(X, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise ValueError("X và y phải là torch.Tensor.")
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != model.fc1.in_features:
        raise ValueError("Kích thước X không khớp (N, in_dim) với N >= 1.")
    if y.ndim != 1 or y.shape[0] != X.shape[0] or y.dtype != torch.long:
        raise ValueError("Nhãn y phải là tensor 1D kiểu torch.long có độ dài N.")
    if lr <= 0.0:
        raise ValueError("Tốc độ học lr phải lớn hơn 0.")

    # Xóa gradient cũ trước khi tính backward để tránh cộng dồn ngoài ý muốn
    model.zero_grad()
    logits = model(X)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()

    # Cập nhật tham số trong torch.no_grad() để không ghi thêm nút mới vào đồ thị autograd
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                param -= lr * param.grad

    return round(float(loss.item()), 6), tuple(logits.shape)


if __name__ == "__main__":
    torch.manual_seed(42)
    net = MiniMLP(in_dim=3, hidden_dim=4, out_dim=2)
    X_sample = torch.tensor([[1.0, -0.5, 0.2], [0.0, 1.5, -1.0]], dtype=torch.float32)
    y_sample = torch.tensor([0, 1], dtype=torch.long)

    loss_val, logits_shape = run_single_sgd_step(net, X_sample, y_sample, lr=0.1)
    print(f"Loss = {loss_val} | logits_shape = {logits_shape}")
