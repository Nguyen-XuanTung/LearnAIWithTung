"""Lời giải tham khảo DL-07 (4 dạng bài tập): Backpropagation ở mức trực giác và Autograd."""

from __future__ import annotations

import torch
import torch.nn as nn


def analyze_autograd_mechanics() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích đồ thị Autograd, is_leaf và retain_grad."""
    return {
        "weight_is_leaf": True,
        "hidden_is_leaf": False,
        "needs_retain_grad_for_hidden": True,
        "default_backward_behavior": "accumulate",
    }


def inspect_hidden_and_weight_grads(X: torch.Tensor, y: torch.Tensor) -> dict[str, object]:
    """Dạng B (Chỉnh sửa code): Giữ lại gradient tầng ẩn bằng retain_grad() và đo chuẩn gradient."""
    torch.manual_seed(42)
    fc1 = nn.Linear(X.shape[1], 3)
    fc2 = nn.Linear(3, 1)
    h = torch.relu(fc1(X))
    h.retain_grad()
    loss = nn.MSELoss()(fc2(h), y)
    loss.backward()
    return {
        "loss": round(float(loss.item()), 4),
        "h_grad_shape": tuple(h.grad.shape),
        "h_grad_norm": round(float(h.grad.norm().item()), 4),
        "fc1_grad_norm": round(float(fc1.weight.grad.norm().item()), 4),
    }


def fixed_autograd_step(X: torch.Tensor, y: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi in-place phá đồ thị Autograd, quên zero_grad và thiếu no_grad khi cập nhật."""
    torch.manual_seed(42)
    fc1 = nn.Linear(X.shape[1], 4)
    fc2 = nn.Linear(4, 1)
    optimizer = torch.optim.SGD(list(fc1.parameters()) + list(fc2.parameters()), lr=0.05)

    losses: list[float] = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        # Không dùng thao tác in-place ghi đè tensor trung gian
        h = torch.relu(fc1(X))
        pred = fc2(h)
        loss = nn.MSELoss()(pred, y)
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.item()), 4))

    with torch.no_grad():
        final_pred = fc2(torch.relu(fc1(X)))
    return {
        "losses": losses,
        "infer_requires_grad": bool(final_pred.requires_grad),
    }


def check_autograd_vs_finite_diff() -> dict[str, object]:
    """Dạng D (Áp dụng): Kiểm chứng Autograd của Linear(2, 1) bằng sai phân trung tâm trên float64."""
    torch.manual_seed(42)
    layer = nn.Linear(2, 1, dtype=torch.float64)
    X = torch.tensor([[1.0, -2.0], [0.5, 1.5]], dtype=torch.float64)
    y = torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
    criterion = nn.MSELoss()

    criterion(layer(X), y).backward()
    ag_grad = layer.weight.grad.clone()

    h = 1e-6
    num_grad = torch.zeros_like(layer.weight)
    with torch.no_grad():
        for j in range(layer.weight.shape[1]):
            orig = float(layer.weight[0, j].item())
            layer.weight[0, j] = orig + h
            lp = float(criterion(layer(X), y).item())
            layer.weight[0, j] = orig - h
            lm = float(criterion(layer(X), y).item())
            layer.weight[0, j] = orig
            num_grad[0, j] = (lp - lm) / (2.0 * h)

    max_diff = float(torch.max(torch.abs(ag_grad - num_grad)).item())
    return {
        "max_diff_scientific": f"{max_diff:.2e}",
        "passed_1e_8": max_diff < 1e-8,
    }


if __name__ == "__main__":
    print("EX1:", analyze_autograd_mechanics())
    print("EX2:", inspect_hidden_and_weight_grads(torch.tensor([[1.0, 2.0], [-1.0, 0.5]]), torch.tensor([[1.0], [0.0]])))
    print("EX3:", fixed_autograd_step(torch.tensor([[1.0, 2.0], [-1.0, 0.5]]), torch.tensor([[1.0], [0.0]])))
    print("EX4:", check_autograd_vs_finite_diff())
