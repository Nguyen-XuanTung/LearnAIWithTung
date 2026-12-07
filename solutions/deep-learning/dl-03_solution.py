"""Lời giải tham khảo DL-03 (4 dạng bài tập): Neural Network, Forward Pass và MLP bằng PyTorch."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split


def inspect_image_mlp_params() -> dict[str, object]:
    """Dạng A (Đọc code): Tính shape và số tham số của Image MLP dùng nn.Flatten."""
    # Input (8, 3, 16, 16) -> Flatten -> (8, 768)
    # Linear(768, 32): 768*32 + 32 = 24608
    # Linear(32, 5): 32*5 + 5 = 165
    return {
        "flat_shape": (8, 768),
        "out_shape": (8, 5),
        "fc1_weight_shape": (32, 768),
        "total_params": 24773,
    }


class DeepGeluMLP(nn.Module):
    """Dạng B (Chỉnh sửa code): Mở rộng MLP lên 2 tầng ẩn (32 -> 16) dùng nn.GELU."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fixed_image_mlp_forward(x_img: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi quên Flatten cho ảnh 4D và thiếu hàm kích hoạt phi tuyến."""
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Flatten(start_dim=1),
        nn.Linear(1 * 8 * 8, 16),
        nn.ReLU(),
        nn.Linear(16, 10),
    )
    with torch.no_grad():
        logits = model(x_img)
    return {
        "out_shape": tuple(logits.shape),
        "has_nonlinearity": any(isinstance(m, nn.ReLU) for m in model),
        "total_params": sum(p.numel() for p in model.parameters()),
    }


def compare_linear_vs_mlp_circles() -> dict[str, float]:
    """Dạng D (So sánh): Đối chiếu nn.Linear(2, 2) với MLP có ReLU trên make_circles."""
    X, y = make_circles(n_samples=300, noise=0.08, factor=0.45, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64))
    X_te_t = torch.from_numpy(X_te.astype(np.float32))
    y_te_t = torch.from_numpy(y_te.astype(np.int64))

    criterion = nn.CrossEntropyLoss()
    results: dict[str, float] = {}
    for name, builder in [
        ("LinearOnly", lambda: nn.Linear(2, 2)),
        ("MLP_ReLU", lambda: nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))),
    ]:
        torch.manual_seed(42)
        m = builder()
        opt = torch.optim.Adam(m.parameters(), lr=0.05)
        m.train()
        for _ in range(120):
            opt.zero_grad(set_to_none=True)
            loss = criterion(m(X_tr_t), y_tr_t)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            acc = float((m(X_te_t).argmax(dim=1) == y_te_t).float().mean().item())
        results[name] = round(acc, 4)
    return results


if __name__ == "__main__":
    print("EX1:", inspect_image_mlp_params())
    torch.manual_seed(42)
    gelu_net = DeepGeluMLP(in_dim=6, out_dim=3)
    out_gelu = gelu_net(torch.randn(4, 6))
    print("EX2:", {"out_shape": tuple(out_gelu.shape), "params": sum(p.numel() for p in gelu_net.parameters())})
    print("EX3:", fixed_image_mlp_forward(torch.randn(4, 1, 8, 8)))
    print("EX4:", compare_linear_vs_mlp_circles())
