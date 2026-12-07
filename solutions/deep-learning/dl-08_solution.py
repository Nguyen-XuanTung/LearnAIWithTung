"""Lời giải tham khảo DL-08 (4 dạng bài tập): PyTorch thực dụng - Tensor, Dataset, DataLoader và nn.Module."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset


def analyze_dataloader_module() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích DataLoader, nn.Module và torch.from_numpy."""
    return {
        "num_batches": 4,
        "last_batch_size": 4,
        "param_count": 131,
        "shares_memory": True,
    }


class CustomTabularDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dạng B (Chỉnh sửa code): Custom Dataset ép đúng float32 và shape (1,) cho hồi quy."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải là 2D (N, d) và y phải là 1D (N,).")
        self.X = torch.from_numpy(X_arr).clone()
        self.y = torch.from_numpy(y_arr).clone().unsqueeze(1)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def fixed_module_and_step(X_np: np.ndarray, y_np: np.ndarray) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi quên super().__init__(), float64 mismatch và quên zero_grad()."""
    class CleanNet(nn.Module):
        def __init__(self, in_dim: int) -> None:
            super().__init__()
            self.fc1 = nn.Linear(in_dim, 8)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.act(self.fc1(x)))

    torch.manual_seed(42)
    X_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32)).clone()
    y_t = torch.from_numpy(np.asarray(y_np, dtype=np.int64)).clone()

    model = CleanNet(in_dim=X_t.shape[1])
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(X_t)
    loss = criterion(logits, y_t)
    loss.backward()
    optimizer.step()

    return {
        "logits_shape": tuple(logits.shape),
        "loss": round(float(loss.item()), 4),
        "dtype": str(logits.dtype),
    }


def run_dataloader_epoch_demo() -> dict[str, object]:
    """Dạng D (Áp dụng): Đóng gói TensorDataset, DataLoader và chạy 1 epoch chuẩn."""
    rng = np.random.default_rng(42)
    X_np = rng.normal(size=(70, 5)).astype(np.float32)
    y_np = (X_np[:, 0] + 0.5 * X_np[:, 1] > 0).astype(np.int64)

    ds = TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np))
    loader = DataLoader(ds, batch_size=20, shuffle=False)

    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(5, 12), nn.ReLU(), nn.Linear(12, 2))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    batch_losses: list[float] = []
    model.train()
    for bx, by in loader:
        optimizer.zero_grad(set_to_none=True)
        out = model(bx)
        loss = criterion(out, by)
        loss.backward()
        optimizer.step()
        batch_losses.append(round(float(loss.item()), 4))

    return {
        "total_params": sum(p.numel() for p in model.parameters()),
        "batch_count": len(batch_losses),
        "first_batch_loss": batch_losses[0],
        "last_batch_loss": batch_losses[-1],
    }


if __name__ == "__main__":
    print("EX1:", analyze_dataloader_module())
    ds = CustomTabularDataset(np.ones((10, 4), dtype=np.float64), np.arange(10, dtype=np.float64))
    bx, by = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
    print("EX2:", {"len": len(ds), "bx_shape": tuple(bx.shape), "bx_dtype": str(bx.dtype), "by_shape": tuple(by.shape)})
    print("EX3:", fixed_module_and_step(np.array([[1.0, -0.5, 0.2], [0.0, 1.5, -1.0]]), np.array([0, 1])))
    print("EX4:", run_dataloader_epoch_demo())
