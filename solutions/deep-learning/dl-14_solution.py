"""Lời giải tham khảo DL-14 (4 dạng bài tập): CNN thực hành với PyTorch."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


def trace_cnn_shapes() -> dict[str, object]:
    """Dạng A (Đọc code): Tính chính xác tensor shape qua từng tầng CNN."""
    # Input: (8, 3, 32, 32)
    # Conv2d(3, 16, k=3, p=1, s=1) -> (8, 16, 32, 32)
    # MaxPool2d(k=2, s=2) -> (8, 16, 16, 16)
    # Conv2d(16, 32, k=3, p=1, s=2) -> (8, 32, 8, 8)
    # AdaptiveAvgPool2d((1, 1)) -> (8, 32, 1, 1)
    return {
        "after_conv1": (8, 16, 32, 32),
        "after_pool1": (8, 16, 16, 16),
        "after_conv2": (8, 32, 8, 8),
        "after_gap": (8, 32, 1, 1),
    }


class FlexibleAdaptiveCNN(nn.Module):
    """Dạng B (Chỉnh sửa code): Thêm Conv 1x1 nén kênh và AdaptiveAvgPool2d nhận mọi (H, W)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=1, bias=False),  # Bottleneck 1x1 nén 32 -> 16 kênh
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.flatten(self.backbone(x), start_dim=1))


def fixed_cnn_image_forward(img_nhwc_uint8: np.ndarray) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi đưa ảnh (N, H, W, C) vào Conv2d, dùng view(-1) gộp nhầm trục N, thiếu float()."""
    torch.manual_seed(42)
    # Chuyển từ (N, H, W, C) uint8 sang (N, C, H, W) float32 trong [0, 1]
    x_nchw = torch.from_numpy(img_nhwc_uint8).permute(0, 3, 1, 2).contiguous().float() / 255.0
    net = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(start_dim=1),  # Giữ nguyên trục batch N
        nn.Linear(8, 4),
    )
    net.eval()
    with torch.no_grad():
        logits = net(x_nchw)
    return {
        "input_nchw_shape": tuple(x_nchw.shape),
        "logits_shape": tuple(logits.shape),
        "input_max": float(x_nchw.max().item()),
    }


def compare_mlp_vs_cnn_shift() -> dict[str, dict[str, float]]:
    """Dạng D (So sánh): So sánh DigitMLP và DigitCNN trên ảnh gốc và ảnh dịch 1px của load_digits."""
    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float32)[:, None, :, :]
    labels = digits.target.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(images, labels, test_size=0.20, stratify=labels, random_state=42)

    X_te_shift = np.zeros_like(X_te)
    X_te_shift[:, :, :, 1:] = X_te[:, :, :, :-1]
    X_te_t, y_te_t = torch.from_numpy(X_te), torch.from_numpy(y_te)
    X_shift_t = torch.from_numpy(X_te_shift)

    criterion = nn.CrossEntropyLoss()
    results: dict[str, dict[str, float]] = {}

    def make_mlp() -> nn.Module:
        return nn.Sequential(nn.Flatten(1), nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 10))

    def make_cnn() -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
            nn.Linear(24, 10),
        )

    for name, builder in [("MLP", make_mlp), ("CNN", make_cnn)]:
        torch.manual_seed(42)
        loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=64, shuffle=True)
        model = builder()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)
        for _ in range(15):
            model.train()
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                criterion(model(bx), by).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            acc_orig = float((model(X_te_t).argmax(dim=1) == y_te_t).float().mean().item())
            acc_shift = float((model(X_shift_t).argmax(dim=1) == y_te_t).float().mean().item())
        results[name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "acc_orig": round(acc_orig, 4),
            "acc_shift_1px": round(acc_shift, 4),
        }
    return results


if __name__ == "__main__":
    print("EX1:", trace_cnn_shapes())
    torch.manual_seed(42)
    acnn = FlexibleAdaptiveCNN(in_channels=3, num_classes=5)
    acnn.eval()
    with torch.no_grad():
        o28 = acnn(torch.randn(2, 3, 28, 28))
        o40 = acnn(torch.randn(2, 3, 40, 40))
    print("EX2:", {"out_28": tuple(o28.shape), "out_40": tuple(o40.shape), "params": sum(p.numel() for p in acnn.parameters())})
    print("EX3:", fixed_cnn_image_forward(np.full((4, 16, 16, 3), 255, dtype=np.uint8)))
    print("EX4:", compare_mlp_vs_cnn_shift())
