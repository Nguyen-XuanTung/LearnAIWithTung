"""Lời giải tham khảo DL-15 (4 dạng bài tập): Residual Networks và Skip Connections."""

from __future__ import annotations

import torch
import torch.nn as nn


def analyze_residual_block() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích nhánh tắt đồng nhất vs chiếu 1x1 và vị trí cộng skip."""
    return {
        "needs_1x1_proj_when": "stride != 1 or in_channels != out_channels",
        "conv_bias_before_bn": False,
        "add_before_last_relu": True,
        "identity_shortcut_params": 0,
    }


def _validate_block_args(
    in_channels: int,
    out_channels: int,
    stride: int,
    bottleneck_channels: int | None = None,
) -> None:
    if in_channels <= 0 or out_channels <= 0 or stride <= 0:
        raise ValueError("in_channels, out_channels và stride phải là số nguyên dương.")
    if bottleneck_channels is not None and bottleneck_channels <= 0:
        raise ValueError("bottleneck_channels phải là số nguyên dương.")


class ResidualBlock(nn.Module):
    """Dạng B (Chỉnh sửa code): Khối Residual chuẩn 2 lớp Conv 3x3 + shortcut 1x1 khi đổi kích thước/kênh."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        _validate_block_args(in_channels, out_channels, stride)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Kỳ vọng tensor 4 chiều (N, C, H, W), nhận được {tuple(x.shape)}.")
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class BottleneckBlock(nn.Module):
    """Khối Bottleneck (1x1 nén kênh -> 3x3 không gian -> 1x1 mở rộng kênh)."""

    def __init__(
        self,
        in_channels: int,
        bottleneck_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        _validate_block_args(in_channels, out_channels, stride, bottleneck_channels)
        self.conv1 = nn.Conv2d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(bottleneck_channels)
        self.conv2 = nn.Conv2d(bottleneck_channels, bottleneck_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(bottleneck_channels)
        self.conv3 = nn.Conv2d(bottleneck_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Kỳ vọng tensor 4 chiều (N, C, H, W), nhận được {tuple(x.shape)}.")
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


def fixed_residual_downsample(x: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi quên projection 1x1 stride=2 khi tăng kênh 16->32 và giảm H,W."""
    torch.manual_seed(42)
    block = ResidualBlock(in_channels=16, out_channels=32, stride=2)
    with torch.no_grad():
        y = block(x)
    return {
        "out_shape": tuple(y.shape),
        "shortcut_params": sum(p.numel() for p in block.shortcut.parameters()),
        "total_params": sum(p.numel() for p in block.parameters()),
    }


def compare_plain_vs_res_gradient_flow() -> dict[str, float]:
    """Dạng D (So sánh): Đo chuẩn gradient tầng đầu qua 12 khối (không BN) giữa Plain và Residual."""
    results: dict[str, float] = {}
    for label, use_res in [("Plain", False), ("Residual", True)]:
        torch.manual_seed(42)
        stem = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False)
        blocks = nn.ModuleList([nn.Conv2d(8, 8, kernel_size=3, padding=1) for _ in range(12)])
        h = stem(torch.randn(2, 8, 8, 8))
        for blk in blocks:
            fx = torch.relu(blk(h))
            h = (h + fx) if use_res else fx
        loss = (h**2).mean()
        loss.backward()
        results[label] = round(float(stem.weight.grad.norm().item()), 6)
    return results


if __name__ == "__main__":
    print("EX1:", analyze_residual_block())
    torch.manual_seed(42)
    bt = BottleneckBlock(in_channels=64, bottleneck_channels=16, out_channels=64, stride=1)
    y_bt = bt(torch.randn(2, 64, 8, 8))
    print("EX2:", {"bt_shape": tuple(y_bt.shape), "bt_params": sum(p.numel() for p in bt.parameters())})
    torch.manual_seed(42)
    print("EX3:", fixed_residual_downsample(torch.randn(2, 16, 8, 8)))
    print("EX4:", compare_plain_vs_res_gradient_flow())
