"""Lời giải bài tập DL-15: Cài đặt ResidualBlock và BottleneckBlock trong PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn


def _validate_block_args(
    in_channels: int,
    out_channels: int,
    stride: int,
    bottleneck_channels: int | None = None,
) -> None:
    """Kiểm tra tính hợp lệ của siêu tham số cấu tạo khối ResNet."""
    if in_channels <= 0 or out_channels <= 0 or stride <= 0:
        raise ValueError("in_channels, out_channels và stride phải là số nguyên dương.")
    if bottleneck_channels is not None and bottleneck_channels <= 0:
        raise ValueError("bottleneck_channels phải là số nguyên dương.")


class ResidualBlock(nn.Module):
    """Khối BasicBlock chuẩn của ResNet (2 lớp Conv 3x3 + shortcut đồng nhất hoặc chiếu 1x1)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        _validate_block_args(in_channels, out_channels, stride)
        # Không dùng bias trên Conv2d khi ngay sau đó có BatchNorm2d
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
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
        self.conv2 = nn.Conv2d(
            bottleneck_channels,
            bottleneck_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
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


if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(2, 16, 8, 8)
    b_same = ResidualBlock(16, 16, stride=1)
    b_down = ResidualBlock(16, 32, stride=2)
    bt_block = BottleneckBlock(in_channels=32, bottleneck_channels=8, out_channels=32, stride=1)

    y_same = b_same(x)
    y_down = b_down(x)
    y_bt = bt_block(y_down)

    print("basic_same_shape:", tuple(y_same.shape))
    print("basic_down_shape:", tuple(y_down.shape))
    print("bottleneck_shape:", tuple(y_bt.shape))
    print("basic_same_sc_params:", sum(p.numel() for p in b_same.shortcut.parameters()))
    print("basic_down_sc_params:", sum(p.numel() for p in b_down.shortcut.parameters()))
    print("bottleneck_params:", sum(p.numel() for p in bt_block.parameters()))
