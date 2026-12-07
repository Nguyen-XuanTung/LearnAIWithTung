"""Lời giải bài tập CV-09: Tính vùng cảm thụ và cài đặt khối Inception, Depthwise Separable Conv."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models


def compute_receptive_field(layers: list[tuple[int, int]]) -> tuple[int, int]:
    """Tính vùng cảm thụ (R) và bước nhảy hiệu dụng (S) qua chuỗi (kernel_size, stride)."""
    if not layers:
        raise ValueError("Danh sách layers không được rỗng.")
    rf = 1
    jump = 1
    for kernel_size, stride in layers:
        if kernel_size <= 0 or stride <= 0:
            raise ValueError("kernel_size và stride phải là số nguyên dương.")
        rf = rf + (kernel_size - 1) * jump
        jump = jump * stride
    return rf, jump


class InceptionBlock(nn.Module):
    """Khối Inception 4 nhánh song song (1x1, 1x1->3x3, 1x1->5x5, MaxPool3x3->1x1)."""

    def __init__(
        self,
        in_channels: int,
        c1: int,
        c3_reduce: int,
        c3: int,
        c5_reduce: int,
        c5: int,
        pool_proj: int,
    ) -> None:
        super().__init__()
        dims = (in_channels, c1, c3_reduce, c3, c5_reduce, c5, pool_proj)
        if any(d <= 0 for d in dims):
            raise ValueError("Mọi số kênh trong InceptionBlock phải là số nguyên dương.")

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, c3_reduce, kernel_size=1, bias=False),
            nn.BatchNorm2d(c3_reduce),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3_reduce, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, c5_reduce, kernel_size=1, bias=False),
            nn.BatchNorm2d(c5_reduce),
            nn.ReLU(inplace=True),
            nn.Conv2d(c5_reduce, c5, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(c5),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1, bias=False),
            nn.BatchNorm2d(pool_proj),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Kỳ vọng tensor 4 chiều (N, C, H, W), nhận được {tuple(x.shape)}.")
        return torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)],
            dim=1,
        )


class DepthwiseSeparableConv(nn.Module):
    """Khối tích chập tách chiều sâu (Depthwise 3x3 + Pointwise 1x1)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0 or stride <= 0:
            raise ValueError("in_channels, out_channels và stride phải là số nguyên dương.")
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Kỳ vọng tensor 4 chiều (N, C, H, W), nhận được {tuple(x.shape)}.")
        return self.pointwise(self.depthwise(x))


if __name__ == "__main__":
    torch.manual_seed(42)
    rf_stack, jump_stack = compute_receptive_field([(3, 1), (3, 1)])
    rf_pool, jump_pool = compute_receptive_field([(3, 1), (2, 2), (3, 1)])

    x_inc = torch.randn(2, 64, 16, 16)
    inc = InceptionBlock(64, c1=16, c3_reduce=16, c3=32, c5_reduce=8, c5=16, pool_proj=16)
    y_inc = inc(x_inc)

    x_dw = torch.randn(2, 64, 5, 5)
    dw = DepthwiseSeparableConv(64, 64, stride=1)
    y_dw = dw(x_dw)

    print("rf_two_3x3:", (rf_stack, jump_stack))
    print("rf_with_pool:", (rf_pool, jump_pool))
    print("inception_out_shape:", tuple(y_inc.shape))
    print("inception_params:", sum(p.numel() for p in inc.parameters()))
    print("dw_out_shape:", tuple(y_dw.shape))
    print("dw_params:", sum(p.numel() for p in dw.parameters()))


def compare_cnn_head_ratio(num_classes: int = 10) -> dict[str, dict[str, float]]:
    """So sánh tổng tham số và tỷ lệ đầu phân loại của ResNet-18, MobileNetV2 và EfficientNet-B0 (weights=None)."""
    specs = [
        ("resnet18", tv_models.resnet18(weights=None, num_classes=num_classes), "fc"),
        ("mobilenet_v2", tv_models.mobilenet_v2(weights=None, num_classes=num_classes), "classifier"),
        ("efficientnet_b0", tv_models.efficientnet_b0(weights=None, num_classes=num_classes), "classifier"),
    ]
    summary: dict[str, dict[str, float]] = {}
    for name, net, attr in specs:
        total_p = sum(p.numel() for p in net.parameters())
        head_p = sum(p.numel() for p in getattr(net, attr).parameters())
        summary[name] = {
            "total_m": round(total_p / 1e6, 2),
            "head_pct": round(100.0 * head_p / total_p, 2),
        }
    return summary


def replace_backbone_head(model_name: str, num_classes: int = 6) -> tuple[int, ...]:
    """Khởi tạo backbone offline, thay đúng tầng đầu phân loại cuối và kiểm tra shape đầu ra."""
    if model_name == "resnet18":
        model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "mobilenet_v2":
        model = tv_models.mobilenet_v2(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif model_name == "efficientnet_b0":
        model = tv_models.efficientnet_b0(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    else:
        raise ValueError("model_name phải thuộc {'resnet18', 'mobilenet_v2', 'efficientnet_b0'}.")
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros((2, 3, 224, 224), dtype=torch.float32))
    return tuple(out.shape)


if __name__ == "__main__":
    print("ex2:", compare_cnn_head_ratio(num_classes=10))
    print("ex3_eff:", replace_backbone_head("efficientnet_b0", num_classes=6))
