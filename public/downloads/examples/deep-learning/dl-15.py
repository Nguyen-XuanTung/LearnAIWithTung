"""DL-15: Residual Networks (ResNet) từ trực giác đường tắt đến huấn luyện trên PyTorch."""

from __future__ import annotations

import math
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Thiết lập seed cho NumPy và PyTorch CPU.

    Lưu ý: PyTorch không đảm bảo tính tái lập tuyệt đối 100% giữa các
    phiên bản hoặc khi chuyển đổi giữa các backend phần cứng khác nhau (CPU so với GPU).
    """
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: residual_block_demo | Khối ResidualBlock chuẩn và kiểm chứng tính tay với autograd ===
class ResidualBlock(nn.Module):
    """Khối cơ bản (BasicBlock) của ResNet cho tensor ảnh (N, C, H, W).

    Nhánh chính gồm: Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN.
    Nhánh tắt dùng ánh xạ đồng nhất nếu giữ nguyên kích thước, hoặc
    Conv1x1 -> BN khi cần đổi số kênh hoặc giảm độ phân giải (stride > 1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        # Đặt bias=False trước BatchNorm2d vì thành phần beta của BN đã thay thế hệ số chặn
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

        # Chỉ tạo phép chiếu 1x1 khi kích thước không gian hoặc số kênh không khớp nhau
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # Cộng nhánh dư F(x) với nhánh tắt trước khi qua hàm kích hoạt cuối
        out = self.relu(out + identity)
        return out


def verify_hand_calculation_and_shapes() -> None:
    """Đối chiếu ví dụ tính tay forward/backward và kiểm tra shape của ResidualBlock."""
    print("=== 1. Kiểm chứng ví dụ tính tay và hình dạng tensor ResidualBlock ===")
    x_plain = torch.tensor([2.0, 1.0], requires_grad=True)
    x_res = torch.tensor([2.0, 1.0], requires_grad=True)

    w1 = torch.tensor([[0.5, -0.5], [0.2, 0.4]])
    w2 = torch.tensor([[0.1, 0.0], [-0.1, 0.2]])

    # Nhánh F(x) = W2 @ ReLU(W1 @ x), bỏ qua bias để khớp ví dụ tính tay
    f_plain = w2 @ torch.relu(w1 @ x_plain)
    loss_plain = f_plain.sum()
    loss_plain.backward()

    f_res = w2 @ torch.relu(w1 @ x_res)
    y_res = x_res + f_res
    loss_res = y_res.sum()
    loss_res.backward()

    print(f"F(x) tính bằng autograd : {[round(v, 4) for v in f_plain.detach().tolist()]}")
    print(f"y_res = x + F(x)        : {[round(v, 4) for v in y_res.detach().tolist()]}")
    print(
        f"Grad dL/dx (Plain)      : {[round(v, 4) for v in x_plain.grad.tolist()]} "
        f"| norm={x_plain.grad.norm().item():.4f}"
    )
    print(
        f"Grad dL/dx (Residual)   : {[round(v, 4) for v in x_res.grad.tolist()]} "
        f"| norm={x_res.grad.norm().item():.4f}"
    )

    # Kiểm tra hình dạng tensor (N, C, H, W) cho cả 2 trường hợp shortcut
    set_seed(SEED)
    x_feat = torch.randn(2, 16, 8, 8)
    block_same = ResidualBlock(in_channels=16, out_channels=16, stride=1)
    block_down = ResidualBlock(in_channels=16, out_channels=32, stride=2)

    out_same = block_same(x_feat)
    out_down = block_down(x_feat)
    same_sc_params = sum(p.numel() for p in block_same.shortcut.parameters())
    down_sc_params = sum(p.numel() for p in block_down.shortcut.parameters())
    print(
        f"Identity shortcut : {tuple(x_feat.shape)} -> {tuple(out_same.shape)} "
        f"| shortcut_params={same_sc_params}"
    )
    print(
        f"Projection 1x1    : {tuple(x_feat.shape)} -> {tuple(out_down.shape)} "
        f"| shortcut_params={down_sc_params}"
    )


# === SNIPPET: bottleneck_and_gradient_flow | Khối Bottleneck 1x1-3x3-1x1 và đo dòng gradient theo độ sâu ===
class BottleneckBlock(nn.Module):
    """Khối cổ chai (Bottleneck) của ResNet-50/101/152 giúp giảm chi phí tại số kênh lớn."""

    def __init__(self, in_channels: int = 256, bottleneck_channels: int = 64, out_channels: int | None = None, stride: int = 1) -> None:
        super().__init__()
        out_c = in_channels if out_channels is None else out_channels
        self.net = nn.Sequential(
            # Nén chiều kênh bằng tích chập 1x1
            nn.Conv2d(in_channels, bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=False),
            # Chỉ thực hiện tích chập không gian 3x3 đắt đỏ trên bottleneck_channels
            nn.Conv2d(bottleneck_channels, bottleneck_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=False),
            # Mở rộng sang out_channels để cộng được với đường tắt
            nn.Conv2d(bottleneck_channels, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        if stride != 1 or in_channels != out_c:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.shortcut(x) + self.net(x))


class _FlexBlock(nn.Module):
    """Khối phụ trợ để đo dòng gradient với tùy chọn skip connection và BatchNorm."""

    def __init__(self, channels: int, use_residual: bool, use_bn: bool) -> None:
        super().__init__()
        self.use_residual = use_residual
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(channels) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(channels) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_residual:
            out = out + x
        return self.relu(out)


def stem_grad(num_blocks: int, use_res: bool, use_bn: bool) -> float:
    """Chuẩn gradient của tầng đầu (stem) sau một lần backward, cùng seed cho mọi cấu hình."""
    set_seed(SEED)
    stem = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False)
    body = nn.Sequential(*[_FlexBlock(8, use_res, use_bn) for _ in range(num_blocks)])
    head = nn.Linear(8, 10)
    xb = torch.randn(2, 8, 8, 8)
    yb = torch.randint(0, 10, (2,))
    loss = nn.CrossEntropyLoss()(head(body(stem(xb)).mean(dim=(2, 3))), yb)
    loss.backward()
    return float(stem.weight.grad.norm().item())


def fmt_grad(g: float) -> str:
    """Hai chữ số có nghĩa; dưới 0.001 chỉ in bậc độ lớn, vì chữ số cụ thể đổi theo máy."""
    if g < 1e-3:
        return f"~10^{round(math.log10(g))}"
    if g >= 10:
        return f"{g:.0f}"
    if g >= 1:
        return f"{g:.1f}"
    return f"{g:.2g}"


def inspect_bottleneck_and_gradient_flow() -> None:
    """So sánh tham số BasicBlock vs BottleneckBlock và đo độ ổn định gradient theo độ sâu."""
    print("\n=== 2. Bottleneck 1x1-3x3-1x1 và dòng chảy gradient theo độ sâu ===")
    basic_256 = ResidualBlock(in_channels=256, out_channels=256, stride=1)
    bottleneck_256 = BottleneckBlock(in_channels=256, bottleneck_channels=64, out_channels=256)
    p_basic = sum(p.numel() for p in basic_256.parameters())
    p_bottle = sum(p.numel() for p in bottleneck_256.parameters())
    x_test = torch.randn(2, 256, 8, 8)
    print(f"BasicBlock (256->256)      : shape={tuple(basic_256(x_test).shape)} | params={p_basic:,}")
    print(f"Bottleneck (256->64->256)  : shape={tuple(bottleneck_256(x_test).shape)} | params={p_bottle:,}")
    print(f"Tỷ lệ tiết kiệm tham số    : {p_basic / p_bottle:.2f}x")

    print("Đo chuẩn gradient tầng đầu khi tăng độ sâu (không BN vs có BN):")
    for use_bn, desc in [(False, "Không BatchNorm: gradient của PlainNet teo về 0"), (True, "Có BatchNorm: gradient của PlainNet phình to")]:
        print(f"  [{desc}]")
        for num_blocks in [2, 6, 12, 18]:
            plain = fmt_grad(stem_grad(num_blocks, False, use_bn))
            res = fmt_grad(stem_grad(num_blocks, True, use_bn))
            print(f"    blocks={num_blocks:2d} ({2 * num_blocks + 2:2d} layers) | PlainNet grad_stem={plain:>7} | ResNet grad_stem={res:>5}")


# === SNIPPET: plain_vs_resnet_digits | Huấn luyện đối chứng PlainNet-20 và ResNet-20 trên tập chữ số 8x8 ===
class PlainBlock(nn.Module):
    """Khối tích chập thường có cấu trúc giống hệt ResidualBlock nhưng bỏ đường tắt."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DigitsConvNet20(nn.Module):
    """Mạng 20 tầng trọng số (stem + 9 khối + linear) để so sánh công bằng Plain vs ResNet."""

    def __init__(self, use_residual: bool = True, num_classes: int = 10) -> None:
        super().__init__()
        block_cls = ResidualBlock if use_residual else PlainBlock
        self.stem = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=False),
        )
        # 3 chặng x 3 khối = 9 khối (18 lớp Conv3x3), giảm không gian 8x8 -> 4x4 -> 2x2
        self.stage1 = nn.Sequential(
            block_cls(8, 8, stride=1),
            block_cls(8, 8, stride=1),
            block_cls(8, 8, stride=1),
        )
        self.stage2 = nn.Sequential(
            block_cls(8, 16, stride=2),
            block_cls(16, 16, stride=1),
            block_cls(16, 16, stride=1),
        )
        self.stage3 = nn.Sequential(
            block_cls(16, 32, stride=2),
            block_cls(32, 32, stride=1),
            block_cls(32, 32, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def evaluate_model(model: nn.Module, x_val: torch.Tensor, y_val: torch.Tensor) -> tuple[float, float]:
    """Đánh giá loss và accuracy ở chế độ eval() với torch.no_grad()."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        logits = model(x_val)
        loss = float(criterion(logits, y_val).item())
        acc = float((logits.argmax(dim=1) == y_val).float().mean().item())
    return loss, acc


def train_plain_vs_resnet() -> None:
    """So sánh hội tụ giữa PlainNet-20 và ResNet-20 trên sklearn.datasets.load_digits."""
    print("\n=== 3. Huấn luyện đối chứng PlainNet-20 vs ResNet-20 trên load_digits ===")
    set_seed(SEED)
    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float32)
    labels = digits.target.astype(np.int64)

    x_train_np, x_val_np, y_train_np, y_val_np = train_test_split(
        images, labels, test_size=0.2, stratify=labels, random_state=SEED
    )

    # Định dạng (N, 1, 8, 8) chuẩn kênh đầu của PyTorch
    x_train = torch.from_numpy(x_train_np).unsqueeze(1)
    y_train = torch.from_numpy(y_train_np)
    x_val = torch.from_numpy(x_val_np).unsqueeze(1)
    y_val = torch.from_numpy(y_val_np)

    for label, use_res in [("PlainNet-20", False), ("ResNet-20", True)]:
        set_seed(SEED)
        train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=128, shuffle=True)
        model = DigitsConvNet20(use_residual=use_res, num_classes=10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.12, momentum=0.9, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        n_params = sum(p.numel() for p in model.parameters())
        stem_grad_step1 = 0.0
        final_train_loss = 0.0

        for epoch in range(1, 13):
            model.train()
            running_loss = 0.0
            n_seen = 0
            for step, (xb, yb) in enumerate(train_loader):
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                if epoch == 1 and step == 0:
                    stem_grad_step1 = float(model.stem[0].weight.grad.norm().item())
                optimizer.step()
                running_loss += float(loss.item()) * xb.size(0)
                n_seen += xb.size(0)
            final_train_loss = running_loss / n_seen

        val_loss, val_acc = evaluate_model(model, x_val, y_val)
        print(
            f"{label:11s} | params={n_params:6d} | stem_grad_step1={stem_grad_step1:.4f} | "
            f"train_loss={final_train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    t0 = time.perf_counter()
    verify_hand_calculation_and_shapes()
    inspect_bottleneck_and_gradient_flow()
    train_plain_vs_resnet()
    print(f"\nTổng thời gian chạy CPU: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
