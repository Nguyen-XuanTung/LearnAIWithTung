"""CV-09: Các kiến trúc CNN kinh điển và hiện đại (LeNet, AlexNet, VGG, Inception, ResNet, MobileNet)."""

from __future__ import annotations

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models

SEED = 42
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES = [
    "horizontal_bars",
    "vertical_bars",
    "concentric_rings",
    "diagonal_cross",
]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: conv_math_and_bgr_prep | Chuẩn hóa BGR->RGB 5x5 và kiểm chứng vùng cảm thụ 5x5 (VGG vs 5x5) ===
def bgr_uint8_to_nchw_float32(
    images_bgr: np.ndarray,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
) -> np.ndarray:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang PyTorch RGB (N, 3, H, W) float32."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError("Ảnh đầu vào phải có dạng (H, W, 3) hoặc (N, H, W, 3).")
    if arr.dtype != np.uint8:
        raise ValueError("Ảnh OpenCV đầu vào phải có kiểu uint8 trong [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    rgb_batch = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in arr], axis=0)
    rgb_float = rgb_batch.astype(np.float32) / 255.0
    nchw = np.transpose(rgb_float, (0, 3, 1, 2))
    return (nchw - mean_arr) / std_arr


def compute_receptive_field(layers: list[tuple[int, int]]) -> tuple[int, int]:
    """Tính vùng cảm thụ (receptive field) R và bước nhảy hiệu dụng S qua chuỗi tầng (kernel, stride)."""
    rf = 1
    jump = 1
    for kernel_size, stride in layers:
        if kernel_size < 1 or stride < 1:
            raise ValueError("kernel_size và stride phải >= 1.")
        rf = rf + (kernel_size - 1) * jump
        jump = jump * stride
    return rf, jump


def verify_5x5_hand_worked_examples() -> None:
    """Đối chiếu phần tính tay: mảnh 5x5 BGR->RGB và hai tầng 3x3 thay thế một tầng 5x5."""
    print("=== 1. Kiểm chứng ví dụ tính tay 5x5 (BGR->RGB và VGG 2x3x3 vs 1x5x5) ===")
    patch_bgr = np.full((5, 5, 3), fill_value=[40, 80, 160], dtype=np.uint8)
    patch_bgr[2, 2] = np.array([15, 110, 230], dtype=np.uint8)  # B=15, G=110, R=230
    tensor_nchw = bgr_uint8_to_nchw_float32(patch_bgr)
    center_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)[2, 2].tolist()
    center_norm = [round(float(v), 4) for v in tensor_nchw[0, :, 2, 2]]
    print(f"Mảnh 5x5 OpenCV {patch_bgr.shape} {patch_bgr.dtype} -> PyTorch {tensor_nchw.shape} {tensor_nchw.dtype}")
    print(f"Pixel (2,2): BGR={patch_bgr[2, 2].tolist()} -> RGB={center_rgb} -> norm={center_norm}")

    set_seed(SEED)
    x_5x5 = torch.randn(1, 64, 5, 5)
    conv_5x5 = nn.Conv2d(64, 64, kernel_size=5, padding=0, bias=False)
    conv_3x3_stack = nn.Sequential(
        nn.Conv2d(64, 64, kernel_size=3, padding=0, bias=False),
        nn.Conv2d(64, 64, kernel_size=3, padding=0, bias=False),
    )
    conv_dw_sep = nn.Sequential(
        nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
        nn.Conv2d(64, 64, kernel_size=1, padding=0, bias=False),
    )

    with torch.no_grad():
        out_5 = conv_5x5(x_5x5)
        out_3_mid = conv_3x3_stack[0](x_5x5)
        out_3 = conv_3x3_stack[1](out_3_mid)
        out_dw = conv_dw_sep(x_5x5)

    p_5 = sum(p.numel() for p in conv_5x5.parameters())
    p_3_stack = sum(p.numel() for p in conv_3x3_stack.parameters())
    p_3_single = 3 * 3 * 64 * 64
    p_dw = sum(p.numel() for p in conv_dw_sep.parameters())

    rf_5, _ = compute_receptive_field([(5, 1)])
    rf_33, _ = compute_receptive_field([(3, 1), (3, 1)])

    print(
        f"1x Conv(5x5) trên (1,64,5,5) -> {tuple(out_5.shape)} | RF={rf_5}x{rf_5} | params={p_5:,d}"
    )
    print(
        f"2x Conv(3x3) trên (1,64,5,5) -> {tuple(out_3_mid.shape)} -> {tuple(out_3.shape)} | "
        f"RF={rf_33}x{rf_33} | params={p_3_stack:,d} (giảm {(1 - p_3_stack / p_5) * 100:.1f}%)"
    )
    print(
        f"1x Conv(3x3) chuẩn (C=64): params={p_3_single:,d} vs Depthwise Separable (3x3 dw + 1x1 pw) "
        f"trên {tuple(out_dw.shape)}: params={p_dw:,d} (giảm {p_3_single / p_dw:.2f} lần)"
    )


# === SNIPPET: cnn_building_blocks | Cài đặt các khối kiến trúc VGG, Inception, ResNet và Depthwise Separable ===
class VGGBlock(nn.Module):
    """Khối VGG gồm nhiều tầng Conv 3x3 + BatchNorm2d + ReLU nối tiếp, kết thúc bằng MaxPool2d."""

    def __init__(self, in_ch: int, out_ch: int, num_convs: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_cur = in_ch
        for _ in range(num_convs):
            layers.extend(
                [
                    nn.Conv2d(c_cur, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            c_cur = out_ch
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class InceptionBlock(nn.Module):
    """Khối Inception 4 nhánh song song với nút cổ chai 1x1 giảm chi phí tính toán."""

    def __init__(
        self,
        in_ch: int,
        c1: int,
        c3_reduce: int,
        c3: int,
        c5_reduce: int,
        c5: int,
        pool_proj: int,
    ) -> None:
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, c3_reduce, kernel_size=1, bias=False),
            nn.BatchNorm2d(c3_reduce),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3_reduce, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )
        # Thay 5x5 bằng hai tầng 3x3 nối tiếp (ý tưởng Inception-v2/v3) hoặc giữ 5x5 với nút cổ chai 1x1
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, c5_reduce, kernel_size=1, bias=False),
            nn.BatchNorm2d(c5_reduce),
            nn.ReLU(inplace=True),
            nn.Conv2d(c5_reduce, c5, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(c5),
            nn.ReLU(inplace=True),
        )
        self.b4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_ch, pool_proj, kernel_size=1, bias=False),
            nn.BatchNorm2d(pool_proj),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


class ResidualBlock(nn.Module):
    """Khối ResNet BasicBlock với nhánh tắt đồng nhất hoặc phép chiếu 1x1."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.main(x) + self.shortcut(x))


class DepthwiseSeparableConv(nn.Module):
    """Tích chập tách chiều sâu (Depthwise 3x3 + Pointwise 1x1) dùng trong họ MobileNet."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


# === SNIPPET: torchvision_backbone_audit | Kiểm toán tham số, tỷ lệ FC và MACs trên Torchvision (weights=None) ===
def measure_params_and_macs(model: nn.Module, input_shape: tuple[int, int, int, int]) -> tuple[int, int]:
    """Đếm tổng tham số và ước lượng số phép nhân-cộng (MACs) của Conv2d và Linear."""
    total_params = sum(p.numel() for p in model.parameters())
    macs = 0
    handles = []

    def conv_hook(mod: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal macs
        _, out_c, out_h, out_w = out.shape
        k_h, k_w = mod.kernel_size
        macs += out_c * out_h * out_w * (mod.in_channels // mod.groups) * k_h * k_w

    def linear_hook(mod: nn.Linear, _inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        nonlocal macs
        macs += mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    model.eval()
    dummy = torch.zeros(input_shape, dtype=torch.float32)
    with torch.no_grad():
        _ = model(dummy)

    for h in handles:
        h.remove()
    return total_params, macs


def audit_torchvision_architectures() -> None:
    """So sánh kích thước tham số, tỷ lệ tầng Fully Connected và MACs giữa các kiến trúc kinh điển và hiện đại."""
    print("\n=== 2. Kiểm toán kiến trúc Torchvision chuẩn ImageNet (weights=None, input 224x224) ===")
    specs = [
        ("AlexNet", lambda: tv_models.alexnet(weights=None), "classifier"),
        ("VGG-11-BN", lambda: tv_models.vgg11_bn(weights=None, init_weights=False), "classifier"),
        ("ResNet-18", lambda: tv_models.resnet18(weights=None), "fc"),
        ("ResNet-50", lambda: tv_models.resnet50(weights=None), "fc"),
        ("MobileNetV2", lambda: tv_models.mobilenet_v2(weights=None), "classifier"),
    ]
    for name, builder, head_attr in specs:
        net = builder()
        total_p, macs = measure_params_and_macs(net, (1, 3, 224, 224))
        head_mod = getattr(net, head_attr)
        head_p = sum(p.numel() for p in head_mod.parameters())
        head_pct = 100.0 * head_p / total_p
        print(
            f"{name:12s} | Params={total_p:11,d} | Head(FC)={head_p:11,d} ({head_pct:5.1f}%) | "
            f"MACs={macs / 1e6:8.1f}M"
        )

    # Kiểm tra nhanh tương thích đầu ra khối InceptionBlock tự viết
    inc = InceptionBlock(in_ch=64, c1=16, c3_reduce=16, c3=32, c5_reduce=8, c5=16, pool_proj=16)
    with torch.no_grad():
        inc_out = inc(torch.zeros(2, 64, 16, 16))
    print(f"InceptionBlock demo: (2, 64, 16, 16) -> {tuple(inc_out.shape)} (16+32+16+16=80 kênh)")


# === SNIPPET: architecture_benchmark_32x32 | Đối chứng 4 kiến trúc CNN trên tập ảnh BGR 32x32 ===
class LeNet5Style(nn.Module):
    """Biến thể LeNet-5 cho ảnh RGB 32x32: tích chập 5x5 + Flatten sang hai tầng FC lớn."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=5, padding=0),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(12, 24, kernel_size=5, padding=0),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24 * 5 * 5, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class VGGMini(nn.Module):
    """Kiến trúc VGG thu gọn: chuỗi tầng 3x3 + BatchNorm + Global Average Pooling."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            VGGBlock(3, 16, num_convs=2),
            VGGBlock(16, 32, num_convs=2),
            VGGBlock(32, 48, num_convs=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(48, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x).flatten(1)
        return self.head(feat)


class ResNetMini(nn.Module):
    """Kiến trúc ResNet thu gọn: Stem 3x3 + 3 chặng ResidualBlock + Global Average Pooling."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
        )
        self.stages = nn.Sequential(
            ResidualBlock(16, 16, stride=1),
            ResidualBlock(16, 32, stride=2),
            ResidualBlock(32, 48, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(48, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stages(self.stem(x)).flatten(1)
        return self.head(feat)


class MobileMini(nn.Module):
    """Kiến trúc kiểu MobileNet dùng Depthwise Separable Conv + Global Average Pooling."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DepthwiseSeparableConv(16, 24, stride=1),
            DepthwiseSeparableConv(24, 32, stride=2),
            DepthwiseSeparableConv(32, 48, stride=2),
            DepthwiseSeparableConv(48, 48, stride=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(48, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.blocks(self.stem(x)).flatten(1)
        return self.head(feat)


def generate_texture_bgr_dataset(
    n_per_class: int = 120,
    img_size: int = 32,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh tập ảnh 32x32 định dạng OpenCV BGR uint8 gồm 4 lớp cấu trúc hình học đa tỷ lệ."""
    rng = np.random.default_rng(seed)
    images = []
    labels = []

    for cls_idx in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            bg = rng.integers(20, 65, size=(3,), dtype=np.int32)
            canvas = np.full((img_size, img_size, 3), bg, dtype=np.float32)
            fg_bgr = (
                int(rng.integers(140, 245)),
                int(rng.integers(110, 235)),
                int(rng.integers(140, 245)),
            )
            step = int(rng.integers(5, 8))
            offset = int(rng.integers(0, step))

            if cls_idx == 0:  # horizontal_bars
                for y in range(offset, img_size, step):
                    cv2.line(canvas, (2, y), (img_size - 3, y), fg_bgr, thickness=2)
            elif cls_idx == 1:  # vertical_bars
                for x in range(offset, img_size, step):
                    cv2.line(canvas, (x, 2), (x, img_size - 3), fg_bgr, thickness=2)
            elif cls_idx == 2:  # concentric_rings
                cx = int(rng.integers(12, 21))
                cy = int(rng.integers(12, 21))
                for rad in (4, 8, 12):
                    cv2.circle(canvas, (cx, cy), rad, fg_bgr, thickness=1, lineType=cv2.LINE_AA)
            else:  # diagonal_cross
                dx = int(rng.integers(-3, 4))
                dy = int(rng.integers(-3, 4))
                cv2.line(canvas, (4 + dx, 4 + dy), (27 + dx, 27 + dy), fg_bgr, thickness=2)
                cv2.line(canvas, (27 + dx, 4 + dy), (4 + dx, 27 + dy), fg_bgr, thickness=2)

            if rng.random() < 0.7:
                canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.9)
            noise = rng.normal(0.0, 28.0, size=canvas.shape).astype(np.float32)
            img_uint8 = np.clip(canvas + noise, 0, 255).astype(np.uint8)
            if rng.random() < 0.2:
                ox, oy = int(rng.integers(4, 20)), int(rng.integers(4, 20))
                img_uint8[oy : oy + 8, ox : ox + 8] = rng.integers(80, 170, size=(3,), dtype=np.uint8)
            images.append(img_uint8)
            labels.append(cls_idx)

    return np.stack(images, axis=0), np.array(labels, dtype=np.int64)


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Tính Macro-F1 từ nhãn thật và nhãn dự đoán."""
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s))


def stratified_split_indices(
    labels: np.ndarray,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chia chỉ số Train/Val/Test phân tầng bằng NumPy."""
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        n_tr = int(len(cls_idx) * train_frac)
        n_va = int(len(cls_idx) * val_frac)
        tr_idx.append(cls_idx[:n_tr])
        va_idx.append(cls_idx[n_tr : n_tr + n_va])
        te_idx.append(cls_idx[n_tr + n_va :])
    return np.concatenate(tr_idx), np.concatenate(va_idx), np.concatenate(te_idx)


def train_and_benchmark() -> None:
    """Huấn luyện và so sánh 4 kiến trúc CNN thu gọn trên tập ảnh 32x32."""
    print("\n=== 3. Đối chứng 4 kiến trúc CNN trên tập ảnh BGR 32x32 (CPU) ===")
    set_seed(SEED)
    x_bgr, y_all = generate_texture_bgr_dataset(n_per_class=80, img_size=32, seed=SEED)
    tr_idx, va_idx, te_idx = stratified_split_indices(y_all, train_frac=0.6, val_frac=0.2, seed=SEED)
    x_tr_bgr, y_tr = x_bgr[tr_idx], y_all[tr_idx]
    x_va_bgr, y_va = x_bgr[va_idx], y_all[va_idx]
    x_te_bgr, y_te = x_bgr[te_idx], y_all[te_idx]

    x_tr_rgb_01 = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in x_tr_bgr], axis=0).astype(np.float32) / 255.0
    train_mean = x_tr_rgb_01.mean(axis=(0, 1, 2))
    train_std = x_tr_rgb_01.std(axis=(0, 1, 2))

    x_tr = torch.from_numpy(bgr_uint8_to_nchw_float32(x_tr_bgr, mean=train_mean, std=train_std))
    x_va = torch.from_numpy(bgr_uint8_to_nchw_float32(x_va_bgr, mean=train_mean, std=train_std))
    x_te = torch.from_numpy(bgr_uint8_to_nchw_float32(x_te_bgr, mean=train_mean, std=train_std))
    y_tr_t = torch.from_numpy(y_tr)

    print(f"Dataset split: Train={tuple(x_tr.shape)}, Val={tuple(x_va.shape)}, Test={tuple(x_te.shape)}")

    architectures: list[tuple[str, type[nn.Module]]] = [
        ("LeNet5Style", LeNet5Style),
        ("VGGMini", VGGMini),
        ("ResNetMini", ResNetMini),
        ("MobileMini", MobileMini),
    ]
    criterion = nn.CrossEntropyLoss()
    batch_size = 64
    epochs = 8

    for arch_name, cls in architectures:
        set_seed(SEED)
        model = cls(num_classes=len(CLASS_NAMES))
        params, macs = measure_params_and_macs(model, (1, 3, 32, 32))
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)

        best_val = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        t0 = time.perf_counter()

        for _ in range(epochs):
            model.train()
            perm = torch.randperm(x_tr.size(0))
            for start in range(0, x_tr.size(0), batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                loss = criterion(model(x_tr[idx]), y_tr_t[idx])
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_preds = model(x_va).argmax(dim=1).numpy()
            val_acc = float(np.mean(val_preds == y_va))
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        train_sec = time.perf_counter() - t0
        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            test_preds = model(x_te).argmax(dim=1).numpy()
        test_acc = float(np.mean(test_preds == y_te))
        test_f1 = macro_f1_score(y_te, test_preds, len(CLASS_NAMES))

        print(
            f"{arch_name:12s} | Params={params:7,d} | MACs={macs / 1e6:5.2f}M | "
            f"Time={train_sec:4.2f}s | ValAcc={best_val:.4f} | TestAcc={test_acc:.4f} | MacroF1={test_f1:.4f}"
        )


def main() -> None:
    verify_5x5_hand_worked_examples()
    audit_torchvision_architectures()
    train_and_benchmark()


if __name__ == "__main__":
    main()
