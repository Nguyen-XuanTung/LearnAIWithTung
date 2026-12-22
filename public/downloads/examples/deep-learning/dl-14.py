"""DL-14: CNN thực hành với PyTorch (Conv2d, MaxPool2d, AdaptiveAvgPool2d và Digits)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: conv_by_hand | Tích chập và max pooling trên ảnh 6x6 có một cạnh dọc ===
def conv_by_hand() -> None:
    """Một bộ lọc cạnh dọc 3x3 trượt trên ảnh 6x6, rồi max pooling 2x2; ảnh dịch 1 pixel để so sánh."""
    print("=== 1. Tích chập và pooling tính tay ===")
    kernel = torch.tensor([[-1.0, 0.0, 1.0]] * 3).view(1, 1, 3, 3)
    for title, start in (("Ảnh gốc, cạnh giữa cột 2 và 3", 3), ("Ảnh dịch phải 1 pixel", 4)):
        img = torch.zeros(1, 1, 6, 6)
        img[..., start:] = 9.0
        fmap = F.conv2d(img, kernel)  # không padding: 6 - 3 + 1 = 4
        pooled = F.max_pool2d(fmap, kernel_size=2)
        print(f"{title}: hàng đầu ảnh={img[0, 0, 0].int().tolist()}")
        print(f"  Conv 3x3 -> {tuple(fmap.shape)}, mọi hàng = {fmap[0, 0, 0].int().tolist()}")
        print(f"  MaxPool 2x2 -> {tuple(pooled.shape)}, mọi hàng = {pooled[0, 0, 0].int().tolist()}")


# === SNIPPET: conv_shapes_and_receptive_field | Theo dõi shape (N, C, H, W), Conv 1x1 và vùng cảm thụ ===
def compute_conv_out(size_in: int, kernel: int, padding: int = 0, stride: int = 1) -> int:
    """Công thức sàn nguyên tính H_out = floor((H_in + 2P - K) / S) + 1."""
    return (size_in + 2 * padding - kernel) // stride + 1


def inspect_cnn_shapes_and_params() -> None:
    """Kiểm chứng shape qua Conv2d/MaxPool2d/AdaptiveAvgPool2d và so sánh tham số với MLP."""
    print("\n=== 2. Luồng shape (N, C, H, W), Conv 1x1 và so sánh tham số MLP vs CNN ===")
    torch.manual_seed(SEED)

    # Ảnh RGB 32x32 đầu vào -> tầng đầu 128 kênh
    mlp_first = nn.Linear(3 * 32 * 32, 128)
    cnn_first = nn.Conv2d(3, 128, kernel_size=3, padding=1)
    mlp_p = sum(p.numel() for p in mlp_first.parameters())
    cnn_p = sum(p.numel() for p in cnn_first.parameters())
    print(f"Tầng đầu ảnh 3x32x32 -> 128 đặc trưng: MLP={mlp_p:,} params | Conv2d 3x3={cnn_p:,} params (tiết kiệm {mlp_p/cnn_p:.1f}x)")

    x_img = torch.randn(4, 3, 32, 32)
    conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
    pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
    conv_1x1 = nn.Conv2d(16, 8, kernel_size=1, bias=False)
    gap = nn.AdaptiveAvgPool2d((1, 1))

    h1 = conv1(x_img)
    h2 = pool1(h1)
    h3 = conv_1x1(h2)
    h4 = gap(h3)
    print(
        f"Shape trace: input={tuple(x_img.shape)} -> Conv3x3(p=1)={tuple(h1.shape)} -> "
        f"MaxPool(2)={tuple(h2.shape)} -> Conv1x1={tuple(h3.shape)} -> GAP={tuple(h4.shape)}"
    )

    # Vùng cảm thụ (Receptive Field) từ ảnh 32x32
    rf, jump, spatial = 1, 1, 32
    for name, k, s, p in [
        ("Conv1(3x3, s=1, p=1)", 3, 1, 1),
        ("Conv2(3x3, s=1, p=1)", 3, 1, 1),
        ("MaxPool(2x2, s=2)", 2, 2, 0),
        ("Conv3(3x3, s=1, p=1)", 3, 1, 1),
    ]:
        spatial = compute_conv_out(spatial, k, p, s)
        rf = rf + (k - 1) * jump
        jump = jump * s
        print(f"  {name:<22} -> H=W={spatial:2d} | ReceptiveField={rf:2d}x{rf:2d} | jump={jump}")


# === SNIPPET: digit_cnn_vs_mlp | Huấn luyện DigitCNN vs DigitMLP trên load_digits (N, 1, 8, 8) ===
class DigitCNN(nn.Module):
    """CNN gọn nhẹ dùng Conv2d(bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d -> GAP."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.classifier(torch.flatten(feat, start_dim=1))


class DigitMLP(nn.Module):
    """MLP đối chứng ép phẳng ảnh (N, 1, 8, 8) thành (N, 64)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_and_compare_digits() -> dict[str, object]:
    """So sánh DigitMLP và DigitCNN trên ảnh gốc và ảnh dịch phải 1 pixel."""
    print("\n=== 3. Huấn luyện DigitCNN vs DigitMLP trên load_digits (N, 1, 8, 8) ===")
    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float32)[:, None, :, :]  # (1797, 1, 8, 8)
    labels = digits.target.astype(np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(images, labels, test_size=0.20, stratify=labels, random_state=SEED)
    X_tr_t, y_tr_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    X_te_t, y_te_t = torch.from_numpy(X_te), torch.from_numpy(y_te)

    X_te_shift = np.zeros_like(X_te)
    X_te_shift[:, :, :, 1:] = X_te[:, :, :, :-1]
    X_te_shift_t = torch.from_numpy(X_te_shift)

    probe = DigitCNN()
    shapes = [tuple(X_te_t[:1].shape)]
    for idx in (2, 3, 6, 7):  # sau ReLU 1, MaxPool, ReLU 2, AdaptiveAvgPool
        shapes.append(tuple(probe.features[: idx + 1](X_te_t[:1]).shape))
    shapes.append(tuple(probe(X_te_t[:1]).shape))
    print("Shape trong DigitCNN: " + " -> ".join(str(sh) for sh in shapes))

    criterion = nn.CrossEntropyLoss()
    models: dict[str, nn.Module] = {}
    for name, builder in [("DigitMLP", DigitMLP), ("DigitCNN", DigitCNN)]:
        torch.manual_seed(SEED)
        loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=64, shuffle=True)
        model = builder(num_classes=10)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)

        for _ in range(18):
            model.train()
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                criterion(model(bx), by).backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            acc_orig = float((model(X_te_t).argmax(dim=1) == y_te_t).float().mean().item())
            acc_shift = float((model(X_te_shift_t).argmax(dim=1) == y_te_t).float().mean().item())
        n_params = sum(p.numel() for p in model.parameters())
        # Hai dòng riêng: số trên ảnh gốc của CNN lệch một hai ảnh giữa các máy
        print(f"  {name:<8} (params={n_params:5d}) | Test gốc={acc_orig:.4f}")
        print(f"  {name:<8} trên ảnh dịch phải 1 pixel: {acc_shift:.4f}")
        models[name] = model

    # Minh họa suy luận chuẩn 1 ảnh đơn lẻ (H, W, C) -> (1, C, H, W)
    single_hwc = np.transpose(X_te[0], (1, 2, 0))  # (8, 8, 1)
    single_nchw = torch.from_numpy(single_hwc).permute(2, 0, 1).unsqueeze(0).float()
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(single_nchw), dim=-1)[0]
    print("\n=== 4. Suy luận 1 ảnh đơn lẻ ===")
    print(f"Ảnh (H, W, C)={single_hwc.shape} -> PyTorch={tuple(single_nchw.shape)} | Dự đoán={int(probs.argmax().item())} | Nhãn thật={int(y_te[0])}")
    print(f"Xác suất của lớp dự đoán: {float(probs.max().item()):.4f}")
    return {"models": models, "X_te": X_te, "y_te": y_te}


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    set_seed(SEED)
    conv_by_hand()
    inspect_cnn_shapes_and_params()
    train_and_compare_digits()


if __name__ == "__main__":
    main()
