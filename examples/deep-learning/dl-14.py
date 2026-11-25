"""DL-14: Mạng tích chập (Convolutional Neural Networks) từ NumPy đến PyTorch."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU.

    Lưu ý: PyTorch không đảm bảo tái lập tuyệt đối 100% giữa các phiên bản
    hoặc khi chuyển đổi giữa các backend phần cứng khác nhau (CPU so với GPU).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: conv2d_scratch | Cài đặt Conv2D đa kênh và MaxPool2D từ đầu bằng NumPy ===
def compute_conv_output_size(
    size_in: int,
    kernel_size: int,
    padding: int = 0,
    stride: int = 1,
    dilation: int = 1,
) -> int:
    """Tính kích thước không gian đầu ra cho tích chập hoặc pooling 1 chiều."""
    if size_in <= 0 or kernel_size <= 0 or padding < 0 or stride <= 0 or dilation <= 0:
        raise ValueError("Tham số kích thước phải thỏa mãn size_in, kernel_size, stride, dilation > 0 và padding >= 0.")
    effective_kernel = dilation * (kernel_size - 1) + 1
    out_size = (size_in + 2 * padding - effective_kernel) // stride + 1
    if out_size <= 0:
        raise ValueError("Kích thước đầu ra <= 0; hãy giảm kernel_size/stride hoặc tăng padding.")
    return out_size


def conv2d_nchw_numpy(
    X: np.ndarray,
    W: np.ndarray,
    b: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Tính tích chập 2D (cross-correlation) đa kênh trên tensor (N, C_in, H, W_in)."""
    x_arr = np.asarray(X, dtype=np.float64)
    w_arr = np.asarray(W, dtype=np.float64)
    if x_arr.ndim != 4 or w_arr.ndim != 4:
        raise ValueError("X phải có dạng (N, C_in, H, W_in) và W phải có dạng (C_out, C_in, K_h, K_w).")

    n_batch, c_in, h_in, w_in = x_arr.shape
    c_out, w_c_in, k_h, k_w = w_arr.shape
    if c_in != w_c_in:
        raise ValueError(f"Số kênh đầu vào không khớp: X có {c_in} kênh, W có {w_c_in} kênh.")
    if b is not None:
        b_arr = np.asarray(b, dtype=np.float64)
        if b_arr.shape != (c_out,):
            raise ValueError(f"Vector bias b phải có kích thước ({c_out},).")
    else:
        b_arr = None

    h_out = compute_conv_output_size(h_in, k_h, padding=padding, stride=stride)
    w_out = compute_conv_output_size(w_in, k_w, padding=padding, stride=stride)

    # Chỉ đệm số 0 theo hai trục không gian (H, W), giữ nguyên trục batch N và kênh C_in
    if padding > 0:
        x_padded = np.pad(
            x_arr,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
            constant_values=0.0,
        )
    else:
        x_padded = x_arr

    out = np.zeros((n_batch, c_out, h_out, w_out), dtype=np.float64)
    for oh in range(h_out):
        h_start = oh * stride
        for ow in range(w_out):
            w_start = ow * stride
            patch = x_padded[:, :, h_start : h_start + k_h, w_start : w_start + k_w]
            # Tổng tích từng phần tử trên (C_in, K_h, K_w) để tạo C_out bản đồ đặc trưng
            out[:, :, oh, ow] = np.einsum("nchw,ochw->no", patch, w_arr)

    if b_arr is not None:
        out += b_arr.reshape(1, c_out, 1, 1)
    return out


def maxpool2d_nchw_numpy(
    X: np.ndarray,
    kernel_size: int = 2,
    stride: int = 2,
    padding: int = 0,
) -> np.ndarray:
    """Tính Max Pooling 2D độc lập trên từng kênh cho tensor (N, C, H, W)."""
    x_arr = np.asarray(X, dtype=np.float64)
    if x_arr.ndim != 4:
        raise ValueError("X phải là tensor 4 chiều dạng (N, C, H, W).")

    n_batch, channels, h_in, w_in = x_arr.shape
    h_out = compute_conv_output_size(h_in, kernel_size, padding=padding, stride=stride)
    w_out = compute_conv_output_size(w_in, kernel_size, padding=padding, stride=stride)

    # Đệm -inf cho MaxPool để phần đệm không bao giờ thắng giá trị cực đại thật
    if padding > 0:
        x_padded = np.pad(
            x_arr,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
            constant_values=-np.inf,
        )
    else:
        x_padded = x_arr

    out = np.zeros((n_batch, channels, h_out, w_out), dtype=np.float64)
    for oh in range(h_out):
        h_start = oh * stride
        for ow in range(w_out):
            w_start = ow * stride
            window = x_padded[:, :, h_start : h_start + kernel_size, w_start : w_start + kernel_size]
            out[:, :, oh, ow] = np.max(window, axis=(2, 3))
    return out


def verify_scratch_against_pytorch() -> None:
    """Đối chiếu ví dụ tính bằng tay và kiểm chứng NumPy với F.conv2d / F.max_pool2d."""
    print("=== 1. Ví dụ tính bằng tay và đối chiếu Conv2D / MaxPool2D ===")
    x_hand = np.array(
        [
            [
                [
                    [1.0, 2.0, 0.0, 3.0],
                    [4.0, 1.0, 2.0, 1.0],
                    [0.0, 3.0, 1.0, 2.0],
                    [2.0, 1.0, 0.0, 1.0],
                ]
            ]
        ],
        dtype=np.float64,
    )
    w_hand = np.array([[[[1.0, 0.0], [-1.0, 2.0]]]], dtype=np.float64)
    b_hand = np.array([1.0], dtype=np.float64)

    conv_hand = conv2d_nchw_numpy(x_hand, w_hand, b=b_hand, stride=1, padding=0)
    relu_hand = np.maximum(0.0, conv_hand)
    pool_hand = maxpool2d_nchw_numpy(relu_hand, kernel_size=2, stride=1, padding=0)

    print("Conv2D tính tay (1, 1, 3, 3):", conv_hand[0, 0].astype(int).tolist())
    print("MaxPool2D 2x2 stride=1 (1, 1, 2, 2):", pool_hand[0, 0].astype(int).tolist())

    rng = set_seed(SEED)
    x_rand = rng.normal(size=(2, 3, 7, 7))
    w_rand = rng.normal(size=(4, 3, 3, 3))
    b_rand = rng.normal(size=(4,))

    out_np = conv2d_nchw_numpy(x_rand, w_rand, b=b_rand, stride=2, padding=1)
    out_pt = F.conv2d(
        torch.from_numpy(x_rand),
        torch.from_numpy(w_rand),
        bias=torch.from_numpy(b_rand),
        stride=2,
        padding=1,
    ).numpy()

    pool_np = maxpool2d_nchw_numpy(out_np, kernel_size=2, stride=2, padding=0)
    pool_pt = F.max_pool2d(torch.from_numpy(out_np), kernel_size=2, stride=2, padding=0).numpy()

    print(
        f"Kiểm chứng đa kênh (2,3,7,7) -> Conv {out_np.shape} -> Pool {pool_np.shape} | "
        f"Sai lệch max Conv={np.max(np.abs(out_np - out_pt)):.2e}, "
        f"Pool={np.max(np.abs(pool_np - pool_pt)):.2e}"
    )


# === SNIPPET: receptive_field_and_params | Phân tích vùng cảm thụ, số tham số và tích chập 1x1 ===
def receptive_field_trace(layers: list[tuple[str, int, int, int]]) -> list[tuple[str, int, int, int]]:
    """Theo dõi kích thước bản đồ đặc trưng, vùng cảm thụ (RF) và bước nhảy (jump).

    Mỗi phần tử trong layers có dạng (ten_lop, kernel_size, stride, padding).
    """
    rf = 1
    jump = 1
    spatial = 32
    trace: list[tuple[str, int, int, int]] = []
    for name, kernel, stride, padding in layers:
        spatial = compute_conv_output_size(spatial, kernel, padding=padding, stride=stride)
        rf = rf + (kernel - 1) * jump
        jump = jump * stride
        trace.append((name, spatial, rf, jump))
    return trace


def inspect_inductive_bias_and_1x1() -> None:
    """So sánh số tham số MLP vs CNN, theo dõi vùng cảm thụ và tác dụng của Conv 1x1."""
    print("\n=== 2. Số tham số, vùng cảm thụ và tích chập 1x1 ===")
    # Ảnh RGB 32x32 đầu vào: (N, 3, 32, 32)
    mlp_first_layer = nn.Linear(3 * 32 * 32, 128)
    cnn_first_layer = nn.Conv2d(3, 128, kernel_size=3, padding=1)
    mlp_params = sum(p.numel() for p in mlp_first_layer.parameters())
    cnn_params = sum(p.numel() for p in cnn_first_layer.parameters())
    print(f"Số tham số tầng đầu (ảnh 3x32x32 -> 128 kênh): MLP={mlp_params:,} | CNN 3x3={cnn_params:,}")
    print(f"Tỷ lệ tiết kiệm tham số: {mlp_params / cnn_params:.2f}x")

    arch = [
        ("Conv1 (3x3, s=1, p=1)", 3, 1, 1),
        ("Conv2 (3x3, s=1, p=1)", 3, 1, 1),
        ("MaxPool (2x2, s=2, p=0)", 2, 2, 0),
        ("Conv3 (3x3, s=1, p=1)", 3, 1, 1),
        ("MaxPool (2x2, s=2, p=0)", 2, 2, 0),
    ]
    print("Hành trình kích thước và vùng cảm thụ từ ảnh 32x32:")
    for name, sp, rf, jp in receptive_field_trace(arch):
        print(f"  {name:24s} -> H=W={sp:2d} | Receptive Field={rf:2d}x{rf:2d} | Jump={jp}")

    # Tích chập 1x1 giúp nén số kênh từ 64 xuống 16 mà vẫn giữ nguyên (H, W)
    feat = torch.randn(4, 64, 16, 16)
    bottleneck_1x1 = nn.Conv2d(64, 16, kernel_size=1, bias=False)
    compressed = bottleneck_1x1(feat)
    print(
        f"Conv 1x1 nén kênh: {tuple(feat.shape)} -> {tuple(compressed.shape)} "
        f"(params={sum(p.numel() for p in bottleneck_1x1.parameters())})"
    )


# === SNIPPET: cnn_training_eval | Huấn luyện CNN phân loại chữ số viết tay trên CPU ===
class DigitCNN(nn.Module):
    """Mạng CNN gọn nhẹ phân loại ảnh chữ số (N, 1, 8, 8) thành 10 lớp logits."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        # Đặt bias=False trước BatchNorm2d vì thành phần beta của BatchNorm đã thay thế bias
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
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về raw logits kích thước (N, 10) để truyền thẳng vào CrossEntropyLoss."""
        x = self.features(x)
        return self.classifier(x)


class DigitMLP(nn.Module):
    """Mạng MLP đối chứng làm phẳng trực tiếp ảnh (N, 1, 8, 8) thành vector (N, 64)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_accuracy(model: nn.Module, x_tensor: torch.Tensor, y_tensor: torch.Tensor) -> tuple[float, float]:
    """Đánh giá loss và accuracy ở chế độ eval() với torch.no_grad()."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        logits = model(x_tensor)
        loss = float(criterion(logits, y_tensor).item())
        acc = float((logits.argmax(dim=1) == y_tensor).float().mean().item())
    return loss, acc


def train_and_compare_cnn_vs_mlp() -> None:
    """Huấn luyện CNN và MLP trên tập load_digits, kiểm tra độ bền khi ảnh bị dịch 1 pixel."""
    print("\n=== 3. Huấn luyện DigitCNN vs DigitMLP trên sklearn.datasets.load_digits ===")
    set_seed(SEED)
    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float32)  # Chuẩn hóa về [0, 1]
    labels = digits.target.astype(np.int64)

    x_train_np, x_val_np, y_train_np, y_val_np = train_test_split(
        images, labels, test_size=0.2, stratify=labels, random_state=SEED
    )

    # Thêm trục kênh C=1 để tạo tensor (N, 1, 8, 8) chuẩn PyTorch
    x_train = torch.from_numpy(x_train_np).unsqueeze(1)
    y_train = torch.from_numpy(y_train_np)
    x_val = torch.from_numpy(x_val_np).unsqueeze(1)
    y_val = torch.from_numpy(y_val_np)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)

    results: dict[str, tuple[nn.Module, float, float]] = {}
    for name, builder in [("DigitCNN", DigitCNN), ("DigitMLP", DigitMLP)]:
        torch.manual_seed(SEED)
        model = builder()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(1, 26):
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

        val_loss, val_acc = evaluate_accuracy(model, x_val, y_val)
        n_params = sum(p.numel() for p in model.parameters())
        results[name] = (model, val_loss, val_acc)
        print(f"{name:8s} | params={n_params:5d} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

    # Kiểm tra độ bền khi dịch chuyển toàn bộ ảnh validation sang phải 1 pixel (zero-padding bên trái)
    x_val_shifted = torch.zeros_like(x_val)
    x_val_shifted[:, :, :, 1:] = x_val[:, :, :, :-1]
    print("Kiểm tra khi dịch ảnh validation sang phải 1 pixel:")
    for name, (model, _, clean_acc) in results.items():
        _, shift_acc = evaluate_accuracy(model, x_val_shifted, y_val)
        print(f"  {name:8s} | clean_acc={clean_acc:.4f} -> shifted_acc={shift_acc:.4f} (giảm {clean_acc - shift_acc:.4f})")


def main() -> None:
    verify_scratch_against_pytorch()
    inspect_inductive_bias_and_1x1()
    train_and_compare_cnn_vs_mlp()


if __name__ == "__main__":
    main()
