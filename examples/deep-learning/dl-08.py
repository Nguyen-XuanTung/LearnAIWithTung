"""DL-08: PyTorch căn bản - Tensor, Autograd, nn.Module và DataLoader."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Cố định seed cho NumPy và PyTorch trên CPU để dễ tái lập kết quả."""
    rng = np.random.default_rng(seed)
    # Lưu ý: torch.manual_seed cố định bộ sinh ngẫu nhiên CPU hiện tại,
    # nhưng tính tất định tuyệt đối giữa các backend hoặc GPU khác nhau không được đảm bảo.
    torch.manual_seed(seed)
    return rng


# === SNIPPET: tensor_shapes_bridge | Tensor PyTorch, cầu nối NumPy và các quy ước shape ===
def inspect_tensors_and_shapes() -> None:
    """Minh họa kiểu dữ liệu mặc định, chia sẻ bộ nhớ với NumPy và biến đổi shape."""
    print("=== 1. Tensor PyTorch, kiểu dữ liệu và cầu nối NumPy ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị thực thi hiện tại: {device}")

    np_arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # Mặc định float64
    t_default = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # Mặc định float32
    t_shared = torch.from_numpy(np_arr)  # Dùng chung vùng nhớ CPU với np_arr (zero-copy)

    print(f"NumPy dtype: {np_arr.dtype} | torch.tensor dtype: {t_default.dtype}")
    print(f"torch.from_numpy dtype: {t_shared.dtype} | shape: {tuple(t_shared.shape)}")

    # Sửa np_arr làm t_shared thay đổi theo nếu không gọi .clone()
    t_cloned = t_shared.clone()
    np_arr[0, 0] = 99.0
    print(f"Sau khi sửa np_arr[0,0]=99 -> t_shared[0,0]={t_shared[0, 0].item():.1f}, t_cloned[0,0]={t_cloned[0, 0].item():.1f}")

    # Biến đổi chiều và Broadcasting trên các chuẩn Tensor trong Deep Learning
    # 1) Bảng dữ liệu (N, d)
    batch_tabular = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    col_mean = batch_tabular.mean(dim=0, keepdim=True)  # shape (1, 3)
    centered = batch_tabular - col_mean  # Broadcasting (4, 3) - (1, 3)
    print(f"Bảng (N, d): {tuple(batch_tabular.shape)}, mean shape: {tuple(col_mean.shape)}, centered shape: {tuple(centered.shape)}")

    # 2) Ảnh màu từ quy ước NumPy/OpenCV (H, W, C) sang batch PyTorch (N, C, H, W)
    img_hwc = torch.zeros((8, 8, 3), dtype=torch.float32)
    img_nchw = img_hwc.permute(2, 0, 1).unsqueeze(0)
    print(f"Ảnh đơn (H, W, C): {tuple(img_hwc.shape)} -> Batch PyTorch (N, C, H, W): {tuple(img_nchw.shape)}")

    # 3) Chuỗi văn bản / Attention (N, T, d_model)
    seq_tensor = torch.randn(2, 5, 16)
    # nn.Linear nhận trực tiếp tensor 3D (N, T, d_model); chỉ duỗi về 2D (-1, d_model) khi cần đầu vào 2D
    seq_flat = seq_tensor.reshape(-1, 16)
    print(f"Chuỗi (N, T, d_model): {tuple(seq_tensor.shape)} -> Duỗi 2D tùy chọn cho tác vụ bảng: {tuple(seq_flat.shape)}")


# === SNIPPET: autograd_graph_and_hand | Đồ thị tính toán Autograd và ví dụ tính bằng tay ===
def verify_autograd_and_hand_example() -> None:
    """Kiểm chứng đồ thị động Autograd, ví dụ tính tay và cơ chế cộng dồn gradient."""
    print("\n=== 2. Đồ thị tính toán Autograd và đối chiếu ví dụ tính tay ===")

    # Tái hiện chính xác ví dụ tính tay: Linear(2, 1) + MSELoss trên batch N = 2
    X = torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=torch.float32)
    y = torch.tensor([[0.0], [1.0]], dtype=torch.float32)

    layer = nn.Linear(2, 1)
    # Gán trọng số cố định không theo dõi gradient trong bước khởi tạo
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5, -1.0]], dtype=torch.float32))
        layer.bias.copy_(torch.tensor([0.2], dtype=torch.float32))

    y_hat = layer(X)
    criterion = nn.MSELoss(reduction="mean")
    loss = criterion(y_hat, y)

    print(f"y_hat = {np.round(y_hat.detach().squeeze().numpy().astype(np.float64), 6).tolist()} | grad_fn của y_hat: {type(y_hat.grad_fn).__name__}")
    print(f"Loss = {loss.item():.6f} | grad_fn của loss: {type(loss.grad_fn).__name__}")
    print(f"layer.weight.is_leaf = {layer.weight.is_leaf} | y_hat.is_leaf = {y_hat.is_leaf}")

    loss.backward()
    print(f"grad_W (shape {tuple(layer.weight.grad.shape)}): {np.round(layer.weight.grad.numpy().astype(np.float64), 6).tolist()}")
    print(f"grad_b (shape {tuple(layer.bias.grad.shape)}): {np.round(layer.bias.grad.numpy().astype(np.float64), 6).tolist()}")

    # Minh họa cộng dồn gradient nếu quên gọi zero_grad()
    loss_second = criterion(layer(X), y)
    loss_second.backward()
    print(f"Nếu quên zero_grad(), grad_W sau lượt 2 cộng dồn thành: {np.round(layer.weight.grad.numpy().astype(np.float64), 6).tolist()}")

    # Khôi phục đúng 1 bước SGD lr = 0.1 như tính tay
    layer.zero_grad()
    loss_clean = criterion(layer(X), y)
    loss_clean.backward()
    lr = 0.1
    with torch.no_grad():
        layer.weight -= lr * layer.weight.grad
        layer.bias -= lr * layer.bias.grad
    print(
        f"Sau 1 bước SGD (lr=0.1): W_new={np.round(layer.weight.detach().numpy().astype(np.float64), 6).tolist()}, "
        f"b_new={np.round(layer.bias.detach().numpy().astype(np.float64), 6).tolist()}"
    )

    # So sánh kích thước đồ thị khi có và không có torch.no_grad()
    with torch.no_grad():
        y_infer = layer(X)
    print(f"Suy luận trong torch.no_grad(): y_infer.requires_grad={y_infer.requires_grad}, grad_fn={y_infer.grad_fn}")


# === SNIPPET: nn_module_and_dataloader | Định nghĩa nn.Module, kiểm tra tham số và DataLoader ===
class TabularMLP(nn.Module):
    """Mạng MLP 2 lớp nhận batch (N, in_dim) và trả về raw logits (N, num_classes)."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        if in_dim <= 0 or hidden_dim <= 0 or num_classes < 2:
            raise ValueError("Số chiều đầu vào, tầng ẩn phải > 0 và số lớp >= 2.")
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Trả về raw logits (chưa qua Softmax) để tương thích trực tiếp với nn.CrossEntropyLoss
        return self.net(x)


def inspect_module_and_dataloader() -> None:
    """Kiểm tra tham số nn.Module, luồng shape và cách DataLoader chia mini-batch."""
    print("\n=== 3. Khám phá nn.Module, tham số và DataLoader ===")
    model = TabularMLP(in_dim=4, hidden_dim=16, num_classes=3)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for name, param in model.named_parameters():
        print(f"Tham số {name:<14} | shape={str(tuple(param.shape)):<10} | numel={param.numel()}")
    print(f"Tổng số tham số học được: {total_params}")

    # Kiểm tra shape trên batch bảng, ảnh và chuỗi
    sample_tab = torch.randn(8, 4)
    out_tab = model(sample_tab)
    conv = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, padding=1)
    sample_img = torch.randn(4, 3, 16, 16)
    out_img = conv(sample_img)
    proj = nn.Linear(16, 8)
    sample_seq = torch.randn(4, 5, 16)
    out_seq = proj(sample_seq)
    print(
        f"Luồng shape -> Tabular: {tuple(sample_tab.shape)}->{tuple(out_tab.shape)} | "
        f"CNN: {tuple(sample_img.shape)}->{tuple(out_img.shape)} | "
        f"Sequence: {tuple(sample_seq.shape)}->{tuple(out_seq.shape)}"
    )

    dummy_X = torch.randn(100, 4)
    dummy_y = torch.randint(0, 3, (100,))
    loader = DataLoader(TensorDataset(dummy_X, dummy_y), batch_size=32, shuffle=True)
    batch_shapes = [(tuple(bx.shape), tuple(by.shape)) for bx, by in loader]
    print(f"DataLoader 100 mẫu, batch_size=32 -> {len(batch_shapes)} mini-batch: {batch_shapes}")


# === SNIPPET: pytorch_training_demo | Huấn luyện phân loại 3 lớp hoàn chỉnh bằng PyTorch ===
def run_classification_demo(rng: np.random.Generator) -> None:
    """Huấn luyện TabularMLP phân loại 3 lớp phi tuyến bằng DataLoader và Adam trên CPU."""
    print("\n=== 4. Huấn luyện hoàn chỉnh mô hình phân loại 3 lớp bằng PyTorch ===")
    n_per_class = 100
    angles = rng.uniform(0.0, 2.0 * np.pi, size=(3, n_per_class))
    radii = np.array([1.0, 2.2, 3.4])[:, None] + rng.normal(0.0, 0.25, size=(3, n_per_class))

    X_list, y_list = [], []
    for cls_idx in range(3):
        x1 = radii[cls_idx] * np.cos(angles[cls_idx])
        x2 = radii[cls_idx] * np.sin(angles[cls_idx])
        x3 = x1 ** 2 + x2 ** 2
        x4 = x1 * x2
        X_list.append(np.column_stack([x1, x2, x3, x4]))
        y_list.append(np.full(n_per_class, cls_idx, dtype=np.int64))

    X_all = np.vstack(X_list).astype(np.float32)
    y_all = np.concatenate(y_list)

    # Chia train/test 80/20 và chuẩn hóa chỉ theo thống kê tập train để tránh rò rỉ dữ liệu
    perm = rng.permutation(len(X_all))
    split = int(0.8 * len(X_all))
    train_idx, test_idx = perm[:split], perm[split:]
    mean = X_all[train_idx].mean(axis=0, keepdims=True)
    std = X_all[train_idx].std(axis=0, keepdims=True) + 1e-6

    X_train = torch.from_numpy((X_all[train_idx] - mean) / std)
    y_train = torch.from_numpy(y_all[train_idx])
    X_test = torch.from_numpy((X_all[test_idx] - mean) / std)
    y_test = torch.from_numpy(y_all[test_idx])

    torch.manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

    model = TabularMLP(in_dim=4, hidden_dim=24, num_classes=3)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    for epoch in range(1, 41):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * bx.size(0)

        if epoch in (1, 10, 20, 40):
            avg_loss = running_loss / len(X_train)
            model.eval()
            with torch.no_grad():
                train_acc = (model(X_train).argmax(dim=1) == y_train).float().mean().item()
                test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
            print(f"Epoch {epoch:02d} | train_loss={avg_loss:.4f} | train_acc={train_acc:.4f} | test_acc={test_acc:.4f}")


def main() -> None:
    rng = set_seed(SEED)
    inspect_tensors_and_shapes()
    verify_autograd_and_hand_example()
    inspect_module_and_dataloader()
    run_classification_demo(rng)


if __name__ == "__main__":
    main()
