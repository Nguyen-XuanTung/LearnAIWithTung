"""DL-03: Mạng Multilayer Perceptron (MLP) bằng NumPy từ đầu và PyTorch."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
from torch import nn

SEED = 42


# === SNIPPET: scratch | MLP 2 lớp giải bài toán XOR bằng NumPy (Từ đầu) ===
def relu(z: np.ndarray) -> np.ndarray:
    """Hàm kích hoạt ReLU giữ nguyên giá trị dương và đưa giá trị âm về 0."""
    return np.maximum(0.0, z)


def mlp_forward_numpy(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    use_activation: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Lan truyền xuôi MLP 1 lớp ẩn theo quy ước batch (N, d).

    Lý do giữ tùy chọn `use_activation`: để kiểm chứng trực tiếp rằng khi bỏ
    hàm kích hoạt phi tuyến, hai lớp tuyến tính liên tiếp sẽ sụp đổ về đúng
    một phép biến đổi tuyến tính duy nhất.
    """
    if X.ndim != 2:
        raise ValueError("X phải là ma trận 2 chiều có shape (N, d).")

    # Bước 1: Tính đầu vào trước kích hoạt Z1 có shape (N, h)
    z1 = X @ W1 + b1

    # Bước 2: Áp dụng phi tuyến theo từng phần tử để phá vỡ tính tuyến tính
    h = relu(z1) if use_activation else z1

    # Bước 3: Tính đầu ra lớp cuối có shape (N, K)
    y_hat = h @ W2 + b2
    return h, y_hat


def verify_linear_collapse(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> float:
    """Chứng minh bằng số học rằng MLP không kích hoạt tương đương 1 lớp tuyến tính."""
    _, y_two_linear = mlp_forward_numpy(X, W1, b1, W2, b2, use_activation=False)

    # Gộp trực tiếp hai phép biến đổi affine thành một cặp (W_eq, b_eq)
    W_eq = W1 @ W2
    b_eq = b1 @ W2 + b2
    y_single_linear = X @ W_eq + b_eq
    return float(np.max(np.abs(y_two_linear - y_single_linear)))


# === SNIPPET: pytorch | Xây dựng MLP, kiểm tra Tensor Shape và huấn luyện trên PyTorch ===
class SimpleMLP(nn.Module):
    """Mạng MLP 1 lớp ẩn cho dữ liệu vector (N, d) hoặc ảnh đã làm phẳng."""

    def __init__(self, in_features: int, hidden_dim: int, out_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số có thể học được (weight và bias) trong mô hình."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def inspect_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Kiểm tra quy ước kích thước tensor phổ biến khi đi qua lớp tuyến tính và MLP."""
    torch.manual_seed(SEED)

    # 1. Dữ liệu dạng bảng: (N, d)
    x_tab = torch.randn(8, 4)
    mlp_tab = SimpleMLP(in_features=4, hidden_dim=6, out_features=2)
    out_tab = mlp_tab(x_tab)

    # 2. Batch ảnh 2D: (N, C, H, W) cần làm phẳng thành (N, C * H * W) trước khi qua nn.Linear
    x_img = torch.randn(8, 1, 28, 28)
    flatten = nn.Flatten()
    x_img_flat = flatten(x_img)
    mlp_img = SimpleMLP(in_features=784, hidden_dim=32, out_features=10)
    out_img = mlp_img(x_img_flat)

    # 3. Chuỗi token: (N, T, d_model) áp dụng MLP độc lập trên chiều cuối d_model
    x_seq = torch.randn(4, 5, 16)
    mlp_ffn = SimpleMLP(in_features=16, hidden_dim=32, out_features=16)
    out_seq = mlp_ffn(x_seq)

    return {
        "tabular_in": tuple(x_tab.shape),
        "tabular_out": tuple(out_tab.shape),
        "image_in": tuple(x_img.shape),
        "image_flat": tuple(x_img_flat.shape),
        "image_out": tuple(out_img.shape),
        "image_mlp_params": (count_parameters(mlp_img),),
        "seq_in": tuple(x_seq.shape),
        "seq_out": tuple(out_seq.shape),
    }


def make_concentric_circles(n_samples: int = 240, noise: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Tạo dữ liệu hai vòng tròn đồng tâm không thể phân tách bằng đường thẳng."""
    rng = np.random.default_rng(SEED)
    n_half = n_samples // 2

    angles_inner = rng.uniform(0.0, 2.0 * np.pi, size=n_half)
    r_inner = 0.45 + rng.normal(0.0, noise, size=n_half)
    X_inner = np.column_stack([r_inner * np.cos(angles_inner), r_inner * np.sin(angles_inner)])

    angles_outer = rng.uniform(0.0, 2.0 * np.pi, size=n_half)
    r_outer = 1.15 + rng.normal(0.0, noise, size=n_half)
    X_outer = np.column_stack([r_outer * np.cos(angles_outer), r_outer * np.sin(angles_outer)])

    X = np.vstack([X_inner, X_outer]).astype(np.float32)
    y = np.array([0] * n_half + [1] * n_half, dtype=np.int64)

    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def train_and_compare_on_circles() -> dict[str, float]:
    """So sánh mô hình tuyến tính 1 lớp và MLP 1 lớp ẩn trên bài toán phi tuyến."""
    # Lưu ý: Đặt seed giúp tái lập kết quả trên cùng CPU, nhưng PyTorch không
    # đảm bảo tính tất định tuyệt đối giữa các kiến trúc phần cứng hoặc GPU khác nhau.
    torch.manual_seed(SEED)

    X_np, y_np = make_concentric_circles(n_samples=240, noise=0.08)
    split_idx = 180
    X_train = torch.from_numpy(X_np[:split_idx])
    y_train = torch.from_numpy(y_np[:split_idx])
    X_test = torch.from_numpy(X_np[split_idx:])
    y_test = torch.from_numpy(y_np[split_idx:])

    criterion = nn.CrossEntropyLoss()

    def fit_model(model: nn.Module, epochs: int = 150) -> tuple[float, float, float]:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        init_loss = 0.0
        final_loss = 0.0
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(X_train)
            loss = criterion(logits, y_train)
            if epoch == 0:
                init_loss = float(loss.item())
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())

        model.eval()
        with torch.no_grad():
            preds = model(X_test).argmax(dim=1)
            acc = float((preds == y_test).float().mean().item())
        return round(init_loss, 4), round(final_loss, 4), round(acc, 4)

    linear_baseline = nn.Linear(2, 2)
    mlp_model = SimpleMLP(in_features=2, hidden_dim=16, out_features=2)

    lin_init, lin_final, lin_acc = fit_model(linear_baseline)
    mlp_init, mlp_final, mlp_acc = fit_model(mlp_model)

    return {
        "linear_init_loss": lin_init,
        "linear_final_loss": lin_final,
        "linear_test_acc": lin_acc,
        "mlp_init_loss": mlp_init,
        "mlp_final_loss": mlp_final,
        "mlp_test_acc": mlp_acc,
        "mlp_params": float(count_parameters(mlp_model)),
    }


def main() -> None:
    # 1. Kiểm chứng ví dụ XOR tính bằng tay với NumPy
    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    W1 = np.array([[1.0, 1.0], [1.0, 1.0]])
    b1 = np.array([0.0, -1.0])
    W2 = np.array([[1.0], [-2.0]])
    b2 = np.array([0.0])

    h_relu, y_relu = mlp_forward_numpy(X_xor, W1, b1, W2, b2, use_activation=True)
    _, y_linear = mlp_forward_numpy(X_xor, W1, b1, W2, b2, use_activation=False)
    collapse_diff = verify_linear_collapse(X_xor, W1, b1, W2, b2)

    print("=== Phần 1: Lan truyền xuôi XOR bằng NumPy ===")
    print("Biểu diễn lớp ẩn H (ReLU):\n", h_relu)
    print("Đầu ra MLP có ReLU   :", y_relu.ravel().tolist())
    print("Đầu ra MLP không ReLU:", y_linear.ravel().tolist())
    print("Độ lệch tối đa khi gộp tuyến tính:", collapse_diff)

    # 2. Kiểm tra quy ước Tensor Shape trong PyTorch
    shapes = inspect_tensor_shapes()
    print("\n=== Phần 2: Quy ước Tensor Shape trong PyTorch ===")
    print(f"Bảng (N, d)       : {shapes['tabular_in']} -> {shapes['tabular_out']}")
    print(f"Ảnh (N, C, H, W)  : {shapes['image_in']} -> Flatten {shapes['image_flat']} -> {shapes['image_out']}")
    print(f"Số tham số MLP ảnh: {shapes['image_mlp_params'][0]}")
    print(f"Chuỗi (N, T, d)   : {shapes['seq_in']} -> {shapes['seq_out']}")

    # 3. Huấn luyện trên dữ liệu hai vòng tròn đồng tâm
    metrics = train_and_compare_on_circles()
    print("\n=== Phần 3: So sánh Linear vs MLP trên bài toán phi tuyến ===")
    print(
        f"Linear(2->2)   : init_loss={metrics['linear_init_loss']}, "
        f"final_loss={metrics['linear_final_loss']}, test_acc={metrics['linear_test_acc']}"
    )
    print(
        f"MLP(2->16->2)  : init_loss={metrics['mlp_init_loss']}, "
        f"final_loss={metrics['mlp_final_loss']}, test_acc={metrics['mlp_test_acc']}, "
        f"params={int(metrics['mlp_params'])}"
    )


if __name__ == "__main__":
    main()
