"""DL-02: Perceptron và neuron nhân tạo bằng NumPy từ đầu và PyTorch."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn

SEED = 42


# === SNIPPET: scratch | Perceptron từ đầu bằng NumPy (PLA trên AND, OR, XOR) ===
class PerceptronScratch:
    """Perceptron cổ điển học ranh giới tuyến tính bằng quy tắc cập nhật PLA."""

    def __init__(self, learning_rate: float = 1.0, max_epochs: int = 20) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate phải dương.")
        if max_epochs <= 0:
            raise ValueError("max_epochs phải là số nguyên dương.")
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.errors_per_epoch_: list[int] = []
        self.converged_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PerceptronScratch":
        # Kiểm tra chuẩn batch (N, d) trước khi học để tránh lỗi broadcasting ngầm
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X phải là ma trận 2D không rỗng có shape (N, d).")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y phải là vector 1D có độ dài bằng số mẫu N của X.")

        n_samples, n_features = X.shape
        self.w_ = np.zeros(n_features, dtype=np.float64)
        self.b_ = 0.0
        self.errors_per_epoch_ = []
        self.converged_ = False

        # Giới hạn max_epochs là bắt buộc vì dữ liệu không tách biệt tuyến tính (như XOR) sẽ không bao giờ hội tụ
        for _ in range(self.max_epochs):
            epoch_errors = 0
            for idx in range(n_samples):
                z = float(np.dot(self.w_, X[idx]) + self.b_)
                y_hat = 1.0 if z >= 0.0 else 0.0
                err = float(y[idx]) - y_hat
                if err != 0.0:
                    # Kéo siêu phẳng về phía mẫu bị phân loại sai
                    self.w_ += self.learning_rate * err * X[idx]
                    self.b_ += self.learning_rate * err
                    epoch_errors += 1
            self.errors_per_epoch_.append(epoch_errors)
            if epoch_errors == 0:
                self.converged_ = True
                break
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("Cần gọi fit(X, y) trước khi suy luận.")
        if X.ndim != 2 or X.shape[1] != self.w_.shape[0]:
            raise ValueError("X phải có shape (N, d) khớp số đặc trưng d lúc huấn luyện.")
        return X @ self.w_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.decision_function(X)
        return (logits >= 0.0).astype(np.int64)


# === SNIPPET: pytorch | Neuron nhân tạo với PyTorch nn.Linear và kiểm tra Tensor Shapes ===
def train_single_neuron_pytorch(
    X_np: np.ndarray,
    y_np: np.ndarray,
    epochs: int = 300,
    lr: float = 0.2,
) -> dict[str, object]:
    """Huấn luyện một neuron nhân tạo hiện đại (nn.Linear + BCEWithLogitsLoss) trên CPU."""
    # Đặt seed giúp tái lập kết quả trên cùng môi trường CPU,
    # lưu ý PyTorch không đảm bảo tất định tuyệt đối giữa các backend phần cứng hoặc GPU khác nhau
    torch.manual_seed(SEED)

    X_tensor = torch.tensor(X_np, dtype=torch.float32)  # shape (N, d)
    y_tensor = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)  # shape (N, 1)

    # nn.Linear(d, 1) lưu weight có shape (1, d) nên phép thuận là X @ W^T + b
    neuron = nn.Linear(in_features=X_np.shape[1], out_features=1)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(neuron.parameters(), lr=lr)

    neuron.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = neuron(X_tensor)  # shape (N, 1)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()

    neuron.eval()
    with torch.no_grad():
        logits = neuron(X_tensor)
        probs = torch.sigmoid(logits).squeeze(1)
        preds = (probs >= 0.5).to(torch.int64)
        acc = float((preds == torch.tensor(y_np, dtype=torch.int64)).float().mean().item())

    return {
        "weight_shape": tuple(neuron.weight.shape),
        "bias_shape": tuple(neuron.bias.shape),
        "weight": [round(float(v), 4) + 0.0 for v in neuron.weight.detach().numpy().ravel()],
        "bias": round(float(neuron.bias.detach().item()), 4) + 0.0,
        "probs": [round(float(v), 4) for v in probs.numpy()],
        "preds": preds.tolist(),
        "accuracy": round(acc, 4),
    }


def demonstrate_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Minh họa cách đưa 3 dạng tensor chuẩn của Deep Learning qua lớp neuron tuyến tính."""
    torch.manual_seed(SEED)

    # 1. Dữ liệu bảng: (N, d) -> nn.Linear(d, 1) -> (N, 1)
    tabular_x = torch.randn(4, 2)
    tabular_out = nn.Linear(2, 1)(tabular_x)

    # 2. Batch ảnh PyTorch: (N, C, H, W) cần flatten thành (N, C*H*W) trước khi qua neuron tuyến tính
    image_x = torch.randn(4, 3, 8, 8)
    image_flat = image_x.flatten(start_dim=1)  # (4, 192)
    image_out = nn.Linear(3 * 8 * 8, 1)(image_flat)

    # 3. Chuỗi văn bản: (N, T, d_model) áp dụng neuron trên chiều cuối d_model -> (N, T, 1)
    seq_x = torch.randn(4, 5, 16)
    seq_out = nn.Linear(16, 1)(seq_x)

    return {
        "tabular_in": tuple(tabular_x.shape),
        "tabular_out": tuple(tabular_out.shape),
        "image_in": tuple(image_x.shape),
        "image_flat": tuple(image_flat.shape),
        "image_out": tuple(image_out.shape),
        "seq_in": tuple(seq_x.shape),
        "seq_out": tuple(seq_out.shape),
    }


def main() -> None:
    X_logic = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    gates = {
        "AND": np.array([0, 0, 0, 1], dtype=np.int64),
        "OR": np.array([0, 1, 1, 1], dtype=np.int64),
        "XOR": np.array([0, 1, 1, 0], dtype=np.int64),
    }

    print("=== 1. Perceptron Learning Algorithm (NumPy từ đầu, lr=1.0, max_epochs=20) ===")
    for name, y_gate in gates.items():
        pla = PerceptronScratch(learning_rate=1.0, max_epochs=20).fit(X_logic, y_gate)
        preds = pla.predict(X_logic)
        acc = float(np.mean(preds == y_gate))
        print(
            f"Cổng {name:3s} | hội tụ={str(pla.converged_):5s} | "
            f"số epoch={len(pla.errors_per_epoch_):2d} | lỗi theo epoch={pla.errors_per_epoch_} | "
            f"w={np.round(pla.w_, 3).tolist()}, b={round(pla.b_, 3)} | acc={acc:.2f}"
        )

    print("\n=== 2. Neuron nhân tạo PyTorch (nn.Linear + Sigmoid + BCEWithLogitsLoss) ===")
    for name, y_gate in gates.items():
        res = train_single_neuron_pytorch(X_logic, y_gate, epochs=300, lr=0.2)
        print(
            f"Cổng {name:3s} | weight shape={res['weight_shape']} | "
            f"w={res['weight']}, b={res['bias']} | probs={res['probs']} | acc={res['accuracy']}"
        )

    print("\n=== 3. Quy ước Tensor Shapes đi qua neuron tuyến tính ===")
    shapes = demonstrate_tensor_shapes()
    print(f"Bảng (N, d)          : {shapes['tabular_in']} -> {shapes['tabular_out']}")
    print(f"Ảnh (N, C, H, W)     : {shapes['image_in']} -> flatten {shapes['image_flat']} -> {shapes['image_out']}")
    print(f"Chuỗi (N, T, d_model): {shapes['seq_in']} -> {shapes['seq_out']}")


if __name__ == "__main__":
    main()
