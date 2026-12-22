"""DL-02: Perceptron và neuron nhân tạo bằng NumPy từ đầu và PyTorch."""

from __future__ import annotations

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


# === SNIPPET: trace | Từng bước PLA trong epoch đầu ===
def trace_first_epoch(X: np.ndarray, y: np.ndarray, learning_rate: float = 1.0) -> list[dict[str, object]]:
    """Chạy đúng quy tắc của PerceptronScratch trong một epoch, ghi lại từng mẫu."""
    w = np.zeros(X.shape[1], dtype=np.float64)
    b = 0.0
    rows: list[dict[str, object]] = []
    for idx in range(X.shape[0]):
        z = float(np.dot(w, X[idx]) + b)
        y_hat = 1 if z >= 0.0 else 0
        err = int(y[idx]) - y_hat
        w = w + learning_rate * err * X[idx]
        b = b + learning_rate * err
        rows.append(
            {"x": X[idx].astype(int).tolist(), "y": int(y[idx]), "z": z, "y_hat": y_hat, "w": w.tolist(), "b": b}
        )
    return rows


# === SNIPPET: xor_two_layer | Hai lớp giải XOR: OR trừ AND ===
def step(z: np.ndarray) -> np.ndarray:
    """Hàm bậc thang của perceptron: 1 khi z >= 0, ngược lại 0."""
    return (z >= 0.0).astype(np.int64)


def xor_two_layer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lớp ẩn gồm một perceptron OR và một perceptron AND; đầu ra bật khi OR bật mà AND tắt."""
    s = X @ np.array([1.0, 1.0])
    h_or = step(s - 0.5)
    h_and = step(s - 1.5)
    out = step(h_or - h_and - 0.5)
    return h_or, h_and, out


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


def xor_gradient_at_zero(X_np: np.ndarray, y_np: np.ndarray) -> dict[str, object]:
    """Loss và gradient của một neuron logistic trên XOR khi w = 0, b = 0."""
    X_tensor = torch.tensor(X_np, dtype=torch.float32)
    y_tensor = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)
    neuron = nn.Linear(2, 1)
    with torch.no_grad():
        neuron.weight.zero_()
        neuron.bias.zero_()
    loss = nn.BCEWithLogitsLoss()(neuron(X_tensor), y_tensor)
    loss.backward()
    return {
        "loss": round(float(loss.item()), 4),
        "grad_w": [round(float(v), 4) + 0.0 for v in neuron.weight.grad.ravel()],
        "grad_b": round(float(neuron.bias.grad.item()), 4) + 0.0,
    }


def train_xor_mlp(X_np: np.ndarray, y_np: np.ndarray, seed: int, hidden: int = 4, steps: int = 500) -> float:
    """MLP 2-hidden-1 với tanh, Adam, học XOR từ khởi tạo ngẫu nhiên; trả loss BCE cuối cùng.

    Dùng loss thay accuracy: một khởi tạo kẹt có logit đúng bằng 0 ở hai điểm, khi đó nhãn đoán
    phụ thuộc dấu của sai số làm tròn, còn loss thì không.
    """
    torch.manual_seed(seed)
    X_tensor = torch.tensor(X_np, dtype=torch.float32)
    y_tensor = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)
    model = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    criterion = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(X_tensor), y_tensor)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return float(criterion(model(X_tensor), y_tensor).item())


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


# === SNIPPET: main_run | Chạy cả bài: PLA, từng bước epoch đầu, hai lớp, neuron PyTorch ===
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

    print("=== 1. PLA từ đầu bằng NumPy (lr=1.0, tối đa 20 epoch) ===")
    for name, y_gate in gates.items():
        pla = PerceptronScratch(learning_rate=1.0, max_epochs=20).fit(X_logic, y_gate)
        acc = float(np.mean(pla.predict(X_logic) == y_gate))
        state = "hội tụ" if pla.converged_ else "chưa hội tụ"
        errs = pla.errors_per_epoch_
        print(f"{name}: {state} sau {len(errs)} epoch")
        if len(errs) <= 8:
            print(f"lỗi mỗi epoch {errs}")
        else:
            print(f"lỗi 4 epoch đầu {errs[:4]}, epoch cuối {errs[-1]}")
        print(f"-> w={np.round(pla.w_, 3).tolist()}, b={round(pla.b_, 3)}, acc={acc:.2f}")

    print("\n=== 2. Epoch đầu của PLA trên cổng AND, từng mẫu ===")
    for r in trace_first_epoch(X_logic, gates["AND"]):
        x_txt = ", ".join(f"{v:g}" for v in r["x"])
        w_txt = ", ".join(f"{v:g}" for v in r["w"])
        print(f"x=({x_txt}) y={r['y']} z={r['z']:g} đoán {r['y_hat']} -> w=({w_txt}) b={r['b']:g}")

    print("\n=== 3. XOR bằng hai lớp perceptron (trọng số đặt tay) ===")
    h_or, h_and, out = xor_two_layer(X_logic)
    for i in range(X_logic.shape[0]):
        x_txt = ", ".join(str(v) for v in X_logic[i].astype(int).tolist())
        print(f"x=({x_txt}) OR={h_or[i]} AND={h_and[i]} -> {out[i]}")
    print(f"Khớp nhãn XOR: {bool(np.array_equal(out, gates['XOR']))}")

    print("\n=== 4. Neuron logistic PyTorch (nn.Linear + BCEWithLogitsLoss, Adam, 300 bước) ===")
    for name, y_gate in gates.items():
        res = train_single_neuron_pytorch(X_logic, y_gate, epochs=300, lr=0.2)
        print(f"{name}: w={res['weight']}, b={res['bias']}, acc={res['accuracy']}")
        print(f"-> xác suất {res['probs']}")

    print("\n=== 5. Neuron logistic trên XOR tại w = 0, b = 0 ===")
    g = xor_gradient_at_zero(X_logic, gates["XOR"])
    print(f"loss={g['loss']}, grad w={g['grad_w']}, grad b={g['grad_b']}")

    print("\n=== 6. MLP 2-4-1 (tanh) tự học XOR, 10 seed ===")
    losses = [train_xor_mlp(X_logic, gates["XOR"], seed=s) for s in range(10)]
    print(f"Số seed học xong (loss cuối < 0.01): {sum(v < 0.01 for v in losses)}/10")
    for s, v in enumerate(losses):
        if v >= 0.01:
            print(f"Seed {s} kẹt: loss cuối={v:.2f}")

    print("\n=== 7. Shape đi qua một neuron tuyến tính ===")
    shapes = demonstrate_tensor_shapes()
    print(f"Bảng {shapes['tabular_in']} -> {shapes['tabular_out']}")
    print(f"Ảnh {shapes['image_in']} -> flatten {shapes['image_flat']} -> {shapes['image_out']}")
    print(f"Chuỗi {shapes['seq_in']} -> {shapes['seq_out']}")

if __name__ == "__main__":
    main()
