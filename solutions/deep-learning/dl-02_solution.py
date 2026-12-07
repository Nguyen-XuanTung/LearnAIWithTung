"""Lời giải bài tập DL-02: Cài đặt thuật toán học Perceptron và kiểm tra khả năng tách biệt tuyến tính."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def train_perceptron(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 1.0,
    max_epochs: int = 20,
) -> tuple[np.ndarray, float, bool, float]:
    """Huấn luyện Perceptron trên dữ liệu nhị phân {0, 1} bằng quy tắc cập nhật PLA."""
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X phải là ma trận 2D không rỗng có shape (N, d).")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y phải là vector 1D có độ dài bằng số mẫu N của X.")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Nhãn y chỉ được chứa giá trị 0 hoặc 1.")
    if learning_rate <= 0:
        raise ValueError("learning_rate phải dương.")
    if max_epochs <= 0:
        raise ValueError("max_epochs phải là số nguyên dương.")

    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    converged = False

    for _ in range(max_epochs):
        errors = 0
        for i in range(n_samples):
            z = float(np.dot(w, X[i]) + b)
            y_hat = 1.0 if z >= 0.0 else 0.0
            err = float(y[i]) - y_hat
            if err != 0.0:
                w = w + learning_rate * err * X[i]
                b = b + learning_rate * err
                errors += 1
        if errors == 0:
            converged = True
            break

    preds = ((X @ w + b) >= 0.0).astype(np.int64)
    accuracy = round(float(np.mean(preds == y)), 6)
    return np.round(w, 6), round(float(b), 6), converged, accuracy


def inspect_neuron_shapes_and_pla() -> dict[str, object]:
    """Dạng A (Đọc code): Đọc shape nn.Linear và tính một bước cập nhật PLA."""
    return {
        "linear_weight_shape": (1, 192),
        "seq_out_shape": (4, 5, 1),
        "pla_next_w": [1.0, 0.0],
        "pla_next_b": -2.0,
    }


def fixed_neuron_image_classifier(x_img: torch.Tensor, y: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi thiếu Flatten và đặt Sigmoid trước BCEWithLogitsLoss."""
    torch.manual_seed(42)
    flat_dim = int(x_img.shape[1] * x_img.shape[2] * x_img.shape[3])
    model = nn.Sequential(
        nn.Flatten(start_dim=1),
        nn.Linear(flat_dim, 1),
    )
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    y_col = y.float().unsqueeze(1)

    model.train()
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(x_img), y_col)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(x_img)
        probs = torch.sigmoid(logits).squeeze(1)
        acc = float(((probs >= 0.5).long() == y.long()).float().mean().item())

    return {
        "flat_dim": flat_dim,
        "logits_shape": tuple(logits.shape),
        "probs_in_0_1": bool(((probs >= 0.0) & (probs <= 1.0)).all().item()),
        "final_acc": round(acc, 4),
    }


def compare_neuron_vs_mlp_xor() -> dict[str, dict[str, float]]:
    """Dạng D (So sánh): Đối chiếu neuron đơn lẻ và MLP có ReLU trên AND và XOR."""
    X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    gates = {
        "AND": torch.tensor([[0.0], [0.0], [0.0], [1.0]], dtype=torch.float32),
        "XOR": torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32),
    }
    criterion = nn.BCEWithLogitsLoss()
    out: dict[str, dict[str, float]] = {}

    for m_name, builder in [
        ("SingleNeuron", lambda: nn.Linear(2, 1)),
        ("MLP_ReLU", lambda: nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))),
    ]:
        gate_acc: dict[str, float] = {}
        for g_name, y_t in gates.items():
            torch.manual_seed(42)
            m = builder()
            opt = torch.optim.Adam(m.parameters(), lr=0.1)
            m.train()
            for _ in range(250):
                opt.zero_grad(set_to_none=True)
                criterion(m(X), y_t).backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                preds = (torch.sigmoid(m(X)) >= 0.5).float()
                gate_acc[g_name] = round(float((preds == y_t).float().mean().item()), 4)
        out[m_name] = gate_acc
    return out


if __name__ == "__main__":
    X_logic = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_and = np.array([0, 0, 0, 1])
    y_xor = np.array([0, 1, 1, 0])

    print("AND:", train_perceptron(X_logic, y_and, learning_rate=1.0, max_epochs=20))
    print("XOR:", train_perceptron(X_logic, y_xor, learning_rate=1.0, max_epochs=20))
    print("EX2:", inspect_neuron_shapes_and_pla())
    torch.manual_seed(42)
    x_patch = torch.randn(8, 1, 4, 4)
    y_patch = (x_patch.mean(dim=(1, 2, 3)) > 0).long()
    print("EX3:", fixed_neuron_image_classifier(x_patch, y_patch))
    print("EX4:", compare_neuron_vs_mlp_xor())
