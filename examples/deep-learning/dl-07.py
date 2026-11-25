"""DL-07: Lan truyền ngược (Backpropagation), Gradient Check và PyTorch Autograd."""

from __future__ import annotations

import os
from typing import Callable

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn

SEED = 42


# === SNIPPET: mlp_scratch | Cài đặt mạng MLP 2 lớp (Linear -> ReLU -> Linear) bằng NumPy ===
def mlp_forward(
    X: np.ndarray, params: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Chạy lượt xuôi cho MLP 2 lớp với kích thước đầu vào (N, d_in)."""
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("Ma trận đầu vào X phải có dạng 2 chiều (N, d_in) với N >= 1.")

    W1, b1 = params["W1"], params["b1"]
    W2, b2 = params["W2"], params["b2"]

    # Lưu toàn bộ biến trung gian (X, Z1, A1) vào cache để tái sử dụng ở lượt ngược
    Z1 = X @ W1 + b1
    A1 = np.maximum(0.0, Z1)
    y_hat = A1 @ W2 + b2

    cache = {"X": X, "Z1": Z1, "A1": A1, "y_hat": y_hat}
    return y_hat, cache


def mse_loss_from_predictions(y_hat: np.ndarray, y: np.ndarray) -> float:
    """Tính hàm mất mát trung bình bình phương sai số có hệ số 1/2: L = (1 / 2N) * sum((y_hat - y)^2)."""
    if y_hat.shape != y.shape:
        raise ValueError(f"Kích thước dự đoán {y_hat.shape} không khớp mục tiêu {y.shape}.")
    residual = y_hat - y
    # Chia cho N (số mẫu), giữ tổng trên các chiều đầu ra để khớp với quy ước chuẩn khi d_out >= 1
    n_samples = y.shape[0]
    return float(0.5 * np.sum(residual ** 2) / n_samples)


def mlp_backward(
    y: np.ndarray, params: dict[str, np.ndarray], cache: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Lan truyền ngược gradient từ mất mát MSE qua lớp Linear 2, ReLU và lớp Linear 1."""
    X = cache["X"]
    Z1 = cache["Z1"]
    A1 = cache["A1"]
    y_hat = cache["y_hat"]
    W1 = params["W1"]
    W2 = params["W2"]
    n_samples = X.shape[0]

    # 1. Đạo hàm của L = (1 / 2N) * sum((y_hat - y)^2) theo đầu ra y_hat
    dL_dy_hat = (y_hat - y) / n_samples

    # 2. Lượt ngược qua lớp Linear thứ 2: y_hat = A1 @ W2 + b2
    grad_W2 = A1.T @ dL_dy_hat
    grad_b2 = np.sum(dL_dy_hat, axis=0, keepdims=True)
    dL_dA1 = dL_dy_hat @ W2.T

    # 3. Lượt ngược qua cổng ReLU: chỉ cho gradient đi qua tại các vị trí Z1 > 0
    relu_mask = (Z1 > 0.0).astype(np.float64)
    dL_dZ1 = dL_dA1 * relu_mask

    # 4. Lượt ngược qua lớp Linear thứ 1: Z1 = X @ W1 + b1
    grad_W1 = X.T @ dL_dZ1
    grad_b1 = np.sum(dL_dZ1, axis=0, keepdims=True)
    grad_X = dL_dZ1 @ W1.T

    return {
        "W1": grad_W1,
        "b1": grad_b1,
        "W2": grad_W2,
        "b2": grad_b2,
        "X": grad_X,
    }


# === SNIPPET: hand_network_backprop | Đối chiếu ví dụ tính tay 2-2-1 với PyTorch autograd ===
def run_hand_calculated_example() -> None:
    """Chạy đúng mạng 2-2-1 trong phần tính tay và đối chiếu từng gradient với PyTorch."""
    X = np.array([[1.0, 2.0]], dtype=np.float64)
    y = np.array([[1.0]], dtype=np.float64)
    params = {
        "W1": np.array([[0.5, -0.5], [0.5, 0.2]], dtype=np.float64),
        "b1": np.array([[0.0, 0.0]], dtype=np.float64),
        "W2": np.array([[0.8], [-1.2]], dtype=np.float64),
        "b2": np.array([[0.3]], dtype=np.float64),
    }

    y_hat, cache = mlp_forward(X, params)
    loss = mse_loss_from_predictions(y_hat, y)
    grads_np = mlp_backward(y, params, cache)

    # Đối chiếu với PyTorch autograd (cài đặt bằng float64 để so sánh chính xác đến sai số máy)
    t_X = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    t_y = torch.tensor(y, dtype=torch.float64)
    t_W1 = torch.tensor(params["W1"], dtype=torch.float64, requires_grad=True)
    t_b1 = torch.tensor(params["b1"], dtype=torch.float64, requires_grad=True)
    t_W2 = torch.tensor(params["W2"], dtype=torch.float64, requires_grad=True)
    t_b2 = torch.tensor(params["b2"], dtype=torch.float64, requires_grad=True)

    t_Z1 = t_X @ t_W1 + t_b1
    t_A1 = torch.relu(t_Z1)
    t_y_hat = t_A1 @ t_W2 + t_b2
    t_loss = 0.5 * torch.sum((t_y_hat - t_y) ** 2) / X.shape[0]
    t_loss.backward()

    max_diff = max(
        float(np.max(np.abs(grads_np["W1"] - t_W1.grad.detach().numpy()))),
        float(np.max(np.abs(grads_np["b1"] - t_b1.grad.detach().numpy()))),
        float(np.max(np.abs(grads_np["W2"] - t_W2.grad.detach().numpy()))),
        float(np.max(np.abs(grads_np["b2"] - t_b2.grad.detach().numpy()))),
        float(np.max(np.abs(grads_np["X"] - t_X.grad.detach().numpy()))),
    )

    print("=== 1. Đối chiếu mạng nhỏ tính bằng tay (N=1, 2-2-1) ===")
    print(f"Z1 = {np.round(cache['Z1'], 6).tolist()} | A1 = {np.round(cache['A1'], 6).tolist()} | y_hat = {y_hat.item():.4f} | Loss = {loss:.4f}")
    print("NumPy grad_W2:", np.round(grads_np["W2"], 6).ravel().tolist(), "| Autograd:", np.round(t_W2.grad.detach().numpy(), 6).ravel().tolist())
    print("NumPy grad_b2:", np.round(grads_np["b2"], 6).ravel().tolist(), "| Autograd:", np.round(t_b2.grad.detach().numpy(), 6).ravel().tolist())
    print("NumPy grad_W1:", np.round(grads_np["W1"], 6).tolist(), "| Autograd:", np.round(t_W1.grad.detach().numpy(), 6).tolist())
    print("NumPy grad_b1:", np.round(grads_np["b1"], 6).ravel().tolist(), "| Autograd:", np.round(t_b1.grad.detach().numpy(), 6).ravel().tolist())
    print("NumPy grad_X :", np.round(grads_np["X"], 6).ravel().tolist(), "| Autograd:", np.round(t_X.grad.detach().numpy(), 6).ravel().tolist())
    print(f"Sai khác tuyệt đối lớn nhất (NumPy vs Autograd): {max_diff:.2e}")


# === SNIPPET: grad_check_and_autograd | Sai phân trung tâm và đối chiếu nn.Linear ===
def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """Tính sai số tương đối ổn định số giữa hai mảng gradient."""
    denom = max(float(np.linalg.norm(a) + np.linalg.norm(b)), 1e-12)
    return float(np.linalg.norm(a - b) / denom)


def numerical_gradient_params(
    loss_fn: Callable[[dict[str, np.ndarray]], float],
    params: dict[str, np.ndarray],
    h: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Tính gradient xấp xỉ bằng sai phân trung tâm trên từng phần tử tham số."""
    num_grads: dict[str, np.ndarray] = {}
    for name, arr in params.items():
        grad = np.zeros_like(arr, dtype=np.float64)
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])
            arr[idx] = orig + h
            loss_plus = loss_fn(params)
            arr[idx] = orig - h
            loss_minus = loss_fn(params)
            arr[idx] = orig
            grad[idx] = (loss_plus - loss_minus) / (2.0 * h)
            it.iternext()
        num_grads[name] = grad
    return num_grads


def build_torch_mlp_with_copied_weights(
    params: dict[str, np.ndarray]
) -> nn.Sequential:
    """Tạo mô hình nn.Sequential(nn.Linear, nn.ReLU, nn.Linear) có cùng trọng số với NumPy."""
    d_in, d_hidden = params["W1"].shape
    d_out = params["W2"].shape[1]

    model = nn.Sequential(
        nn.Linear(d_in, d_hidden, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(d_hidden, d_out, dtype=torch.float64),
    )
    # PyTorch nn.Linear lưu weight theo dạng (out_features, in_features) nên phải chuyển vị .T
    with torch.no_grad():
        model[0].weight.copy_(torch.from_numpy(params["W1"].T))
        model[0].bias.copy_(torch.from_numpy(params["b1"].reshape(-1)))
        model[2].weight.copy_(torch.from_numpy(params["W2"].T))
        model[2].bias.copy_(torch.from_numpy(params["b2"].reshape(-1)))
    return model


def verify_batch_gradients(rng: np.random.Generator) -> None:
    """Kiểm tra gradient trên batch (N=4, d_in=3, d_hidden=4, d_out=2) qua 3 phương pháp."""
    X = rng.normal(0.0, 1.0, size=(4, 3))
    y = rng.normal(0.0, 1.0, size=(4, 2))
    params = {
        "W1": rng.normal(0.0, 0.5, size=(3, 4)),
        "b1": rng.normal(0.0, 0.1, size=(1, 4)),
        "W2": rng.normal(0.0, 0.5, size=(4, 2)),
        "b2": rng.normal(0.0, 0.1, size=(1, 2)),
    }

    y_hat, cache = mlp_forward(X, params)
    loss_np = mse_loss_from_predictions(y_hat, y)
    grads_np = mlp_backward(y, params, cache)
    grads_num = numerical_gradient_params(
        lambda p: mse_loss_from_predictions(mlp_forward(X, p)[0], y), params, h=1e-6
    )

    model = build_torch_mlp_with_copied_weights(params)
    t_X = torch.from_numpy(X)
    t_y = torch.from_numpy(y)
    t_out = model(t_X)
    t_loss = 0.5 * torch.sum((t_out - t_y) ** 2) / X.shape[0]
    t_loss.backward()

    grads_torch = {
        "W1": model[0].weight.grad.detach().numpy().T,
        "b1": model[0].bias.grad.detach().numpy().reshape(1, -1),
        "W2": model[2].weight.grad.detach().numpy().T,
        "b2": model[2].bias.grad.detach().numpy().reshape(1, -1),
    }

    print("\n=== 2. Kiểm chứng batch (N=4, d_in=3, d_hidden=4, d_out=2) ===")
    print(f"Loss NumPy = {loss_np:.8f} | Loss PyTorch = {t_loss.item():.8f}")
    for key in ("W1", "b1", "W2", "b2"):
        err_num = relative_error(grads_np[key], grads_num[key])
        err_pt = relative_error(grads_np[key], grads_torch[key])
        print(f"Tham số {key:2s} {str(params[key].shape):8s} -> rel_err(NumPy vs Sai phân) = {err_num:.2e} | rel_err(NumPy vs Autograd) = {err_pt:.2e}")


# === SNIPPET: training_parity | Đối chiếu vòng lặp huấn luyện và các dạng tensor (N, C, H, W), (N, T, d_model) ===
def run_training_parity_and_shapes(rng: np.random.Generator) -> None:
    """Huấn luyện 150 bước trên dữ liệu phi tuyến để kiểm chứng NumPy khớp PyTorch SGD."""
    # Lưu ý: torch.manual_seed(SEED) cố định bộ sinh ngẫu nhiên trên CPU hiện tại,
    # nhưng tính tất định tuyệt đối giữa các backend phần cứng hoặc GPU khác nhau không được đảm bảo.
    torch.manual_seed(SEED)

    X = rng.normal(0.0, 1.2, size=(80, 2))
    y = (np.sin(X[:, 0]) + 0.5 * (X[:, 1] ** 2)).reshape(-1, 1)

    init_params = {
        "W1": rng.normal(0.0, 0.3, size=(2, 8)),
        "b1": np.zeros((1, 8), dtype=np.float64),
        "W2": rng.normal(0.0, 0.3, size=(8, 1)),
        "b2": np.zeros((1, 1), dtype=np.float64),
    }

    # Bản sao cho NumPy scratch
    np_params = {k: v.copy() for k, v in init_params.items()}
    # Bản PyTorch dùng chung bộ khởi tạo
    pt_model = build_torch_mlp_with_copied_weights(init_params)
    optimizer = torch.optim.SGD(pt_model.parameters(), lr=0.05)

    t_X = torch.from_numpy(X)
    t_y = torch.from_numpy(y)
    lr = 0.05
    np_losses: list[float] = []
    pt_losses: list[float] = []

    for _ in range(150):
        # Bước cập nhật NumPy
        y_hat, cache = mlp_forward(X, np_params)
        np_losses.append(mse_loss_from_predictions(y_hat, y))
        grads = mlp_backward(y, np_params, cache)
        for key in ("W1", "b1", "W2", "b2"):
            np_params[key] -= lr * grads[key]

        # Bước cập nhật PyTorch (luôn gọi zero_grad trước backward để tránh cộng dồn gradient)
        optimizer.zero_grad()
        pt_out = pt_model(t_X)
        pt_loss = 0.5 * torch.sum((pt_out - t_y) ** 2) / X.shape[0]
        pt_loss.backward()
        optimizer.step()
        pt_losses.append(float(pt_loss.item()))

    w1_diff = float(np.max(np.abs(np_params["W1"] - pt_model[0].weight.detach().numpy().T)))
    print("\n=== 3. Đối chiếu huấn luyện 150 bước (NumPy vs PyTorch SGD) ===")
    print(f"Loss đầu  -> NumPy: {np_losses[0]:.6f} | PyTorch: {pt_losses[0]:.6f}")
    print(f"Loss cuối -> NumPy: {np_losses[-1]:.6f} | PyTorch: {pt_losses[-1]:.6f}")
    print(f"Chênh lệch lớn nhất trên W1 sau 150 bước: {w1_diff:.2e}")

    # Kiểm chứng kích thước gradient cho ảnh (N, C, H, W) và chuỗi (N, T, d_model)
    img_batch = torch.randn(4, 3, 8, 8)
    conv = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, padding=1)
    conv_loss = conv(img_batch).pow(2).mean()
    conv_loss.backward()

    seq_batch = torch.randn(4, 5, 16)
    proj = nn.Linear(16, 8)
    seq_loss = proj(seq_batch).pow(2).mean()
    seq_loss.backward()

    print("\n=== 4. Kích thước gradient theo quy ước Tensor ===")
    print(f"Ảnh (N, C, H, W) = {tuple(img_batch.shape)} -> conv.weight.grad shape = {tuple(conv.weight.grad.shape)}")
    print(f"Chuỗi (N, T, d_model) = {tuple(seq_batch.shape)} -> proj.weight.grad shape = {tuple(proj.weight.grad.shape)}")


def main() -> None:
    rng = np.random.default_rng(SEED)
    run_hand_calculated_example()
    verify_batch_gradients(rng)
    run_training_parity_and_shapes(rng)


if __name__ == "__main__":
    main()
