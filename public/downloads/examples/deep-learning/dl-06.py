"""DL-06: Lan truyền xuôi và tính tay theo ma trận với NumPy và PyTorch."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

SEED = 42


# === SNIPPET: scratch | Lan truyền xuôi, bộ đệm và kiểm tra gradient bằng NumPy ===
def relu_forward(z: np.ndarray) -> np.ndarray:
    """Áp dụng ReLU theo từng phần tử, giữ nguyên kích thước tensor."""
    return np.maximum(0.0, z)


def log_softmax_stable(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính log-softmax và xác suất ổn định số bằng kỹ thuật trừ max (LogSumExp)."""
    if logits.ndim != 2:
        raise ValueError("logits phải có shape 2 chiều (N, K).")
    # Trừ giá trị lớn nhất theo từng hàng giúp tránh tràn số khi tính exp()
    max_per_row = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_per_row
    log_sum_exp = max_per_row + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = logits - log_sum_exp
    probs = np.exp(log_probs)
    return log_probs, probs


def mlp_forward_scratch(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Thực hiện lan truyền xuôi qua mạng MLP 2 tầng và lưu cache cho bước ngược.

    Quy ước trọng số khớp với nn.Linear(d_in, d_out) của PyTorch:
    W1 có shape (h, d_in), b1 có shape (h,); W2 có shape (K, h), b2 có shape (K,).
    """
    if X.ndim != 2:
        raise ValueError(f"X phải có shape (N, d_in), nhận được {X.shape}.")
    n_samples, d_in = X.shape
    h_dim, w1_in = W1.shape
    k_classes, w2_in = W2.shape
    if w1_in != d_in or b1.shape != (h_dim,):
        raise ValueError("Kích thước W1 hoặc b1 không khớp với đầu vào X.")
    if w2_in != h_dim or b2.shape != (k_classes,):
        raise ValueError("Kích thước W2 hoặc b2 không khớp với tầng ẩn.")

    # Tầng tuyến tính 1: (N, d_in) @ (d_in, h) + (h,) -> (N, h)
    Z1 = X @ W1.T + b1
    A1 = relu_forward(Z1)

    # Tầng tuyến tính 2 tạo logits thô: (N, h) @ (h, K) + (K,) -> (N, K)
    Z2 = A1 @ W2.T + b2
    log_probs, probs = log_softmax_stable(Z2)

    cache = {
        "X": X,
        "Z1": Z1,
        "A1": A1,
        "Z2": Z2,
        "log_probs": log_probs,
        "probs": probs,
        "n_samples": np.array(n_samples),
    }
    return Z2, probs, cache


def cross_entropy_from_logits(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, np.ndarray]:
    """Tính mất mát Cross-Entropy trung bình trực tiếp từ logits thô (không qua Softmax trước)."""
    if y_true.ndim != 1 or y_true.shape[0] != logits.shape[0]:
        raise ValueError("y_true phải là mảng 1D có độ dài bằng batch size N.")
    log_probs, probs = log_softmax_stable(logits)
    n_samples = logits.shape[0]
    loss = float(-np.mean(log_probs[np.arange(n_samples), y_true]))
    return loss, probs


def mlp_backward_from_cache(
    cache: dict[str, np.ndarray],
    y_true: np.ndarray,
    W2: np.ndarray,
) -> dict[str, np.ndarray]:
    """(Xem trước tùy chọn cho dl-07) Tính gradient giải tích từ cache để kiểm tra bằng sai phân hữu hạn."""
    X = cache["X"]
    Z1 = cache["Z1"]
    A1 = cache["A1"]
    probs = cache["probs"]
    n_samples = X.shape[0]

    # Đạo hàm của Cross-Entropy kết hợp Softmax theo logits Z2
    dZ2 = probs.copy()
    dZ2[np.arange(n_samples), y_true] -= 1.0
    dZ2 /= float(n_samples)

    dW2 = dZ2.T @ A1
    db2 = np.sum(dZ2, axis=0)

    dA1 = dZ2 @ W2
    dZ1 = dA1 * (Z1 > 0.0).astype(np.float64)

    dW1 = dZ1.T @ X
    db1 = np.sum(dZ1, axis=0)
    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


def finite_difference_check(
    X: np.ndarray,
    y_true: np.ndarray,
    params: dict[str, np.ndarray],
    eps: float = 1e-6,
) -> dict[str, float]:
    """Kiểm tra độ chính xác gradient bằng sai phân hữu hạn trung tâm (float64)."""
    _, _, cache = mlp_forward_scratch(
        X, params["W1"], params["b1"], params["W2"], params["b2"]
    )
    analytic = mlp_backward_from_cache(cache, y_true, params["W2"])

    max_diffs: dict[str, float] = {}
    for name in ("W1", "b1", "W2", "b2"):
        arr = params[name].copy()
        num_grad = np.zeros_like(arr, dtype=np.float64)
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])

            arr[idx] = orig + eps
            p_plus = {**params, name: arr}
            z_plus, _, _ = mlp_forward_scratch(
                X, p_plus["W1"], p_plus["b1"], p_plus["W2"], p_plus["b2"]
            )
            l_plus, _ = cross_entropy_from_logits(z_plus, y_true)

            arr[idx] = orig - eps
            p_minus = {**params, name: arr}
            z_minus, _, _ = mlp_forward_scratch(
                X, p_minus["W1"], p_minus["b1"], p_minus["W2"], p_minus["b2"]
            )
            l_minus, _ = cross_entropy_from_logits(z_minus, y_true)

            arr[idx] = orig
            num_grad[idx] = (l_plus - l_minus) / (2.0 * eps)
            it.iternext()

        max_diffs[name] = float(np.max(np.abs(analytic["d" + name] - num_grad)))
    return max_diffs


# === SNIPPET: pytorch | Đối chiếu PyTorch autograd và kiểm tra shape đa dạng ===
def verify_with_pytorch(
    X_np: np.ndarray,
    y_np: np.ndarray,
    params: dict[str, np.ndarray],
) -> dict[str, object]:
    """Đối chiếu giá trị forward, loss và gradient giữa NumPy và PyTorch autograd."""
    # Lưu ý: torch.manual_seed cố định PRNG trên CPU, nhưng tính tất định tuyệt đối
    # giữa các backend phần cứng hoặc GPU khác nhau không được PyTorch bảo đảm.
    torch.manual_seed(SEED)

    X_t = torch.tensor(X_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.long)

    layer1 = nn.Linear(X_np.shape[1], params["W1"].shape[0], dtype=torch.float64)
    layer2 = nn.Linear(params["W1"].shape[0], params["W2"].shape[0], dtype=torch.float64)
    with torch.no_grad():
        layer1.weight.copy_(torch.tensor(params["W1"], dtype=torch.float64))
        layer1.bias.copy_(torch.tensor(params["b1"], dtype=torch.float64))
        layer2.weight.copy_(torch.tensor(params["W2"], dtype=torch.float64))
        layer2.bias.copy_(torch.tensor(params["b2"], dtype=torch.float64))

    z1_t = layer1(X_t)
    a1_t = torch.relu(z1_t)
    logits_t = layer2(a1_t)
    # Truyền trực tiếp logits thô vào nn.CrossEntropyLoss (không dùng Softmax trước)
    loss_t = nn.CrossEntropyLoss()(logits_t, y_t)
    loss_t.backward()

    return {
        "logits": logits_t.detach().numpy(),
        "loss": float(loss_t.item()),
        "dW1": layer1.weight.grad.numpy().copy(),
        "db1": layer1.bias.grad.numpy().copy(),
        "dW2": layer2.weight.grad.numpy().copy(),
        "db2": layer2.bias.grad.numpy().copy(),
    }


def trace_standard_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Minh họa luồng kích thước (N, d), (N, C, H, W) và (N, T, d_model) qua các tầng."""
    torch.manual_seed(SEED)

    # 1. Dữ liệu bảng (N, d)
    x_tab = torch.randn(4, 6)
    tab_proj = nn.Linear(6, 3)(x_tab)

    # 2. Batch ảnh (N, C, H, W) đi qua Conv2d -> Flatten -> Linear
    x_img = torch.randn(4, 3, 8, 8)
    conv = nn.Conv2d(in_channels=3, out_channels=5, kernel_size=3, padding=1)
    feat_map = torch.relu(conv(x_img))
    flat = nn.Flatten(start_dim=1)(feat_map)
    img_logits = nn.Linear(5 * 8 * 8, 10)(flat)

    # 3. Batch chuỗi văn bản (N, T, d_model) qua Linear áp dụng trên trục cuối
    x_seq = torch.randn(4, 12, 16)
    seq_proj = nn.Linear(16, 32)(x_seq)

    return {
        "tabular_in": tuple(x_tab.shape),
        "tabular_out": tuple(tab_proj.shape),
        "image_in": tuple(x_img.shape),
        "image_conv": tuple(feat_map.shape),
        "image_flat": tuple(flat.shape),
        "image_logits": tuple(img_logits.shape),
        "seq_in": tuple(x_seq.shape),
        "seq_out": tuple(seq_proj.shape),
    }


# === SNIPPET: hand_data | Batch và trọng số của ví dụ tính tay: N=2, d=2, h=2, K=2 ===
X_HAND = np.array([[1.0, 2.0], [2.0, -1.0]], dtype=np.float64)
Y_HAND = np.array([1, 0], dtype=np.int64)
HAND_PARAMS = {
    "W1": np.array([[0.5, -0.5], [1.0, 0.5]], dtype=np.float64),
    "b1": np.array([0.0, -0.5], dtype=np.float64),
    "W2": np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float64),
    "b2": np.array([0.0, 0.5], dtype=np.float64),
}
FD_TOL = 1e-6  # sai phân trung tâm với eps=1e-6 sai cỡ eps^2 cộng sai số làm tròn
PT_TOL = 1e-12  # cùng float64, chỉ khác thứ tự cộng


# === SNIPPET: main_run | Chạy cả bài: lan truyền xuôi, loss, kiểm tra gradient, shape ===
def main() -> None:
    X_hand, y_hand, params = X_HAND, Y_HAND, HAND_PARAMS

    logits_np, probs_np, cache = mlp_forward_scratch(
        X_hand, params["W1"], params["b1"], params["W2"], params["b2"]
    )
    loss_np, _ = cross_entropy_from_logits(logits_np, y_hand)
    grads_np = mlp_backward_from_cache(cache, y_hand, params["W2"])
    fd_diffs = finite_difference_check(X_hand, y_hand, params, eps=1e-6)
    pt_res = verify_with_pytorch(X_hand, y_hand, params)

    print("=== 1. Kiểm chứng Lan truyền xuôi (NumPy khớp tính tay) ===")
    print(f"Z1 shape {cache['Z1'].shape}: {np.round(cache['Z1'], 4).tolist()}")
    print(f"A1 shape {cache['A1'].shape}: {np.round(cache['A1'], 4).tolist()}")
    print(f"Z2 (logits) shape {logits_np.shape}: {np.round(logits_np, 4).tolist()}")
    print(f"Xác suất Softmax (từ LogSumExp): {np.round(probs_np, 4).tolist()}")
    print(f"Cross-Entropy NumPy: {loss_np:.6f}")
    print(f"Cross-Entropy PyTorch: {pt_res['loss']:.6f}")
    print(f"Logits NumPy khớp PyTorch: {bool(np.max(np.abs(logits_np - pt_res['logits'])) < PT_TOL)}")

    print("\n=== 2. Gradient giải tích so với sai phân hữu hạn và PyTorch ===")
    print(f"Ngưỡng: sai phân {FD_TOL:g}, PyTorch {PT_TOL:g}")
    for name in ("W1", "b1", "W2", "b2"):
        pt_diff = float(np.max(np.abs(grads_np["d" + name] - pt_res["d" + name])))
        print(f"{name}: khớp sai phân {fd_diffs[name] < FD_TOL}, khớp PyTorch {pt_diff < PT_TOL}")

    shapes = trace_standard_tensor_shapes()
    print("\n=== 3. Shape qua các tầng ===")
    print(f"Bảng {shapes['tabular_in']} -> Linear -> {shapes['tabular_out']}")
    print(f"Ảnh {shapes['image_in']} -> Conv2d -> {shapes['image_conv']}")
    print(f"-> Flatten -> {shapes['image_flat']} -> Linear -> {shapes['image_logits']}")
    print(f"Chuỗi {shapes['seq_in']} -> Linear -> {shapes['seq_out']}")


if __name__ == "__main__":
    main()
