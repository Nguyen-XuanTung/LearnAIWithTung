"""DL-04: Các hàm kích hoạt (Activation Functions) trong Deep Learning."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42


# === SNIPPET: elementwise_activations | Các hàm kích hoạt từng phần tử (NumPy) ===
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Tính hàm Sigmoid ổn định số học bằng cách tách nhánh theo dấu của z."""
    arr = np.asarray(z, dtype=np.float64)
    # Tránh tràn số exp(-z) khi z rất âm bằng công thức tương đương exp(z) / (1 + exp(z))
    pos_mask = arr >= 0
    out = np.empty_like(arr, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-arr[pos_mask]))
    exp_neg = np.exp(arr[~pos_mask])
    out[~pos_mask] = exp_neg / (1.0 + exp_neg)
    return out


def tanh_act(z: np.ndarray) -> np.ndarray:
    """Tính hàm Tanh đưa đầu ra về khoảng (-1, 1) đối xứng quanh 0."""
    return np.tanh(np.asarray(z, dtype=np.float64))


def relu(z: np.ndarray) -> np.ndarray:
    """Tính ReLU(z) = max(0, z), triệt tiêu phần âm để tạo biểu diễn thưa."""
    return np.maximum(0.0, np.asarray(z, dtype=np.float64))


def leaky_relu(z: np.ndarray, negative_slope: float = 0.1) -> np.ndarray:
    """Tính LeakyReLU giữ độ dốc nhỏ ở vùng âm để tránh neuron bị chết."""
    if negative_slope < 0.0:
        raise ValueError("Hệ số góc negative_slope phải không âm.")
    arr = np.asarray(z, dtype=np.float64)
    return np.where(arr >= 0.0, arr, negative_slope * arr)


def gelu_tanh(z: np.ndarray) -> np.ndarray:
    """Tính xấp xỉ GELU dạng tanh (khớp PyTorch F.gelu(..., approximate='tanh'))."""
    arr = np.asarray(z, dtype=np.float64)
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * arr * (1.0 + np.tanh(c * (arr + 0.044715 * (arr ** 3))))


# === SNIPPET: softmax_stability | Hàm Softmax ổn định số học theo trục cuối ===
def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Chuyển vector hoặc batch logits thành phân phối xác suất theo trục cuối."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError("Logits phải có ít nhất 1 chiều và không được rỗng.")
    # Trừ giá trị lớn nhất theo trục cuối để mọi số mũ <= 0, chống tràn exp
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


# === SNIPPET: tensor_shapes_and_dying_relu | Kiểm tra shape tensor, Dying ReLU và Vanishing Gradient ===
def inspect_shape_preservation() -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Xác minh hàm kích hoạt bảo toàn shape cho tensor bảng, ảnh CNN và chuỗi NLP."""
    # PyTorch seed kiểm soát CPU RNG tại đây; kết quả bit-for-bit giữa các GPU/backend khác nhau không được đảm bảo
    torch.manual_seed(SEED)
    x_tab = torch.randn(4, 8)
    x_img = torch.randn(2, 16, 8, 8)
    x_seq = torch.randn(2, 5, 12)
    return {
        "tabular_(N,d)": (tuple(x_tab.shape), tuple(F.relu(x_tab).shape)),
        "image_(N,C,H,W)": (tuple(x_img.shape), tuple(F.gelu(x_img).shape)),
        "sequence_(N,T,d_model)": (tuple(x_seq.shape), tuple(torch.softmax(x_seq, dim=-1).shape)),
    }


def measure_gradient_flow(activation_name: str, depth: int = 6, width: int = 32) -> float:
    """Đo chuẩn L2 của gradient tại tầng đầu tiên trong MLP sâu để thấy hiện tượng triệt tiêu gradient."""
    torch.manual_seed(SEED)
    act_factory = {
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "gelu": nn.GELU,
    }
    if activation_name not in act_factory:
        raise ValueError(f"Không hỗ trợ hàm kích hoạt: {activation_name}")

    layers: list[nn.Module] = []
    for _ in range(depth):
        lin = nn.Linear(width, width)
        # Dùng Xavier cho sigmoid/tanh và Kaiming cho relu/gelu để so sánh công bằng
        if activation_name in {"sigmoid", "tanh"}:
            nn.init.xavier_uniform_(lin.weight)
        else:
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        layers.append(act_factory[activation_name]())

    model = nn.Sequential(*layers)
    x = torch.randn(16, width)
    out = model(x).pow(2).mean()
    out.backward()
    first_grad = model[0].weight.grad
    assert first_grad is not None
    return float(first_grad.norm().item())


def measure_dead_neurons(negative_bias: float = -3.0) -> dict[str, float]:
    """Đo tỉ lệ neuron có đầu ra bằng 0 trên toàn batch khi bias bị đẩy sâu về vùng âm."""
    torch.manual_seed(SEED)
    x = torch.randn(64, 16)
    linear = nn.Linear(16, 32)
    with torch.no_grad():
        linear.bias.fill_(negative_bias)
    z = linear(x)

    relu_out = F.relu(z)
    leaky_out = F.leaky_relu(z, negative_slope=0.1)
    gelu_out = F.gelu(z)

    dead_relu = float((relu_out == 0).all(dim=0).float().mean().item())
    dead_leaky = float((leaky_out == 0).all(dim=0).float().mean().item())
    dead_gelu = float((gelu_out == 0).all(dim=0).float().mean().item())
    return {
        "relu_dead_ratio": dead_relu,
        "leaky_relu_dead_ratio": dead_leaky,
        "gelu_dead_ratio": dead_gelu,
    }


def main() -> None:
    # 1. Đối chiếu NumPy với PyTorch trên vector mẫu (gồm z = -0.8 giống playground)
    z_np = np.array([-2.0, -0.8, 0.0, 1.0, 2.0], dtype=np.float64)
    z_pt = torch.tensor(z_np, dtype=torch.float64)

    print("=== 1. Đối chiếu giá trị NumPy và PyTorch ===")
    pairs = [
        ("Sigmoid", sigmoid(z_np), torch.sigmoid(z_pt).numpy()),
        ("Tanh", tanh_act(z_np), torch.tanh(z_pt).numpy()),
        ("ReLU", relu(z_np), F.relu(z_pt).numpy()),
        ("LeakyReLU(0.1)", leaky_relu(z_np, 0.1), F.leaky_relu(z_pt, 0.1).numpy()),
        ("GELU(tanh)", gelu_tanh(z_np), F.gelu(z_pt, approximate="tanh").numpy()),
    ]
    for name, val_np, val_pt in pairs:
        max_diff = float(np.max(np.abs(val_np - val_pt)))
        print(f"{name:15s}: {np.round(val_np, 4).tolist()} | max_diff = {max_diff:.2e}")

    # 2. Tính tay tại z = -0.8 và Softmax ổn định số học
    logits_demo = np.array([-0.8, 0.5, -0.5], dtype=np.float64)
    probs_demo = stable_softmax(logits_demo)
    large_logits = np.array([1000.0, 1001.0, 999.0], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        naive_probs = np.exp(large_logits) / np.sum(np.exp(large_logits))
    safe_probs = stable_softmax(large_logits)
    pt_safe_probs = torch.softmax(torch.tensor(large_logits), dim=-1).numpy()

    print("\n=== 2. Softmax và ổn định số học ===")
    print("Softmax([-0.8, 0.5, -0.5]):", np.round(probs_demo, 4).tolist(), "| sum =", f"{probs_demo.sum():.4f}")
    print("Naive Softmax([1000, 1001, 999]):", naive_probs.tolist())
    print("Stable Softmax([1000, 1001, 999]):", np.round(safe_probs, 4).tolist())
    print("Max diff với torch.softmax:", f"{float(np.max(np.abs(safe_probs - pt_safe_probs))):.2e}")

    # 3. Kiểm tra bảo toàn shape tensor
    print("\n=== 3. Bảo toàn kích thước tensor ===")
    for label, (in_shape, out_shape) in inspect_shape_preservation().items():
        print(f"{label:24s}: {in_shape} -> {out_shape}")

    # 4. Vanishing gradient và Dying ReLU
    print("\n=== 4. Lan truyền gradient qua 6 tầng và Dying ReLU ===")
    print("Lưu ý: torch.manual_seed(42) cố định RNG trên CPU; kết quả giữa các backend/GPU khác nhau có thể sai khác nhỏ.")
    for act_name in ["sigmoid", "tanh", "relu", "gelu"]:
        grad_norm = measure_gradient_flow(act_name, depth=6, width=32)
        print(f"Grad norm tầng đầu ({act_name:7s}): {grad_norm:.6e}")

    dead_stats = measure_dead_neurons(negative_bias=-3.0)
    print(
        f"Tỉ lệ neuron chết khi bias=-3.0 -> "
        f"ReLU: {dead_stats['relu_dead_ratio']:.2%}, "
        f"LeakyReLU: {dead_stats['leaky_relu_dead_ratio']:.2%}, "
        f"GELU: {dead_stats['gelu_dead_ratio']:.2%}"
    )


if __name__ == "__main__":
    main()
