"""DL-07: Backpropagation ở mức trực giác và Autograd trong PyTorch."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: hand_chain_rule | Kiểm chứng phép tính tay trong bài bằng Autograd ===
def check_hand_calculation() -> None:
    """Hai mạng nhỏ trong bài giảng: PyTorch phải cho đúng các số đã tính tay."""
    print("=== 0. Đối chiếu phép tính tay với Autograd ===")
    x, y = torch.tensor(2.0), torch.tensor(7.0)

    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    loss = (w * x + b - y) ** 2
    loss.backward()
    print(f"Mạng 1 tầng: L={loss.item():.2f} | dL/dw={w.grad.item():.2f} | dL/db={b.grad.item():.2f}")
    with torch.no_grad():
        w_new, b_new = w - 0.01 * w.grad, b - 0.01 * b.grad
        loss_new = (w_new * x + b_new - y) ** 2
    print(f"Sau 1 bước (lr=0.01): w={w_new.item():.2f}, b={b_new.item():.2f}, L={loss_new.item():.2f}")

    for w1_value in (0.5, -0.5):
        w1 = torch.tensor(w1_value, requires_grad=True)
        w2 = torch.tensor(3.0, requires_grad=True)
        h = torch.relu(w1 * x)
        loss2 = (w2 * h - y) ** 2
        loss2.backward()
        print(
            f"Mạng 2 tầng, w1={w1_value:+.1f}: h={h.item():.1f} | L={loss2.item():.1f} | "
            f"dL/dw1={w1.grad.item():.1f} | dL/dw2={w2.grad.item():.1f}"
        )
    print()


# === SNIPPET: autograd_graph_trace | Theo dõi đồ thị tính toán, grad_fn, retain_grad và cổng ReLU ===
def inspect_autograd_graph() -> None:
    """Quan sát Chain Rule tự động của PyTorch Autograd qua mạng 2-2-1."""
    print("=== 1. Đồ thị tính toán Autograd, grad_fn và cổng ReLU ===")
    X = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    y = torch.tensor([[1.0]], dtype=torch.float32)

    fc1 = nn.Linear(2, 2)
    fc2 = nn.Linear(2, 1)
    with torch.no_grad():
        fc1.weight.copy_(torch.tensor([[0.5, 0.5], [-0.5, 0.2]]))
        fc1.bias.zero_()
        fc2.weight.copy_(torch.tensor([[0.8, -1.2]]))
        fc2.bias.copy_(torch.tensor([0.3]))

    z1 = fc1(X)
    a1 = torch.relu(z1)
    y_hat = fc2(a1)
    loss = 0.5 * torch.mean((y_hat - y) ** 2)

    # PyTorch mặc định chỉ giữ .grad ở leaf tensor; muốn đọc node trung gian cần .retain_grad()
    z1.retain_grad()
    a1.retain_grad()

    print(f"z1={z1.detach().numpy().tolist()} | grad_fn={type(z1.grad_fn).__name__} | is_leaf={z1.is_leaf}")
    print(f"a1={a1.detach().numpy().tolist()} | grad_fn={type(a1.grad_fn).__name__}")
    print(f"fc1.weight.is_leaf={fc1.weight.is_leaf} | loss={loss.item():.4f}")

    loss.backward()
    print(f"dL/da1 (ngược dòng vào ReLU): {a1.grad.numpy().tolist()}")
    print(f"dL/dz1 (cổng ReLU khóa phần tử <= 0): {z1.grad.numpy().tolist()}")
    print(f"fc1.weight.grad:\n{fc1.weight.grad.numpy()}")
    print(f"fc2.weight.grad: {fc2.weight.grad.numpy().tolist()}")


# === SNIPPET: zero_grad_and_finite_diff | Cộng dồn gradient, no_grad() và đối chiếu sai phân ===
def verify_zero_grad_and_finite_diff() -> None:
    """Chứng minh cơ chế cộng dồn .grad, detach/no_grad và kiểm tra với sai phân trung tâm."""
    print("\n=== 2. Cộng dồn .grad, torch.no_grad() và kiểm tra sai phân trung tâm ===")
    layer = nn.Linear(3, 2, dtype=torch.float64)
    torch.manual_seed(SEED)
    X = torch.randn(4, 3, dtype=torch.float64)
    y = torch.randn(4, 2, dtype=torch.float64)
    criterion = nn.MSELoss()

    # Lượt 1
    loss1 = criterion(layer(X), y)
    loss1.backward()
    g1 = layer.weight.grad.clone()

    # Lượt 2 quên zero_grad(): PyTorch cộng dồn thành 2 * g1
    loss2 = criterion(layer(X), y)
    loss2.backward()
    ratio = float((layer.weight.grad.norm() / g1.norm()).item())
    print(f"Quên zero_grad() sau 2 lượt giống nhau -> ||grad|| tăng gấp {ratio:.1f}x")

    # Đối chiếu gradient Autograd với sai phân trung tâm (f(w+h) - f(w-h)) / 2h trên float64
    layer.zero_grad(set_to_none=True)
    criterion(layer(X), y).backward()
    autograd_g = layer.weight.grad.clone()

    h = 1e-6
    num_g = torch.zeros_like(layer.weight)
    with torch.no_grad():
        for r in range(layer.weight.shape[0]):
            for c in range(layer.weight.shape[1]):
                orig = float(layer.weight[r, c].item())
                layer.weight[r, c] = orig + h
                lp = float(criterion(layer(X), y).item())
                layer.weight[r, c] = orig - h
                lm = float(criterion(layer(X), y).item())
                layer.weight[r, c] = orig
                num_g[r, c] = (lp - lm) / (2.0 * h)

    # Sai số làm tròn của sai phân trung tâm cỡ eps * |L| / h, khoảng 1e-10 với h = 1e-6 trên float64.
    # Chữ số cụ thể của sai số này đổi theo CPU và thư viện BLAS, nên ta chỉ in phép so với ngưỡng 1e-7:
    # lớn gấp nghìn lần mức nhiễu làm tròn, nhưng nhỏ hơn rất nhiều so với độ lớn gradient (cỡ 0,1 tới 1).
    max_diff = float(torch.max(torch.abs(autograd_g - num_g)).item())
    grad_scale = float(torch.max(torch.abs(autograd_g)).item())
    print(f"Gradient lớn nhất (Autograd): {grad_scale:.2f}")
    print(f"Sai lệch tối đa giữa Autograd và sai phân trung tâm (float64) dưới 1e-7: {max_diff < 1e-7}")

    with torch.no_grad():
        y_infer = layer(X)
    print(f"Trong torch.no_grad(): requires_grad={y_infer.requires_grad}, grad_fn={y_infer.grad_fn}")


# === SNIPPET: gradient_health_monitor | Giám sát triệt tiêu và bùng nổ gradient qua Autograd ===
def monitor_gradient_norms() -> None:
    """Đo chuẩn gradient từng tầng trong mạng 8 lớp để phát hiện triệt tiêu và bùng nổ."""
    print("\n=== 3. Chẩn đoán triệt tiêu vs bùng nổ gradient bằng .grad.norm() ===")
    for label, act_cls, init_std in [
        ("Sigmoid + std=0.5 (Triệt tiêu)", nn.Sigmoid, 0.5),
        ("ReLU + He init (Ổn định)      ", nn.ReLU, None),
        ("ReLU + std=0.35 (Bùng nổ)     ", nn.ReLU, 0.35),
    ]:
        torch.manual_seed(SEED)
        layers: list[nn.Module] = []
        for _ in range(8):
            lin = nn.Linear(32, 32, bias=False)
            if init_std is None:
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            else:
                nn.init.normal_(lin.weight, mean=0.0, std=init_std)
            layers.extend([lin, act_cls()])
        net = nn.ModuleList(layers)
        h = torch.randn(32, 32)
        for m in net:
            h = m(h)
        (h**2).mean().backward()
        g_first = float(net[0].weight.grad.norm().item())
        g_last = float(net[-2].weight.grad.norm().item())
        print(f"  {label} -> L1 grad_norm={g_first:.4e} | L8 grad_norm={g_last:.4e}")


def main() -> None:
    set_seed(SEED)
    check_hand_calculation()
    inspect_autograd_graph()
    verify_zero_grad_and_finite_diff()
    monitor_gradient_norms()


if __name__ == "__main__":
    main()
