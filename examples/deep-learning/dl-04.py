"""DL-04: Hàm kích hoạt ReLU, GELU, Sigmoid và Softmax thực hành với PyTorch."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: pytorch_activations_and_softmax | So sánh ReLU, LeakyReLU, GELU, SiLU, Sigmoid và Softmax ===
def inspect_pytorch_activations() -> None:
    """Kiểm tra đầu ra các hàm kích hoạt PyTorch và tính ổn định của Softmax."""
    print("=== 1. Các hàm kích hoạt PyTorch và Softmax ổn định số học ===")
    z = torch.tensor([-2.0, -0.8, 0.0, 1.0, 2.0], dtype=torch.float32)

    acts = {
        "ReLU": nn.ReLU()(z),
        "LeakyReLU(0.1)": nn.LeakyReLU(0.1)(z),
        "GELU": nn.GELU()(z),
        "SiLU": nn.SiLU()(z),
        "Sigmoid": nn.Sigmoid()(z),
        "Tanh": nn.Tanh()(z),
    }
    print("Đầu vào z       :", z.tolist())
    for name, val in acts.items():
        print(f"  {name:<14}: {[round(float(v), 4) for v in val]}")

    # Softmax ổn định trên logits thông thường và logits cực lớn (không bị NaN)
    logits = torch.tensor([[-0.8, 0.5, -0.5]], dtype=torch.float32)
    extreme = torch.tensor([[1000.0, 1001.0, 999.0]], dtype=torch.float32)
    p_norm = torch.softmax(logits, dim=-1)[0]
    p_ext = torch.softmax(extreme, dim=-1)[0]
    print(f"Softmax [-0.8, 0.5, -0.5] : {[round(float(v), 4) for v in p_norm]} (sum={p_norm.sum().item():.1f})")
    print(f"Softmax [1000, 1001, 999] : {[round(float(v), 4) for v in p_ext]} (sum={p_ext.sum().item():.1f})")

    # Kiểm tra bảo toàn shape cho bảng, ảnh và chuỗi
    x_tab = torch.randn(4, 8)
    x_img = torch.randn(2, 16, 8, 8)
    x_seq = torch.randn(2, 5, 12)
    print(
        f"Bảo toàn shape -> Bảng ReLU: {tuple(F.relu(x_tab).shape)} | "
        f"Ảnh GELU: {tuple(F.gelu(x_img).shape)} | Chuỗi Softmax(dim=-1): {tuple(torch.softmax(x_seq, dim=-1).shape)}"
    )


# === SNIPPET: gradient_flow_and_dying_relu | Đo dòng gradient theo độ sâu và Dying ReLU ===
def build_deep_mlp(act_cls: type[nn.Module], width: int = 32, depth: int = 6) -> nn.ModuleList:
    """Tạo chuỗi tầng tuyến tính xen kẽ hàm kích hoạt để đo gradient ở tầng đầu."""
    layers: list[nn.Module] = []
    for _ in range(depth):
        lin = nn.Linear(width, width)
        if act_cls in (nn.Sigmoid, nn.Tanh):
            nn.init.xavier_normal_(lin.weight)
        else:
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        layers.append(act_cls())
    return nn.ModuleList(layers)


def inspect_gradient_flow_and_dying_relu() -> None:
    """So sánh chuẩn gradient tầng 1 giữa Sigmoid/Tanh/ReLU/GELU/SiLU và bẫy Dying ReLU."""
    print("\n=== 2. Dòng chảy gradient qua 6 tầng và hiện tượng Dying ReLU ===")
    for name, act_cls in [
        ("Sigmoid", nn.Sigmoid),
        ("Tanh", nn.Tanh),
        ("ReLU", nn.ReLU),
        ("LeakyReLU", nn.LeakyReLU),
        ("GELU", nn.GELU),
        ("SiLU", nn.SiLU),
    ]:
        torch.manual_seed(SEED)
        x = torch.randn(64, 32)
        net = build_deep_mlp(act_cls, width=32, depth=6)
        h = x
        for layer in net:
            h = layer(h)
        loss = (h**2).mean()
        loss.backward()
        grad_l1 = float(net[0].weight.grad.norm().item())
        grad_last = float(net[-2].weight.grad.norm().item())
        print(f"  {name:<10} | grad_norm tầng 1 = {grad_l1:.4e} | grad_norm tầng 6 = {grad_last:.4e}")

    # Minh họa Dying ReLU khi learning rate quá lớn đẩy bias về âm sâu (-3.0)
    torch.manual_seed(SEED)
    lin = nn.Linear(8, 32)
    with torch.no_grad():
        lin.bias.fill_(-3.0)
    z = lin(torch.randn(128, 8))
    dead_relu = float((F.relu(z).abs().sum(dim=0) == 0).float().mean().item())
    dead_leaky = float((F.leaky_relu(z, negative_slope=0.1).abs().sum(dim=0) == 0).float().mean().item())
    dead_gelu = float((F.gelu(z).abs().sum(dim=0) == 0).float().mean().item())
    print(f"Tỷ lệ neuron tắt hoàn toàn khi bias=-3.0 -> ReLU: {dead_relu*100:.2f}% | LeakyReLU: {dead_leaky*100:.2f}% | GELU: {dead_gelu*100:.2f}%")


# === SNIPPET: plot_activation_curves | Vẽ đồ thị hàm kích hoạt ở chế độ non-GUI ===
def verify_activation_plot() -> None:
    """Tạo biểu đồ hàm kích hoạt trên CPU và đóng ngay để không rò rỉ bộ nhớ."""
    z = torch.linspace(-4.0, 4.0, 200)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(z.numpy(), torch.relu(z).numpy(), label="ReLU")
    ax.plot(z.numpy(), F.gelu(z).numpy(), label="GELU")
    ax.plot(z.numpy(), torch.sigmoid(z).numpy(), label="Sigmoid")
    ax.plot(z.numpy(), torch.tanh(z).numpy(), label="Tanh")
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.legend()
    ax.set_title("Activation Curves")
    plt.close(fig)
    print("\n=== 3. Kiểm tra trực quan hóa matplotlib (non-GUI) ===")
    print("Đã vẽ và đóng biểu đồ 4 hàm kích hoạt thành công trên [-4.0, 4.0].")


def main() -> None:
    set_seed(SEED)
    inspect_pytorch_activations()
    inspect_gradient_flow_and_dying_relu()
    verify_activation_plot()


if __name__ == "__main__":
    main()
