"""Lời giải tham khảo DL-04 (4 dạng bài tập): Hàm kích hoạt ReLU, GELU, Sigmoid và Softmax."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def analyze_activation_snippet() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích Softmax dim=-1, shape và Dying ReLU."""
    return {
        "softmax_dim": -1,
        "sum_axis_size": 10,
        "output_shape": "(4, 5, 10)",
        "relu_neg_grad": 0.0,
    }


def build_mlp_with_activation(in_dim: int, hidden_dim: int, out_dim: int, act_name: str) -> nn.Module:
    """Dạng B (Chỉnh sửa code): Xây dựng MLP linh hoạt chọn relu, gelu, silu hoặc leaky_relu."""
    factories: dict[str, nn.Module] = {
        "relu": nn.ReLU(),
        "gelu": nn.GELU(),
        "silu": nn.SiLU(),
        "leaky_relu": nn.LeakyReLU(0.1),
    }
    key = act_name.strip().lower()
    if key not in factories:
        raise ValueError(f"act_name '{act_name}' không hợp lệ.")
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        factories[key],
        nn.Linear(hidden_dim, out_dim),
    )


def fixed_softmax_and_bce_logits(logits_mc: torch.Tensor, logits_bin: torch.Tensor, y_bin: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi Softmax(dim=0) sai trục và Sigmoid đặt trước BCEWithLogitsLoss."""
    # Đúng: Softmax chuẩn hóa theo dim=-1 (theo từng mẫu)
    probs_mc = torch.softmax(logits_mc, dim=-1)
    row_sums = [round(float(v), 4) for v in probs_mc.sum(dim=-1)]

    # Đúng: truyền thẳng raw logits vào BCEWithLogitsLoss (không gọi sigmoid trước)
    bce_loss = float(nn.BCEWithLogitsLoss()(logits_bin, y_bin).item())
    return {
        "row_sums": row_sums,
        "bce_loss": round(bce_loss, 4),
    }


def compare_gradient_norms_by_activation() -> dict[str, float]:
    """Dạng D (So sánh): Đo chuẩn gradient tầng đầu qua 6 tầng Linear cho Sigmoid, Tanh, ReLU, GELU."""
    results: dict[str, float] = {}
    for name, act_cls in [
        ("Sigmoid", nn.Sigmoid),
        ("Tanh", nn.Tanh),
        ("ReLU", nn.ReLU),
        ("GELU", nn.GELU),
    ]:
        torch.manual_seed(42)
        layers: list[nn.Module] = []
        for _ in range(6):
            lin = nn.Linear(32, 32)
            if act_cls in (nn.Sigmoid, nn.Tanh):
                nn.init.xavier_normal_(lin.weight)
            else:
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)
            layers.extend([lin, act_cls()])
        net = nn.ModuleList(layers)
        h = torch.randn(64, 32)
        for m in net:
            h = m(h)
        (h**2).mean().backward()
        results[name] = round(float(net[0].weight.grad.norm().item()), 6)
    return results


if __name__ == "__main__":
    print("EX1:", analyze_activation_snippet())
    torch.manual_seed(42)
    m_gelu = build_mlp_with_activation(4, 12, 3, "gelu")
    h_act = m_gelu[1](m_gelu[0](torch.randn(5, 4)))
    print("EX2:", {"out_shape": tuple(m_gelu(torch.randn(5, 4)).shape), "gelu_min": round(float(h_act.min().item()), 4)})
    print(
        "EX3:",
        fixed_softmax_and_bce_logits(
            torch.tensor([[2.0, 1.0, 0.0], [0.5, 1.5, 2.5]]),
            torch.tensor([[4.0], [-3.0]]),
            torch.tensor([[1.0], [0.0]]),
        ),
    )
    print("EX4:", compare_gradient_norms_by_activation())
