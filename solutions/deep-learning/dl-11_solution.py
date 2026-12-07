"""Lời giải bài tập DL-11: Tính độ lệch chuẩn khởi tạo Xavier/He và cắt chuẩn L2 cho gradient."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def compute_init_std(fan_in: int, fan_out: int, mode: str = "he") -> float:
    """Tính độ lệch chuẩn lý thuyết cho phân phối chuẩn theo quy tắc Xavier hoặc He."""
    if isinstance(fan_in, bool) or isinstance(fan_out, bool) or not isinstance(fan_in, int) or not isinstance(fan_out, int) or fan_in <= 0 or fan_out <= 0:
        raise ValueError("fan_in và fan_out phải là số nguyên dương >= 1.")

    normalized_mode = mode.strip().lower()
    if normalized_mode == "xavier":
        # Cân bằng phương sai lượt xuôi (1/fan_in) và lượt ngược (1/fan_out)
        std = float(np.sqrt(2.0 / (fan_in + fan_out)))
    elif normalized_mode == "he":
        # Bù hệ số 2 cho hàm ReLU do một nửa đầu vào âm bị cắt về 0
        std = float(np.sqrt(2.0 / fan_in))
    else:
        raise ValueError(f"Chế độ khởi tạo '{mode}' không hợp lệ. Chỉ nhận 'xavier' hoặc 'he'.")

    return round(std, 6)


def clip_gradients_l2(
    grads: list[np.ndarray], max_norm: float = 1.0
) -> tuple[list[np.ndarray], float, float]:
    """Cắt gradient theo chuẩn L2 toàn cục để ngăn bùng nổ gradient nhưng giữ nguyên hướng."""
    if max_norm <= 0.0:
        raise ValueError("max_norm phải lớn hơn 0.")
    if not isinstance(grads, (list, tuple)) or len(grads) == 0:
        raise ValueError("grads phải là danh sách không rỗng các mảng NumPy.")

    arrays = [np.asarray(g, dtype=np.float64) for g in grads]
    if any(arr.size == 0 for arr in arrays):
        raise ValueError("Không được chứa mảng gradient rỗng trong grads.")

    total_norm = float(np.sqrt(sum(float(np.sum(arr ** 2)) for arr in arrays)))

    if total_norm > max_norm:
        scale = max_norm / total_norm
        clipped = [arr * scale for arr in arrays]
    else:
        clipped = [arr.copy() for arr in arrays]

    new_norm = float(np.sqrt(sum(float(np.sum(arr ** 2)) for arr in clipped)))
    rounded_clipped = [np.round(arr, 6) for arr in clipped]
    return rounded_clipped, round(total_norm, 6), round(new_norm, 6)


def inspect_fan_in_out_and_init() -> dict[str, object]:
    """Dạng B (Đọc code): Tính fan_in/fan_out theo từng quy ước tensor và He std."""
    return {
        "linear_fan_in_out": (128, 64),
        "conv2d_fan_in_out": (27, 144),
        "seq_fan_in_out": (64, 256),
        "he_std_linear": round(float(np.sqrt(2.0 / 128)), 5),
    }


def fixed_clip_and_he_step(x: torch.Tensor, y: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi zero-init trọng số và đặt clip_grad_norm_ trước optimizer.step()."""
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 16),
        nn.ReLU(),
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )
    for m in model:
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(m.bias)

    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    opt.zero_grad()
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    raw_norm = float(nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item())
    grads_after = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])
    clipped_norm = float(torch.linalg.vector_norm(grads_after, ord=2).item())
    row_diff = float(torch.max(torch.abs(model[0].weight.grad[0] - model[0].weight.grad[1])).item())
    opt.step()

    return {
        "loss_before": round(float(loss.item()), 4),
        "raw_norm": round(raw_norm, 4),
        "clipped_norm": round(clipped_norm, 4),
        "symmetry_broken": row_diff > 1e-6,
    }


def compare_relu_init_strategies() -> dict[str, dict[str, float]]:
    """Dạng D (So sánh): So sánh ZeroInit, Small_0.01, Xavier và He trên mạng ReLU 6 tầng."""
    rng = np.random.default_rng(42)
    half = 100
    a0, r0 = rng.uniform(0, 2 * np.pi, half), 0.5 + rng.normal(0.0, 0.12, half)
    a1, r1 = rng.uniform(0, 2 * np.pi, half), 1.3 + rng.normal(0.0, 0.12, half)
    X_np = np.vstack([
        np.stack([r0 * np.cos(a0), r0 * np.sin(a0)], axis=1),
        np.stack([r1 * np.cos(a1), r1 * np.sin(a1)], axis=1),
    ]).astype(np.float32)
    y_np = np.concatenate([np.zeros(half), np.ones(half)]).astype(np.int64)
    perm = rng.permutation(200)
    X = torch.from_numpy(X_np[perm])
    y = torch.from_numpy(y_np[perm])

    criterion = nn.CrossEntropyLoss()
    res: dict[str, dict[str, float]] = {}
    for strategy in ("ZeroInit", "Small_0.01", "Xavier", "He"):
        torch.manual_seed(42)
        mods: list[nn.Module] = []
        in_d = 2
        for _ in range(6):
            lin = nn.Linear(in_d, 48)
            if strategy == "ZeroInit":
                nn.init.zeros_(lin.weight)
            elif strategy == "Small_0.01":
                nn.init.normal_(lin.weight, mean=0.0, std=0.01)
            elif strategy == "Xavier":
                nn.init.xavier_normal_(lin.weight)
            else:
                nn.init.kaiming_normal_(lin.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(lin.bias)
            mods.extend([lin, nn.ReLU()])
            in_d = 48
        head = nn.Linear(48, 2)
        nn.init.xavier_normal_(head.weight)
        nn.init.zeros_(head.bias)
        mods.append(head)
        net = nn.Sequential(*mods)

        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        g_ep1 = 0.0
        final_loss = 0.0
        for ep in range(1, 81):
            opt.zero_grad()
            loss = criterion(net(X), y)
            loss.backward()
            if ep == 1:
                g_ep1 = float(net[0].weight.grad.norm(2).item())
            opt.step()
            final_loss = float(loss.item())
        with torch.no_grad():
            acc = float((net(X).argmax(dim=1) == y).float().mean().item())
        res[strategy] = {
            "final_loss": round(final_loss, 4),
            "train_acc": round(acc, 4),
            "grad_w1_ep1": round(g_ep1, 4),
        }
    return res


if __name__ == "__main__":
    print("std_xavier(128, 64) =", compute_init_std(128, 64, mode="xavier"))
    print("std_he(128, 64) =", compute_init_std(128, 64, mode="he"))

    g1 = np.array([[3.0, 0.0], [0.0, 4.0]])
    g2 = np.array([12.0])
    clipped_list, norm_before, norm_after = clip_gradients_l2([g1, g2], max_norm=2.6)
    print(f"norm_before = {norm_before} | norm_after = {norm_after}")
    print("clipped[0] =", clipped_list[0].tolist())
    print("clipped[1] =", clipped_list[1].tolist())
    print("EX2:", inspect_fan_in_out_and_init())
    torch.manual_seed(42)
    x_in = torch.randn(16, 8) * 3.0
    y_in = (x_in[:, 0] > 0).long()
    print("EX3:", fixed_clip_and_he_step(x_in, y_in))
    print("EX4:", compare_relu_init_strategies())
