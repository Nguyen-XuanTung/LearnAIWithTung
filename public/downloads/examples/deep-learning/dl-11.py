"""DL-11: Khởi tạo trọng số (Xavier/He) và vấn đề triệt tiêu, bùng nổ gradient."""

from __future__ import annotations

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU.

    Lưu ý: torch.manual_seed(SEED) cố định bộ sinh ngẫu nhiên trên CPU hiện tại,
    nhưng tính tất định tuyệt đối giữa các backend phần cứng hoặc GPU khác nhau
    không được đảm bảo.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: symmetry_breaking | Phá vỡ tính đối xứng (Symmetry Breaking) khi khởi tạo trọng số ===
def demonstrate_symmetry_breaking() -> None:
    """Chứng minh vì sao khởi tạo toàn bộ trọng số bằng 0 làm mọi neuron ẩn học giống hệt nhau."""
    print("=== 1. PHÁ VỠ TÍNH ĐỐI XỨNG (SYMMETRY BREAKING) ===")
    set_seed(SEED)

    # Batch đầu vào (N=4, d_in=3) và nhãn nhị phân (N=4, 1)
    X = torch.tensor(
        [[1.0, -0.5, 0.2], [0.4, 1.2, -0.8], [-1.1, 0.3, 0.9], [0.7, -0.2, 1.5]],
        dtype=torch.float32,
    )
    y = torch.tensor([[1.0], [0.0], [1.0], [0.0]], dtype=torch.float32)

    for mode in ("zero_init", "random_init"):
        model = nn.Sequential(
            nn.Linear(3, 3, bias=True),
            nn.Tanh(),
            nn.Linear(3, 1, bias=True),
        )
        with torch.no_grad():
            if mode == "zero_init":
                # Khởi tạo toàn 0 khiến mọi neuron trong lớp ẩn có cùng phép biến đổi tuyến tính
                nn.init.zeros_(model[0].weight)
                nn.init.zeros_(model[0].bias)
                nn.init.constant_(model[2].weight, 0.5)
                nn.init.zeros_(model[2].bias)
            else:
                nn.init.normal_(model[0].weight, mean=0.0, std=0.5)
                nn.init.zeros_(model[0].bias)
                nn.init.normal_(model[2].weight, mean=0.0, std=0.5)
                nn.init.zeros_(model[2].bias)

        pred = model(X)
        loss = 0.5 * torch.mean((pred - y) ** 2)
        model.zero_grad()
        loss.backward()

        grad_w1 = model[0].weight.grad.detach().numpy()
        # Kiểm tra độ chênh lệch lớn nhất giữa hàng 0 và hàng 1 của W1 (hai neuron ẩn khác nhau)
        row_diff = float(np.max(np.abs(grad_w1[0] - grad_w1[1])))
        print(f"[{mode}] Loss = {loss.item():.6f} | max|grad_row0 - grad_row1| = {row_diff:.6e}")
        print(f"  grad_W1 (shape {grad_w1.shape}):\n{np.round(grad_w1, 6)}")


# === SNIPPET: activation_variance_flow | Lan truyền phương sai qua mạng sâu 10 tầng ===
def _measure_10_layer_flow(
    activation_name: str,
    init_mode: str,
    num_layers: int = 10,
    width: int = 256,
    batch_size: int = 512,
) -> tuple[list[float], list[float]]:
    """Đo độ lệch chuẩn giá trị kích hoạt (lượt xuôi) và chuẩn gradient (lượt ngược) ở 10 tầng."""
    set_seed(SEED)
    layers: list[nn.Module] = []
    act_cls = nn.Tanh if activation_name == "tanh" else nn.ReLU

    for _ in range(num_layers):
        lin = nn.Linear(width, width, bias=False)
        if init_mode == "small_0.01":
            nn.init.normal_(lin.weight, mean=0.0, std=0.01)
        elif init_mode == "large_1.0":
            nn.init.normal_(lin.weight, mean=0.0, std=1.0)
        elif init_mode == "large_0.2":
            nn.init.normal_(lin.weight, mean=0.0, std=0.2)
        elif init_mode == "xavier":
            # Phương sai 2 / (n_in + n_out) giữ ổn định cho tuyến tính và vùng gần 0 của tanh
            nn.init.xavier_normal_(lin.weight, gain=1.0)
        elif init_mode == "he":
            # Hệ số 2 / n_in bù lại việc ReLU triệt tiêu nửa âm của phân phối đối xứng
            nn.init.kaiming_normal_(lin.weight, mode="fan_in", nonlinearity="relu")
        else:
            raise ValueError(f"Chế độ khởi tạo không hợp lệ: {init_mode}")
        layers.append(lin)
        layers.append(act_cls())

    X = torch.randn(batch_size, width)
    y_target = torch.randn(batch_size, width)

    act_stds: list[float] = []
    h = X
    for idx in range(0, len(layers), 2):
        h = layers[idx](h)
        h = layers[idx + 1](h)
        act_stds.append(float(h.detach().std().item()))

    loss = 0.5 * torch.mean((h - y_target) ** 2)
    loss.backward()

    grad_norms: list[float] = []
    for idx in range(0, len(layers), 2):
        g = layers[idx].weight.grad
        grad_norms.append(float(g.norm(2).item()) if g is not None else 0.0)

    return act_stds, grad_norms


def demonstrate_variance_flow() -> None:
    """So sánh độ ổn định của activation std và gradient norm qua 10 tầng giữa các cách khởi tạo."""
    print("\n=== 2. LAN TRUYỀN PHƯƠNG SAI QUA MẠNG SÂU 10 TẦNG (N=512, d=256) ===")
    configs = [
        ("tanh", "small_0.01", "Tanh + std=0.01 (quá nhỏ)"),
        ("tanh", "large_1.0", "Tanh + std=1.0 (quá lớn, bão hòa)"),
        ("tanh", "xavier", "Tanh + Xavier Normal"),
        ("relu", "xavier", "ReLU + Xavier Normal (thiếu hệ số 2)"),
        ("relu", "he", "ReLU + He Normal (Kaiming)"),
        ("relu", "large_0.2", "ReLU + std=0.2 (bùng nổ)"),
    ]
    for act_name, init_mode, label in configs:
        act_stds, grad_norms = _measure_10_layer_flow(act_name, init_mode)
        print(
            f"{label:38s} | act_std: L1={act_stds[0]:.4f}, L5={act_stds[4]:.4e}, L10={act_stds[9]:.4e} "
            f"| grad_norm: L1={grad_norms[0]:.4e}, L10={grad_norms[9]:.4e}"
        )


# === SNIPPET: init_and_clipping_pytorch | Shape tensor chuẩn (N, d), (N, C, H, W), (N, T, d_model) và Gradient Clipping ===
def demonstrate_shapes_and_clipping() -> None:
    """Kiểm tra fan_in/fan_out theo quy ước tensor và minh họa clip_grad_norm_."""
    print("\n=== 3. QUY ƯỚC TENSOR VÀ GRADIENT CLIPPING ===")
    set_seed(SEED)

    # a) Bảng / MLP (N, d): fan_in = d_in, fan_out = d_out
    lin_tab = nn.Linear(128, 64)
    nn.init.kaiming_normal_(lin_tab.weight, mode="fan_in", nonlinearity="relu")
    fan_in_tab, fan_out_tab = nn.init._calculate_fan_in_and_fan_out(lin_tab.weight)
    x_tab = torch.randn(16, 128)
    print(
        f"Tabular (N, d)   {tuple(x_tab.shape)} -> Linear weight {tuple(lin_tab.weight.shape)} "
        f"| fan_in={fan_in_tab}, fan_out={fan_out_tab}, weight_std={lin_tab.weight.std().item():.5f} "
        f"(ly_thuyet={np.sqrt(2.0 / fan_in_tab):.5f})"
    )

    # b) Ảnh 2D / CNN (N, C, H, W): fan_in = C_in * k_h * k_w
    conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
    nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="relu")
    fan_in_cv, fan_out_cv = nn.init._calculate_fan_in_and_fan_out(conv.weight)
    x_img = torch.randn(4, 3, 8, 8)
    print(
        f"Image (N,C,H,W)  {tuple(x_img.shape)} -> Conv2d weight {tuple(conv.weight.shape)} "
        f"| fan_in={fan_in_cv}, fan_out={fan_out_cv}, weight_std={conv.weight.std().item():.5f} "
        f"(ly_thuyet={np.sqrt(2.0 / fan_in_cv):.5f})"
    )

    # c) Chuỗi / Transformer (N, T, d_model): chiếu trên chiều cuối d_model
    proj_seq = nn.Linear(64, 256)
    nn.init.xavier_uniform_(proj_seq.weight)
    fan_in_seq, fan_out_seq = nn.init._calculate_fan_in_and_fan_out(proj_seq.weight)
    x_seq = torch.randn(4, 12, 64)
    y_seq = proj_seq(x_seq)
    print(
        f"Sequence (N,T,d) {tuple(x_seq.shape)} -> out {tuple(y_seq.shape)} "
        f"| fan_in={fan_in_seq}, fan_out={fan_out_seq}, weight_std={proj_seq.weight.std().item():.5f} "
        f"(ly_thuyet_xavier_u={np.sqrt(2.0 / (fan_in_seq + fan_out_seq)):.5f})"
    )

    # d) Bùng nổ gradient trên chuỗi tuyến tính sâu T=20 bước và khắc phục bằng clip_grad_norm_
    # Khi nhân lặp lại hệ số 1.25 qua 20 tầng, 1.25^20 ~ 86.74 làm gradient phình to.
    depth = 20
    chain_weights = nn.ParameterList(
        [nn.Parameter(torch.tensor([[1.25, 0.0], [0.0, 1.25]])) for _ in range(depth)]
    )
    h = torch.tensor([[1.0, -1.0]])
    for W in chain_weights:
        h = h @ W
    loss = 0.5 * torch.sum(h ** 2)
    loss.backward()

    # Lưu bản sao vector gradient ban đầu để đo độ bảo toàn hướng sau khi cắt
    grads_before = torch.cat([p.grad.detach().reshape(-1) for p in chain_weights])
    total_norm_before = torch.linalg.vector_norm(grads_before, ord=2).item()

    max_norm = 1.0
    returned_norm = float(nn.utils.clip_grad_norm_(chain_weights, max_norm=max_norm).item())

    grads_after = torch.cat([p.grad.detach().reshape(-1) for p in chain_weights])
    total_norm_after = torch.linalg.vector_norm(grads_after, ord=2).item()
    cosine_sim = float(
        torch.nn.functional.cosine_similarity(grads_before.unsqueeze(0), grads_after.unsqueeze(0)).item()
    )
    print(
        f"Gradient Clipping (T={depth}, scale=1.25): norm_truoc={total_norm_before:.4f} "
        f"(clip_return={returned_norm:.4f}) -> norm_sau={total_norm_after:.4f} "
        f"| cosine_similarity={cosine_sim:.6f}"
    )


# === SNIPPET: training_comparison | So sánh hội tụ mạng 6 tầng ReLU với std=0.01, Xavier và He ===
def _make_concentric_rings(n_samples: int = 400) -> tuple[torch.Tensor, torch.Tensor]:
    """Tạo bộ dữ liệu 2 vòng tròn đồng tâm phi tuyến (N, 2) trong NumPy/PyTorch."""
    rng = np.random.default_rng(SEED)
    half = n_samples // 2
    angles_0 = rng.uniform(0, 2 * np.pi, size=half)
    r_0 = 0.5 + rng.normal(0.0, 0.12, size=half)
    angles_1 = rng.uniform(0, 2 * np.pi, size=n_samples - half)
    r_1 = 1.3 + rng.normal(0.0, 0.12, size=n_samples - half)

    X0 = np.stack([r_0 * np.cos(angles_0), r_0 * np.sin(angles_0)], axis=1)
    X1 = np.stack([r_1 * np.cos(angles_1), r_1 * np.sin(angles_1)], axis=1)
    X = np.vstack([X0, X1]).astype(np.float32)
    y = np.concatenate([np.zeros(half), np.ones(n_samples - half)]).astype(np.int64)

    perm = rng.permutation(n_samples)
    return torch.from_numpy(X[perm]), torch.from_numpy(y[perm])


def _build_deep_relu_classifier(init_strategy: str, width: int = 64, hidden_layers: int = 6) -> nn.Module:
    """Xây dựng MLP 6 tầng ẩn ReLU để kiểm tra khả năng huấn luyện theo cách khởi tạo."""
    modules: list[nn.Module] = []
    in_dim = 2
    for _ in range(hidden_layers):
        lin = nn.Linear(in_dim, width)
        if init_strategy == "small":
            nn.init.normal_(lin.weight, mean=0.0, std=0.01)
        elif init_strategy == "xavier":
            nn.init.xavier_normal_(lin.weight)
        elif init_strategy == "he":
            nn.init.kaiming_normal_(lin.weight, mode="fan_in", nonlinearity="relu")
        else:
            raise ValueError(f"Chiến lược không hỗ trợ: {init_strategy}")
        nn.init.zeros_(lin.bias)
        modules.append(lin)
        modules.append(nn.ReLU())
        in_dim = width

    head = nn.Linear(width, 2)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    modules.append(head)
    return nn.Sequential(*modules)


def demonstrate_training_convergence() -> None:
    """Huấn luyện mạng 6 tầng ReLU trong 120 bước SGD để thấy tác động thực tế của khởi tạo."""
    print("\n=== 4. SO SÁNH HỘI TỤ TRÊN MẠNG RELU 6 TẦNG (120 EPOCH SGD, lr=0.1) ===")
    X, y = _make_concentric_rings(400)
    criterion = nn.CrossEntropyLoss()

    for strategy, label in [
        ("small", "std=0.01 (triệt tiêu)"),
        ("xavier", "Xavier Normal"),
        ("he", "He Normal (Kaiming)"),
    ]:
        set_seed(SEED)
        model = _build_deep_relu_classifier(strategy)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        first_layer_grad_epoch1 = 0.0
        init_loss = 0.0
        final_loss = 0.0

        for epoch in range(1, 121):
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            if epoch == 1:
                init_loss = float(loss.item())
            loss.backward()
            if epoch == 1:
                first_layer_grad_epoch1 = float(model[0].weight.grad.norm(2).item())
            optimizer.step()
            final_loss = float(loss.item())

        with torch.no_grad():
            preds = model(X).argmax(dim=1)
            acc = float((preds == y).float().mean().item())

        print(
            f"{label:24s} | loss_dau={init_loss:.4f} -> loss_cuoi={final_loss:.4f} "
            f"| train_acc={acc * 100:5.1f}% | grad_norm_W1_ep1={first_layer_grad_epoch1:.4e}"
        )


def main() -> None:
    """Chạy toàn bộ thí nghiệm DL-11 trên CPU."""
    t0 = time.perf_counter()
    demonstrate_symmetry_breaking()
    demonstrate_variance_flow()
    demonstrate_shapes_and_clipping()
    demonstrate_training_convergence()
    print(f"\nHoàn tất DL-11 trên CPU trong {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
