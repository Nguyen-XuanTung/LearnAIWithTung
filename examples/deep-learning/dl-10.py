"""DL-10: Các bộ tối ưu hóa (SGD, Momentum, Adam, AdamW) và Learning Rate Scheduler."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


# === SNIPPET: optimizers_scratch | Cài đặt SGD+Momentum, Adam và AdamW bằng NumPy ===
class SGDMomentumScratch:
    """Cài đặt SGD và SGD+Momentum theo đúng quy ước PyTorch."""

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        if lr <= 0.0:
            raise ValueError("Tốc độ học lr phải lớn hơn 0.")
        if not (0.0 <= momentum < 1.0):
            raise ValueError("Hệ số momentum phải nằm trong [0, 1).")
        self.params = params
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities: list[np.ndarray | None] = [None for _ in params]

    def step(self, grads: list[np.ndarray]) -> None:
        if len(grads) != len(self.params):
            raise ValueError("Số lượng gradient phải khớp số lượng tham số.")
        for idx, (param, grad) in enumerate(zip(self.params, grads)):
            g = np.array(grad, dtype=np.float64, copy=True)
            if self.weight_decay != 0.0:
                # SGD ghép L2 trực tiếp vào gradient
                g = g + self.weight_decay * param
            if self.momentum != 0.0:
                if self.velocities[idx] is None:
                    # Bước đầu tiên (t=1): PyTorch khởi tạo buffer b_1 = g_1
                    self.velocities[idx] = g.copy()
                else:
                    self.velocities[idx] = self.momentum * self.velocities[idx] + g
                update = self.velocities[idx]
            else:
                update = g
            param -= self.lr * update


class AdamFamilyScratch:
    """Cài đặt Adam (coupled L2) và AdamW (decoupled weight decay) bằng NumPy."""

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled: bool = True,
    ) -> None:
        if lr <= 0.0:
            raise ValueError("Tốc độ học lr phải lớn hơn 0.")
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.decoupled = decoupled
        self.t = 0
        self.m = [np.zeros_like(p, dtype=np.float64) for p in params]
        self.v = [np.zeros_like(p, dtype=np.float64) for p in params]

    def step(self, grads: list[np.ndarray]) -> None:
        if len(grads) != len(self.params):
            raise ValueError("Số lượng gradient phải khớp số lượng tham số.")
        self.t += 1
        for idx, (param, grad) in enumerate(zip(self.params, grads)):
            g = np.array(grad, dtype=np.float64, copy=True)
            if self.weight_decay != 0.0:
                if self.decoupled:
                    # AdamW: tách rời suy giảm trọng số khỏi bộ ước lượng moment thích nghi
                    param *= 1.0 - self.lr * self.weight_decay
                else:
                    # Adam chuẩn: ghép L2 vào gradient nên bị chia lại bởi sqrt(v_hat)
                    g = g + self.weight_decay * param

            self.m[idx] = self.beta1 * self.m[idx] + (1.0 - self.beta1) * g
            self.v[idx] = self.beta2 * self.v[idx] + (1.0 - self.beta2) * (g * g)

            m_hat = self.m[idx] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[idx] / (1.0 - self.beta2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# === SNIPPET: valley_comparison | Đối chiếu ví dụ tính tay và thung lũng hẹp 2D với PyTorch ===
def quadratic_valley_loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
    """Hàm L(theta) = 0.5 * theta_1^2 + 9.0 * theta_2^2 có độ cong lệch 18 lần giữa 2 trục."""
    loss = float(0.5 * (theta[0] ** 2) + 9.0 * (theta[1] ** 2))
    grad = np.array([theta[0], 18.0 * theta[1]], dtype=np.float64)
    return loss, grad


def verify_scratch_vs_pytorch() -> None:
    """Chạy đúng ví dụ tính tay (2 bước) và kiểm chứng sai số với torch.optim trên 30 bước."""
    print("=== 1. Đối chiếu ví dụ tính tay (theta_0 = [4.0, 1.0]) và PyTorch ===")
    configs = [
        ("SGD(lr=0.1)", "sgd", {"lr": 0.1}),
        ("Momentum(lr=0.1, b=0.5)", "sgd", {"lr": 0.1, "momentum": 0.5}),
        ("Adam(lr=0.1, wd=0.1)", "adam", {"lr": 0.1, "weight_decay": 0.1}),
        ("AdamW(lr=0.1, wd=0.1)", "adamw", {"lr": 0.1, "weight_decay": 0.1}),
    ]

    for label, kind, kwargs in configs:
        p_np = np.array([4.0, 1.0], dtype=np.float64)
        p_pt = torch.tensor([4.0, 1.0], dtype=torch.float64, requires_grad=True)

        if kind == "sgd":
            opt_np: SGDMomentumScratch | AdamFamilyScratch = SGDMomentumScratch([p_np], **kwargs)
            opt_pt: torch.optim.Optimizer = torch.optim.SGD([p_pt], **kwargs)
        elif kind == "adam":
            opt_np = AdamFamilyScratch([p_np], decoupled=False, **kwargs)
            opt_pt = torch.optim.Adam([p_pt], **kwargs)
        else:
            opt_np = AdamFamilyScratch([p_np], decoupled=True, **kwargs)
            opt_pt = torch.optim.AdamW([p_pt], **kwargs)

        max_diff = 0.0
        step_logs: list[str] = []
        for step_idx in range(1, 31):
            loss_np, grad_np = quadratic_valley_loss_and_grad(p_np)
            opt_np.step([grad_np])

            opt_pt.zero_grad()
            loss_pt = 0.5 * (p_pt[0] ** 2) + 9.0 * (p_pt[1] ** 2)
            loss_pt.backward()
            opt_pt.step()

            diff = float(np.max(np.abs(p_np - p_pt.detach().numpy())))
            max_diff = max(max_diff, diff)
            if step_idx <= 2:
                loss_after, _ = quadratic_valley_loss_and_grad(p_np)
                step_logs.append(
                    f"bước {step_idx}: theta={np.round(p_np, 6).tolist()}, L={loss_after:.6f}"
                )

        print(f"{label:24s} | {step_logs[0]} | {step_logs[1]} | max_diff(30 bước)={max_diff:.2e}")


def run_valley_convergence_benchmark() -> None:
    """So sánh số bước hội tụ trên thung lũng hẹp trong 40 bước."""
    print("\n=== 2. Hội tụ trên thung lũng hẹp 2D sau 40 bước ===")
    runners = [
        ("SGD (lr=0.1)", lambda p: torch.optim.SGD([p], lr=0.1)),
        ("Momentum (lr=0.1, b=0.5)", lambda p: torch.optim.SGD([p], lr=0.1, momentum=0.5)),
        ("Momentum (lr=0.05, b=0.9)", lambda p: torch.optim.SGD([p], lr=0.05, momentum=0.9)),
        ("Adam (lr=0.25)", lambda p: torch.optim.Adam([p], lr=0.25)),
        ("AdamW (lr=0.25, wd=0.05)", lambda p: torch.optim.AdamW([p], lr=0.25, weight_decay=0.05)),
    ]
    for name, builder in runners:
        p = torch.tensor([4.0, 1.0], dtype=torch.float64, requires_grad=True)
        opt = builder(p)
        for _ in range(40):
            opt.zero_grad()
            loss = 0.5 * (p[0] ** 2) + 9.0 * (p[1] ** 2)
            loss.backward()
            opt.step()
        final_loss = float((0.5 * (p[0] ** 2) + 9.0 * (p[1] ** 2)).item())
        print(f"{name:26s} -> theta_40 = {np.round(p.detach().numpy(), 5).tolist()} | L = {final_loss:.6f}")


# === SNIPPET: pytorch_mlp_comparison | Huấn luyện MLP với SGD, Momentum, Adam và AdamW ===
class TabularMLP(nn.Module):
    """Mạng MLP 3 lớp dùng để so sánh các bộ tối ưu hóa trên dữ liệu bảng (N, d)."""

    def __init__(self, in_features: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_nonlinear_classification_data(
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader, int, int]:
    """Tạo bài toán phân loại 3 lớp phi tuyến có tỷ lệ thang đặc trưng lệch nhau."""
    rng = np.random.default_rng(seed)
    n_train, n_val, n_features, n_classes = 640, 160, 10, 3
    n_total = n_train + n_val

    X_raw = rng.normal(0.0, 1.0, size=(n_total, n_features))
    # Tạo độ lệch thang đặc trưng (ill-conditioning) để lộ rõ lợi thế của bộ tối ưu thích nghi
    feature_scales = np.geomspace(0.25, 4.0, num=n_features)
    X_scaled = X_raw * feature_scales

    # Sinh nhãn phi tuyến phụ thuộc vào tổ hợp bậc hai và lượng giác
    score0 = 1.8 * X_raw[:, 0] - 1.2 * (X_raw[:, 1] ** 2) + 0.9 * np.sin(X_raw[:, 2])
    score1 = -1.5 * X_raw[:, 0] + 1.4 * X_raw[:, 3] * X_raw[:, 4] + 0.8 * X_raw[:, 5]
    score2 = 1.2 * (X_raw[:, 2] ** 2) - 1.6 * X_raw[:, 3] + 0.7 * X_raw[:, 6]
    logits = np.stack([score0, score1, score2], axis=1) + rng.normal(0.0, 0.2, size=(n_total, n_classes))
    y = np.argmax(logits, axis=1)

    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)

    train_ds = TensorDataset(X_t[:n_train], y_t[:n_train])
    val_ds = TensorDataset(X_t[n_train:], y_t[n_train:])

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    return train_loader, val_loader, n_features, n_classes


def evaluate_model(
    model: nn.Module, val_loader: DataLoader, criterion: nn.Module
) -> tuple[float, float]:
    """Đánh giá mất mát và độ chính xác ở chế độ eval() với torch.no_grad()."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += xb.size(0)
    return total_loss / total, correct / total


def compare_pytorch_optimizers() -> None:
    """So sánh SGD, Momentum, Adam và AdamW trên cùng một điểm khởi tạo trọng số."""
    print("\n=== 3. So sánh trên MLP PyTorch (batch (32, 10), 25 epochs) ===")
    train_loader, val_loader, n_features, n_classes = make_nonlinear_classification_data(SEED)
    criterion = nn.CrossEntropyLoss()

    # Lưu trọng số khởi tạo cố định để mọi bộ tối ưu xuất phát từ cùng một điểm
    torch.manual_seed(SEED)
    base_model = TabularMLP(n_features, 48, n_classes)
    base_state = {k: v.clone() for k, v in base_model.state_dict().items()}

    experiments = [
        ("SGD (lr=0.02)", lambda params: torch.optim.SGD(params, lr=0.02)),
        ("SGD+Momentum (lr=0.02, m=0.9)", lambda params: torch.optim.SGD(params, lr=0.02, momentum=0.9)),
        ("Adam (lr=0.005, wd=0.02)", lambda params: torch.optim.Adam(params, lr=0.005, weight_decay=0.02)),
        ("AdamW (lr=0.005, wd=0.02)", lambda params: torch.optim.AdamW(params, lr=0.005, weight_decay=0.02)),
    ]

    for label, opt_factory in experiments:
        torch.manual_seed(SEED)
        model = TabularMLP(n_features, 48, n_classes)
        model.load_state_dict({k: v.clone() for k, v in base_state.items()})
        optimizer = opt_factory(model.parameters())

        # Tái tạo thứ tự xáo trộn batch y hệt nhau giữa các thử nghiệm
        gen = torch.Generator().manual_seed(SEED)
        train_ds = train_loader.dataset
        epoch_loader = DataLoader(train_ds, batch_size=32, shuffle=True, generator=gen)

        for _ in range(25):
            model.train()
            for xb, yb in epoch_loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

        val_loss, val_acc = evaluate_model(model, val_loader, criterion)
        l2_norm = float(
            torch.sqrt(sum(torch.sum(p.detach() ** 2) for p in model.parameters())).item()
        )
        print(
            f"{label:30s} | val_loss={val_loss:.4f} | val_acc={val_acc * 100:5.1f}% | ||theta||_2={l2_norm:.4f}"
        )


# === SNIPPET: lr_scheduler_and_shapes | Learning Rate Scheduler và trạng thái tensor đa chiều ===
def run_scheduler_and_tensor_shape_demo() -> None:
    """Minh họa Warmup + CosineAnnealingLR và kiểm tra shape buffer trạng thái trên (N,C,H,W), (N,T,d_model)."""
    print("\n=== 4. Warmup + CosineAnnealingLR và shape trạng thái Optimizer ===")
    train_loader, val_loader, n_features, n_classes = make_nonlinear_classification_data(SEED)
    criterion = nn.CrossEntropyLoss()

    torch.manual_seed(SEED)
    model_const = TabularMLP(n_features, 48, n_classes)
    base_state = {k: v.clone() for k, v in model_const.state_dict().items()}

    torch.manual_seed(SEED)
    model_sched = TabularMLP(n_features, 48, n_classes)
    model_sched.load_state_dict(base_state)

    opt_const = torch.optim.AdamW(model_const.parameters(), lr=0.01, weight_decay=0.02)
    opt_sched = torch.optim.AdamW(model_sched.parameters(), lr=0.01, weight_decay=0.02)

    # 5 epoch khởi động tuyến tính (LinearLR) nối tiếp 35 epoch hạ cosin (CosineAnnealingLR)
    warmup = torch.optim.lr_scheduler.LinearLR(opt_sched, start_factor=0.1, total_iters=5)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sched, T_max=35, eta_min=1e-4)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        opt_sched, schedulers=[warmup, cosine], milestones=[5]
    )

    lr_trace: list[tuple[int, float]] = []
    gen1 = torch.Generator().manual_seed(SEED)
    gen2 = torch.Generator().manual_seed(SEED)
    loader1 = DataLoader(train_loader.dataset, batch_size=32, shuffle=True, generator=gen1)
    loader2 = DataLoader(train_loader.dataset, batch_size=32, shuffle=True, generator=gen2)

    for epoch in range(40):
        model_const.train()
        for xb, yb in loader1:
            opt_const.zero_grad()
            loss = criterion(model_const(xb), yb)
            loss.backward()
            opt_const.step()

        model_sched.train()
        for xb, yb in loader2:
            opt_sched.zero_grad()
            loss = criterion(model_sched(xb), yb)
            loss.backward()
            opt_sched.step()

        if epoch in {0, 4, 10, 20, 30, 39}:
            lr_trace.append((epoch, float(opt_sched.param_groups[0]["lr"])))
        # Gọi scheduler.step() một lần sau khi kết thúc mỗi epoch
        scheduler.step()

    c_loss, c_acc = evaluate_model(model_const, val_loader, criterion)
    s_loss, s_acc = evaluate_model(model_sched, val_loader, criterion)
    print("Lịch LR (epoch, lr):", [(ep, round(lr_v, 6)) for ep, lr_v in lr_trace])
    print(f"AdamW LR cố định (0.01)          | val_loss={c_loss:.4f} | val_acc={c_acc * 100:5.1f}%")
    print(f"AdamW Warmup + CosineAnnealingLR | val_loss={s_loss:.4f} | val_acc={s_acc * 100:5.1f}%")

    # Kiểm tra shape của state buffer (exp_avg, exp_avg_sq) trên ảnh (N,C,H,W) và chuỗi (N,T,d_model)
    img_batch = torch.randn(4, 3, 8, 8)
    conv = nn.Conv2d(3, 6, kernel_size=3, padding=1)
    opt_conv = torch.optim.AdamW(conv.parameters(), lr=1e-3, weight_decay=1e-2)
    opt_conv.zero_grad()
    conv(img_batch).pow(2).mean().backward()
    opt_conv.step()
    conv_state = opt_conv.state[conv.weight]

    seq_batch = torch.randn(4, 5, 16)
    proj = nn.Linear(16, 8)
    opt_proj = torch.optim.AdamW(proj.parameters(), lr=1e-3, weight_decay=1e-2)
    opt_proj.zero_grad()
    proj(seq_batch).pow(2).mean().backward()
    opt_proj.step()
    proj_state = opt_proj.state[proj.weight]

    print(
        f"CNN Conv2d weight {tuple(conv.weight.shape)} -> exp_avg {tuple(conv_state['exp_avg'].shape)}, "
        f"exp_avg_sq {tuple(conv_state['exp_avg_sq'].shape)}"
    )
    print(
        f"Sequence Linear weight {tuple(proj.weight.shape)} -> exp_avg {tuple(proj_state['exp_avg'].shape)}, "
        f"exp_avg_sq {tuple(proj_state['exp_avg_sq'].shape)}"
    )


def main() -> None:
    # Lưu ý: torch.manual_seed(SEED) cố định bộ sinh ngẫu nhiên CPU hiện tại,
    # nhưng tính tất định tuyệt đối giữa các backend hoặc GPU khác nhau không được đảm bảo.
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    verify_scratch_vs_pytorch()
    run_valley_convergence_benchmark()
    compare_pytorch_optimizers()
    run_scheduler_and_tensor_shape_demo()


if __name__ == "__main__":
    main()
