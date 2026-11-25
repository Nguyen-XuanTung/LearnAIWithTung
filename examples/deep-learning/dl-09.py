"""DL-09: Vòng lặp huấn luyện chuẩn trong PyTorch (Training Loop, Validation, Checkpoint)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU để tái lập thí nghiệm."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


def round_list(t: torch.Tensor, digits: int = 4) -> list:
    """Chuyển tensor sang danh sách Python làm tròn gọn để in log."""
    arr = np.round(t.detach().cpu().numpy().astype(np.float64), digits)
    return arr.tolist()


# === SNIPPET: train_eval_contrast | Phân biệt model.train(), model.eval(), BatchNorm, LayerNorm và torch.no_grad() ===
def demonstrate_train_eval_and_norms() -> None:
    """So sánh hành vi BatchNorm, LayerNorm, Dropout và torch.no_grad ở hai chế độ."""
    print("=== 1. Phân biệt model.train() vs model.eval() và torch.no_grad() ===")
    torch.manual_seed(SEED)

    # A. BatchNorm1d trên tensor dạng (N, d): chuẩn hóa theo trục batch N
    bn = nn.BatchNorm1d(num_features=2, momentum=0.1)
    x_batch = torch.tensor([[1.0, 2.0], [3.0, 6.0]], dtype=torch.float32)  # (N=2, d=2)

    bn.train()
    y_bn_train = bn(x_batch)
    print("BatchNorm1d train() output:", round_list(y_bn_train, 4))
    print(
        "BatchNorm1d sau 1 bước train -> running_mean:",
        round_list(bn.running_mean, 4),
        "| running_var:",
        round_list(bn.running_var, 4),
    )

    # Chuyển sang eval(): dùng running_mean/running_var cố định, suy luận 1 mẫu (N=1, d=2) hoạt động bình thường
    bn.eval()
    x_single = torch.tensor([[2.2, 4.4]], dtype=torch.float32)
    with torch.no_grad():
        y_bn_eval = bn(x_single)
    print("BatchNorm1d eval() 1 mẫu:", round_list(y_bn_eval, 4))
    print("running_mean không đổi ở eval():", round_list(bn.running_mean, 4))

    # B. LayerNorm trên tensor chuỗi (N, T, d_model): chuẩn hóa độc lập theo từng (n, t) dọc trục d_model
    ln = nn.LayerNorm(normalized_shape=4)
    x_seq = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]],
        dtype=torch.float32,
    )  # shape (N=1, T=2, d_model=4)
    ln.train()
    y_ln_train = ln(x_seq)
    ln.eval()
    with torch.no_grad():
        y_ln_eval = ln(x_seq)
    diff_ln = float(torch.max(torch.abs(y_ln_train.detach() - y_ln_eval)).item())
    print(f"LayerNorm (N=1, T=2, d_model=4) chênh lệch train() vs eval(): {diff_ln:.8f}")

    # C. Dropout và tác dụng tách biệt của torch.no_grad() trên phép biến đổi tuyến tính
    block = nn.Sequential(nn.Linear(6, 6), nn.Dropout(p=0.5))
    probe = torch.ones((1, 6), dtype=torch.float32)
    block.train()
    y_train_mode = block(probe)
    block.eval()
    y_eval_with_graph = block(probe)  # eval() tắt dropout nhưng vẫn xây đồ thị autograd nếu thiếu no_grad()
    with torch.no_grad():
        y_eval_no_grad = block(probe)

    print("Khối Linear+Dropout ở train() (có giá trị 0 từ Dropout):", round_list(y_train_mode, 4))
    print(
        f"eval() thiếu torch.no_grad() -> requires_grad={y_eval_with_graph.requires_grad}, "
        f"has_grad_fn={y_eval_with_graph.grad_fn is not None}"
    )
    print(
        f"eval() có torch.no_grad()    -> requires_grad={y_eval_no_grad.requires_grad}, "
        f"has_grad_fn={y_eval_no_grad.grad_fn is not None}"
    )


# === SNIPPET: zero_grad_trap | Minh họa tích lũy gradient khi quên optimizer.zero_grad() ===
def demonstrate_zero_grad_and_weighted_loss() -> None:
    """Kiểm chứng lỗi cộng dồn gradient và lỗi trung bình thô trên batch cuối nhỏ hơn."""
    print("\n=== 2. Tác động của optimizer.zero_grad() và trung bình có trọng số ===")

    # A. So sánh quên zero_grad() vs gọi zero_grad(set_to_none=True)
    def run_two_steps(clear_grad: bool) -> list[float]:
        layer = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[1.0, -1.0]]))
        opt = torch.optim.SGD(layer.parameters(), lr=0.1)

        x1 = torch.tensor([[2.0, 1.0]])
        x2 = torch.tensor([[0.5, 3.0]])
        for step_idx, x_in in enumerate((x1, x2), start=1):
            if clear_grad:
                opt.zero_grad(set_to_none=True)
            loss = layer(x_in).sum()
            loss.backward()
            if step_idx == 2:
                return [round(float(v), 4) for v in layer.weight.grad[0]]
            opt.step()
        return []

    grad_bug = run_two_steps(clear_grad=False)
    grad_ok = run_two_steps(clear_grad=True)
    print(f"Quên zero_grad() ở bước 2 -> grad bị cộng dồn: {grad_bug}")
    print(f"Có zero_grad() ở bước 2   -> grad đúng bước 2: {grad_ok}")

    # B. Sai số khi lấy trung bình thô các batch có kích thước không đều
    batch_losses = [(0.80, 4), (0.20, 2)]  # (mean_loss, batch_size)
    naive_mean = sum(l for l, _ in batch_losses) / len(batch_losses)
    weighted_mean = sum(l * n for l, n in batch_losses) / sum(n for _, n in batch_losses)
    print(f"Batch không đều (size 4 và 2): trung bình thô={naive_mean:.4f} | có trọng số={weighted_mean:.4f}")


# === SNIPPET: training_checkpoint_loop | Vòng lặp huấn luyện chuẩn với Validation và Checkpoint ===
class TabularMLP(nn.Module):
    """MLP có BatchNorm1d và Dropout trả về raw logits (N, num_classes)."""

    def __init__(self, in_features: int, hidden_dim: int, num_classes: int, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Huấn luyện một epoch hoàn chỉnh ở chế độ model.train()."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        batch_size = y_batch.size(0)
        # Nhân với batch_size để tính đúng trung bình toàn tập khi batch cuối nhỏ hơn
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == y_batch).sum().item())
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Đánh giá mô hình ở chế độ model.eval() bên trong torch.no_grad()."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            batch_size = y_batch.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += int((logits.argmax(dim=1) == y_batch).sum().item())
            total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
) -> None:
    """Lưu trạng thái mô hình, optimizer và siêu dữ liệu epoch vào file checkpoint."""
    torch.save(
        {
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def run_training_and_checkpoint_demo() -> None:
    """Chạy vòng lặp huấn luyện chuẩn, lưu best checkpoint và kiểm chứng khôi phục."""
    print("\n=== 3. Vòng lặp huấn luyện chuẩn, Validation và Resume Checkpoint ===")
    rng = set_seed(SEED)
    device = torch.device("cpu")

    # Tạo 360 mẫu phân loại 3 lớp phi tuyến trong R^6: shape (360, 6)
    n_per_class = 120
    angles = rng.uniform(0.0, 2.0 * np.pi, size=(3, n_per_class))
    radii = np.array([1.0, 2.5, 4.2], dtype=np.float32)
    X_parts = []
    y_parts = []
    for cls_idx, r in enumerate(radii):
        x0 = r * np.cos(angles[cls_idx]) + rng.normal(0.0, 0.30, size=n_per_class)
        x1 = r * np.sin(angles[cls_idx]) + rng.normal(0.0, 0.30, size=n_per_class)
        extra = rng.normal(cls_idx * 0.4, 0.8, size=(n_per_class, 4))
        feats = np.column_stack([x0, x1, extra]).astype(np.float32)
        X_parts.append(feats)
        y_parts.append(np.full(n_per_class, cls_idx, dtype=np.int64))

    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)
    perm = rng.permutation(len(X_all))
    X_all, y_all = X_all[perm], y_all[perm]

    # Chia 240 train / 60 val / 60 test và chuẩn hóa chỉ bằng thống kê tập train để tránh rò rỉ dữ liệu
    X_tr, y_tr = X_all[:240], y_all[:240]
    X_va, y_va = X_all[240:300], y_all[240:300]
    X_te, y_te = X_all[300:], y_all[300:]

    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std
    X_te = (X_te - mean) / std

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=32,  # 240 mẫu -> 7 batch x 32 + 1 batch x 16
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)),
        batch_size=32,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)),
        batch_size=32,
        shuffle=False,
    )

    model = TabularMLP(in_features=6, hidden_dim=32, num_classes=3, dropout_p=0.2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        best_ckpt_path = tmp / "best_model.pt"
        mid_ckpt_path = tmp / "epoch_15.pt"
        best_val_loss = float("inf")
        best_epoch = 0

        for epoch in range(1, 31):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            va_loss, va_acc = evaluate(model, val_loader, criterion, device)

            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_epoch = epoch
                save_checkpoint(best_ckpt_path, model, optimizer, epoch, best_val_loss)

            if epoch == 15:
                save_checkpoint(mid_ckpt_path, model, optimizer, epoch, best_val_loss)

            if epoch in {1, 5, 10, 15, 20, 25, 30}:
                print(
                    f"Epoch {epoch:02d} | train_loss={tr_loss:.4f}, train_acc={tr_acc:.4f} | "
                    f"val_loss={va_loss:.4f}, val_acc={va_acc:.4f}"
                )

        # Khôi phục mô hình tốt nhất để đánh giá trên tập test
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        eval_model = TabularMLP(in_features=6, hidden_dim=32, num_classes=3, dropout_p=0.2).to(device)
        eval_model.load_state_dict(best_ckpt["model_state_dict"])
        test_loss, test_acc = evaluate(eval_model, test_loader, criterion, device)
        print(
            f"Best checkpoint ở epoch {best_epoch:02d} (val_loss={best_val_loss:.4f}) -> "
            f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}"
        )

        # Kiểm chứng khôi phục cả model và optimizer tại epoch 15 để huấn luyện tiếp
        mid_ckpt = torch.load(mid_ckpt_path, map_location=device, weights_only=True)
        resumed_model = TabularMLP(in_features=6, hidden_dim=32, num_classes=3, dropout_p=0.2).to(device)
        resumed_opt = torch.optim.AdamW(resumed_model.parameters(), lr=0.008, weight_decay=1e-3)
        resumed_model.load_state_dict(mid_ckpt["model_state_dict"])
        resumed_opt.load_state_dict(mid_ckpt["optimizer_state_dict"])

        val_loss_before_resume, val_acc_before_resume = evaluate(resumed_model, val_loader, criterion, device)
        print(
            f"Khôi phục epoch {mid_ckpt['epoch']:02d}: val_loss={val_loss_before_resume:.4f}, "
            f"val_acc={val_acc_before_resume:.4f}"
        )
        for next_epoch in range(mid_ckpt["epoch"] + 1, mid_ckpt["epoch"] + 4):
            tr_l, _ = train_one_epoch(resumed_model, train_loader, criterion, resumed_opt, device)
            va_l, va_a = evaluate(resumed_model, val_loader, criterion, device)
            print(f"Resume epoch {next_epoch:02d}: train_loss={tr_l:.4f} | val_loss={va_l:.4f}, val_acc={va_a:.4f}")

    print("Lưu ý: torch.manual_seed cố định kết quả trên CPU hiện tại; tính tất định tuyệt đối giữa các backend phần cứng khác nhau không được đảm bảo.")


def main() -> None:
    set_seed(SEED)
    demonstrate_train_eval_and_norms()
    demonstrate_zero_grad_and_weighted_loss()
    run_training_and_checkpoint_demo()


if __name__ == "__main__":
    main()
