"""DL-09: Vòng lặp huấn luyện chuẩn trong PyTorch và Debug Loss."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: train_eval_and_zero_grad | Phân biệt train()/eval(), no_grad() và weighted loss ===
def demonstrate_modes_and_weighted_loss() -> None:
    """Minh họa model.train(), model.eval(), torch.no_grad() và trung bình loss có trọng số."""
    print("=== 1. Chế độ train()/eval(), torch.no_grad() và trung bình có trọng số ===")
    torch.manual_seed(SEED)
    bn = nn.BatchNorm1d(num_features=2, momentum=0.1)
    bn.train()
    _ = bn(torch.tensor([[1.0, 2.0], [3.0, 6.0]], dtype=torch.float32))
    one = torch.tensor([[2.2, 4.4]], dtype=torch.float32)
    try:
        bn(one)
    except ValueError as err:
        print(f"BatchNorm1d train() với 1 mẫu: ValueError: {err}")
    bn.eval()
    with torch.no_grad():
        y_single = bn(one)
    print(f"BatchNorm1d eval() suy luận 1 mẫu (N=1): {[round(float(v), 4) for v in y_single[0]]}")

    block = nn.Sequential(nn.Linear(6, 6), nn.Dropout(p=0.5))
    probe = torch.ones((1, 6), dtype=torch.float32)
    block.eval()
    y_no_nograd = block(probe)
    with torch.no_grad():
        y_with_nograd = block(probe)
    print(
        f"Thiếu no_grad(): requires_grad={y_no_nograd.requires_grad} | "
        f"Có no_grad(): requires_grad={y_with_nograd.requires_grad}"
    )

    # Batch kích thước [4, 2] có loss [0.80, 0.20]: trung bình thô = 0.50, có trọng số = 0.60
    weighted = (4 * 0.80 + 2 * 0.20) / (4 + 2)
    print(f"Batch không đều (4 mẫu loss=0.80, 2 mẫu loss=0.20) -> weighted_loss={weighted:.4f}")


# === SNIPPET: debug_loss_diagnostics | Quy trình Debug Loss: Overfit 1 batch và bẫy lr/NaN ===
def run_debug_loss_checks() -> dict[str, list[float]]:
    """Kiểm tra Overfit-1-batch và phát hiện sự cố học quá nhanh (NaN) hay quên zero_grad."""
    print("\n=== 2. Debug Loss: Overfit 1 batch và chẩn đoán hỏng hội tụ ===")
    torch.manual_seed(SEED)
    bx = torch.randn(8, 4)
    by = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)
    criterion = nn.CrossEntropyLoss()

    # A. Overfit-1-batch sanity check (bắt buộc phải tiến sát 0)
    tiny_net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3))
    opt = torch.optim.Adam(tiny_net.parameters(), lr=0.05)
    tiny_net.train()
    overfit_losses: list[float] = []
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        loss = criterion(tiny_net(bx), by)
        loss.backward()
        opt.step()
        overfit_losses.append(float(loss.item()))
    start_l, end_l = overfit_losses[0], overfit_losses[-1]
    tiny_net.eval()
    with torch.no_grad():
        acc_1b = float((tiny_net(bx).argmax(dim=1) == by).float().mean().item())
    print(f"Sanity check Overfit-1-batch (8 mẫu): loss {start_l:.4f} -> {end_l:.4f} | acc={acc_1b:.4f}")

    # B. Phát hiện lr quá lớn (bùng nổ loss / NaN)
    torch.manual_seed(SEED)
    bad_net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3))
    bad_opt = torch.optim.SGD(bad_net.parameters(), lr=10.0)
    bad_losses: list[float] = []
    for _ in range(5):
        bad_opt.zero_grad(set_to_none=True)
        l_bad = criterion(bad_net(bx), by)
        l_bad.backward()
        bad_opt.step()
        bad_losses.append(float(l_bad.item()))
    print(f"Bẫy learning rate quá cao (SGD lr=10.0): loss 5 bước đầu={[round(v, 2) for v in bad_losses]}")
    return {"overfit": overfit_losses, "bad_lr": bad_losses}


# === SNIPPET: training_checkpoint_loop | Vòng lặp Train/Val chuẩn và lưu Checkpoint ===
class TabularClassifier(nn.Module):
    """MLP phân loại đa lớp có BatchNorm1d và Dropout để kiểm chứng train/eval."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 32, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2),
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
    """Chạy 1 epoch huấn luyện chuẩn với zero_grad(set_to_none=True) và weighted loss."""
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        if not torch.isfinite(loss):
            raise RuntimeError("Phát hiện loss bị NaN hoặc Inf trong quá trình huấn luyện.")
        loss.backward()
        optimizer.step()

        bs = yb.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(dim=1) == yb).sum().item())
        total_samples += bs
    return total_loss / total_samples, total_correct / total_samples


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Đánh giá chuẩn với model.eval() và with torch.no_grad()."""
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            bs = yb.size(0)
            total_loss += float(loss.item()) * bs
            total_correct += int((logits.argmax(dim=1) == yb).sum().item())
            total_samples += bs
    return total_loss / total_samples, total_correct / total_samples


def run_full_training_loop(rng: np.random.Generator) -> dict[str, object]:
    """Huấn luyện 25 epoch, lưu checkpoint tốt nhất theo val_loss, tải lại và đo trên Test."""
    print("\n=== 3. Vòng lặp Train/Val, Checkpoint và kiểm thử trên Test ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    centers = np.array([[1.6, 0.4, -1.0, 0.2], [-1.3, 1.5, 0.6, -0.5], [0.0, -1.5, 1.3, 0.9]], dtype=np.float32)
    X_np = np.vstack([rng.normal(loc=c, scale=0.95, size=(120, 4)).astype(np.float32) for c in centers])
    y_np = np.repeat(np.arange(3, dtype=np.int64), 120)
    perm = rng.permutation(len(X_np))
    X_np, y_np = X_np[perm], y_np[perm]

    X_tr, X_va, X_te = X_np[:240], X_np[240:300], X_np[300:]
    y_tr, y_va, y_te = y_np[:240], y_np[240:300], y_np[300:]
    mu = X_tr.mean(axis=0, keepdims=True)
    sigma = X_tr.std(axis=0, keepdims=True) + 1e-6

    train_loader = DataLoader(TensorDataset(torch.from_numpy((X_tr - mu) / sigma), torch.from_numpy(y_tr)), batch_size=32, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(torch.from_numpy((X_va - mu) / sigma), torch.from_numpy(y_va)), batch_size=32, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy((X_te - mu) / sigma), torch.from_numpy(y_te)), batch_size=32, shuffle=False)

    torch.manual_seed(SEED)
    model = TabularClassifier(4, 32, 3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=1e-3)

    best_val_loss = float("inf")
    best_epoch = 0
    tr_hist, va_hist = [], []

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "best_model.pt"
        for epoch in range(1, 26):
            tr_l, tr_a = train_one_epoch(model, train_loader, criterion, optimizer, device)
            va_l, va_a = evaluate(model, val_loader, criterion, device)
            tr_hist.append(tr_l)
            va_hist.append(va_l)
            if va_l < best_val_loss:
                best_val_loss = va_l
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    ckpt_path,
                )
            if epoch in (1, 10, 25):
                print(f"Epoch {epoch:02d} | train_loss={tr_l:.4f} acc={tr_a:.4f} | val_loss={va_l:.4f} acc={va_a:.4f}")

        final_l, final_a = evaluate(model, test_loader, criterion, device)
        print(f"Mô hình sau epoch 25, không nạp checkpoint -> Test loss={final_l:.4f}, acc={final_a:.4f}")
        reloaded = TabularClassifier(4, 32, 3).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        reloaded.load_state_dict(ckpt["model_state_dict"])
        te_l, te_a = evaluate(reloaded, test_loader, criterion, device)
        print(f"Checkpoint tốt nhất tại epoch {best_epoch} (val_loss={best_val_loss:.4f}) -> Test loss={te_l:.4f}, acc={te_a:.4f}")

    return {"train": tr_hist, "val": va_hist, "best_epoch": best_epoch}


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    rng = set_seed(SEED)
    demonstrate_modes_and_weighted_loss()
    run_debug_loss_checks()
    run_full_training_loop(rng)


if __name__ == "__main__":
    main()
