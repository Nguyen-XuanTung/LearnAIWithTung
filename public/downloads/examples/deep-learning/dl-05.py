"""DL-05: Hàm mất mát trong Deep Learning (Loss Functions) và ổn định số học."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU để tái lập kết quả thực nghiệm."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: logsumexp_stability | Ổn định số học với LogSumExp cho Cross-Entropy ===
def log_softmax_stable(logits: np.ndarray) -> np.ndarray:
    """Tính log-softmax theo từng hàng bằng thủ thuật LogSumExp để tránh tràn số."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("logits phải là mảng 2D có kích thước (N, C).")
    # Trừ giá trị lớn nhất theo từng mẫu để mọi số mũ (z - m) <= 0, tránh exp() bị overflow
    m = np.max(z, axis=1, keepdims=True)
    shifted = z - m
    log_sum_exp = m + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return z - log_sum_exp


def cross_entropy_numpy(logits: np.ndarray, targets: np.ndarray, label_smoothing: float = 0.0) -> float:
    """Tính Cross-Entropy Loss trung bình trực tiếp từ logits thô (N, C) bằng NumPy."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if z.ndim != 2 or y.ndim != 1 or z.shape[0] != y.shape[0] or z.shape[0] == 0:
        raise ValueError("logits phải có dạng (N, C) và targets có dạng (N,) khớp số mẫu.")
    n_samples, n_classes = z.shape
    if n_classes < 2:
        raise ValueError("Số lớp C phải >= 2.")
    if np.any((y < 0) | (y >= n_classes)):
        raise ValueError("Chỉ số nhãn targets phải nằm trong [0, C - 1].")
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError("label_smoothing phải nằm trong [0.0, 1.0).")

    log_probs = log_softmax_stable(z)
    if label_smoothing == 0.0:
        nll = -log_probs[np.arange(n_samples), y]
        return float(np.mean(nll))

    # Phân phối mục tiêu làm mượt: (1 - eps) cho nhãn đúng và eps / C cho mọi lớp
    smooth_targets = np.full_like(log_probs, label_smoothing / n_classes)
    smooth_targets[np.arange(n_samples), y] += 1.0 - label_smoothing
    return float(-np.mean(np.sum(smooth_targets * log_probs, axis=1)))


def verify_logsumexp_and_hand_example() -> None:
    """Kiểm chứng ổn định số học với logits cực đoan và đối chiếu ví dụ tính tay."""
    print("=== 1. Kiểm chứng LogSumExp và ví dụ tính bằng tay ===")

    # Ví dụ tính bằng tay: batch N = 2, C = 3 lớp
    hand_logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 1.0]], dtype=np.float64)
    hand_targets = np.array([0, 2], dtype=np.int64)

    m = np.max(hand_logits, axis=1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(hand_logits - m), axis=1, keepdims=True))
    log_probs = hand_logits - lse
    per_sample_loss = -log_probs[np.arange(2), hand_targets]
    mean_loss = float(np.mean(per_sample_loss))

    torch_ce = nn.CrossEntropyLoss()(
        torch.tensor(hand_logits, dtype=torch.float64),
        torch.tensor(hand_targets, dtype=torch.long),
    ).item()

    print("LogSumExp mỗi mẫu:", np.round(lse.ravel(), 6).tolist())
    print("Loss từng mẫu:", np.round(per_sample_loss, 6).tolist())
    print(f"Cross-Entropy NumPy: {mean_loss:.6f} | PyTorch: {torch_ce:.6f}")

    # Kiểm thử với logits biên độ lớn mà công thức ngây thơ exp(z) sẽ tràn số thành inf/nan
    extreme_logits = np.array([[1000.0, 999.0, 998.0], [-1000.0, -1001.0, -999.0]], dtype=np.float64)
    extreme_targets = np.array([0, 2], dtype=np.int64)
    with np.errstate(over="ignore", invalid="ignore"):
        naive_exp = np.exp(extreme_logits)
        naive_softmax = naive_exp / np.sum(naive_exp, axis=1, keepdims=True)
    stable_loss = cross_entropy_numpy(extreme_logits, extreme_targets)
    torch_extreme = nn.CrossEntropyLoss()(
        torch.tensor(extreme_logits, dtype=torch.float64),
        torch.tensor(extreme_targets, dtype=torch.long),
    ).item()
    print("Softmax ngây thơ tại logits 1000:", naive_softmax[0].tolist())
    print(f"Cross-Entropy ổn định tại logits cực đoan: NumPy={stable_loss:.6f} | PyTorch={torch_extreme:.6f}")


# === SNIPPET: pytorch_losses | So sánh các hàm mất mát PyTorch và bẫy Double Softmax/Sigmoid ===
def compare_pytorch_losses() -> None:
    """Minh họa MSE/L1/SmoothL1 với ngoại lai và tác hại của Softmax/Sigmoid trước Loss."""
    print("\n=== 2. So sánh các hàm mất mát PyTorch và bẫy Double Softmax/Sigmoid ===")

    # A. Hồi quy với điểm ngoại lai (outlier)
    y_true = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    y_pred_clean = torch.tensor([1.2, 1.9, 3.1, 3.8], dtype=torch.float32)
    y_pred_outlier = torch.tensor([1.2, 1.9, 3.1, 14.0], dtype=torch.float32)

    mse = nn.MSELoss()
    l1 = nn.L1Loss()
    smooth_l1 = nn.SmoothL1Loss(beta=1.0)
    print(
        f"Không có ngoại lai -> MSE={mse(y_pred_clean, y_true).item():.4f}, "
        f"L1={l1(y_pred_clean, y_true).item():.4f}, SmoothL1={smooth_l1(y_pred_clean, y_true).item():.4f}"
    )
    print(
        f"Có ngoại lai (+10)  -> MSE={mse(y_pred_outlier, y_true).item():.4f}, "
        f"L1={l1(y_pred_outlier, y_true).item():.4f}, SmoothL1={smooth_l1(y_pred_outlier, y_true).item():.4f}"
    )

    # B. Bẫy Double Softmax trên logit tự tin [10.0, 0.0, 0.0], nhãn đúng y = 0
    confident_logits = torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([0], dtype=torch.long)

    loss_correct = nn.CrossEntropyLoss()(confident_logits, target)
    loss_correct.backward()
    grad_correct = confident_logits.grad.clone().detach()

    confident_logits.grad.zero_()
    # Lỗi phổ biến: đưa xác suất sau Softmax vào CrossEntropyLoss (nội bộ lại áp thêm LogSoftmax)
    probs = F.softmax(confident_logits, dim=1)
    loss_double = nn.CrossEntropyLoss()(probs, target)
    loss_double.backward()
    grad_double = confident_logits.grad.clone().detach()

    print(
        f"Đúng cách (logits -> CrossEntropyLoss): loss={loss_correct.item():.6f}, "
        f"grad={[round(float(v), 6) for v in grad_correct[0]]}"
    )
    print(
        f"Double Softmax (probs -> CrossEntropyLoss): loss={loss_double.item():.6f}, "
        f"grad={[round(float(v), 6) for v in grad_double[0]]}"
    )

    # C. Bẫy Sigmoid trước BCEWithLogitsLoss trên logit z = 5.0, y = 1.0
    z_bin = torch.tensor([5.0], dtype=torch.float32)
    y_bin = torch.tensor([1.0], dtype=torch.float32)
    bce_correct = nn.BCEWithLogitsLoss()(z_bin, y_bin).item()
    bce_double = nn.BCEWithLogitsLoss()(torch.sigmoid(z_bin), y_bin).item()
    print(f"BCEWithLogitsLoss đúng={bce_correct:.6f} | Truyền nhầm sigmoid(z)={bce_double:.6f}")

    # D. Label smoothing và ignore_index cho chuỗi (N, T, C) làm phẳng thành (N*T, C)
    seq_logits = torch.tensor(
        [[[2.0, 0.5, -1.0], [0.1, 2.0, 0.2], [5.0, 5.0, 5.0]]],
        dtype=torch.float32,
    )  # shape (N=1, T=3, C=3)
    seq_targets = torch.tensor([[0, 1, -100]], dtype=torch.long)  # token cuối là padding (-100)
    ce_ignore = nn.CrossEntropyLoss(ignore_index=-100)(seq_logits.view(-1, 3), seq_targets.view(-1)).item()
    ce_smooth = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)(seq_logits.view(-1, 3), seq_targets.view(-1)).item()
    print(f"Chuỗi (1, 3, 3) ignore_index=-100 -> CE={ce_ignore:.6f}, LabelSmoothing(0.1)={ce_smooth:.6f}")


# === SNIPPET: training_demo | Huấn luyện MLP so sánh CrossEntropyLoss chuẩn và Double Softmax ===
class TinyClassifier(nn.Module):
    """MLP 2 lớp trả về raw logits kích thước (N, C)."""

    def __init__(self, in_features: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_training_comparison() -> None:
    """So sánh hội tụ khi truyền raw logits vs xác suất Softmax vào nn.CrossEntropyLoss."""
    print("\n=== 3. Thực nghiệm huấn luyện MLP trên dữ liệu 3 lớp ===")
    rng = set_seed(SEED)

    # Tạo 180 mẫu 3 lớp trong R^4: shape (180, 4)
    n_per_class = 60
    centers = np.array(
        [
            [2.0, 0.5, -1.0, 0.0],
            [-1.5, 2.0, 0.5, 1.0],
            [0.0, -2.0, 1.5, -1.0],
        ],
        dtype=np.float32,
    )
    X_list = [rng.normal(loc=c, scale=0.85, size=(n_per_class, 4)).astype(np.float32) for c in centers]
    X_np = np.vstack(X_list)
    y_np = np.repeat(np.arange(3, dtype=np.int64), n_per_class)

    perm = rng.permutation(len(X_np))
    X_np, y_np = X_np[perm], y_np[perm]
    X_train = torch.from_numpy(X_np[:135])
    y_train = torch.from_numpy(y_np[:135])
    X_val = torch.from_numpy(X_np[135:])
    y_val = torch.from_numpy(y_np[135:])

    def train_variant(apply_double_softmax: bool, epochs: int = 80) -> tuple[float, float, float]:
        torch.manual_seed(SEED)
        model = TinyClassifier(in_features=4, hidden_dim=16, num_classes=3)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        criterion = nn.CrossEntropyLoss()

        first_loss = 0.0
        last_loss = 0.0
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(X_train)
            loss_input = F.softmax(logits, dim=1) if apply_double_softmax else logits
            loss = criterion(loss_input, y_train)
            loss.backward()
            optimizer.step()
            if epoch == 0:
                first_loss = float(loss.item())
            last_loss = float(loss.item())

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            preds = val_logits.argmax(dim=1)
            val_acc = float((preds == y_val).float().mean().item())
        return first_loss, last_loss, val_acc

    c_start, c_end, c_acc = train_variant(apply_double_softmax=False)
    d_start, d_end, d_acc = train_variant(apply_double_softmax=True)
    print(f"Đúng cách (raw logits) : train_loss {c_start:.4f} -> {c_end:.4f} | val_acc={c_acc:.4f}")
    print(f"Double Softmax (sai)   : train_loss {d_start:.4f} -> {d_end:.4f} | val_acc={d_acc:.4f}")
    print("Lưu ý: torch.manual_seed cố định kết quả trên CPU này; tính tất định tuyệt đối giữa các backend/GPU không được đảm bảo.")


def main() -> None:
    set_seed(SEED)
    verify_logsumexp_and_hand_example()
    compare_pytorch_losses()
    run_training_comparison()


if __name__ == "__main__":
    main()
