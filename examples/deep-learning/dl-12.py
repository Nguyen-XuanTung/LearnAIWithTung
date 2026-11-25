"""DL-12: Điều chuẩn trong Deep Learning (Inverted Dropout, Weight Decay và Early Stopping)."""

from __future__ import annotations

import copy
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU.

    Lưu ý: tính tất định tuyệt đối giữa các backend phần cứng hoặc GPU khác nhau không được đảm bảo.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: inverted_dropout_scratch | Cài đặt Inverted Dropout bằng NumPy và kiểm tra kỳ vọng ===
def inverted_dropout_forward(
    H: np.ndarray,
    p: float,
    training: bool = True,
    mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Chạy lượt xuôi Inverted Dropout trên tensor đầu vào H bất kỳ.

    Trong lúc huấn luyện, mỗi phần tử được giữ với xác suất (1 - p) và nhân hệ số 1/(1 - p)
    để giữ nguyên kỳ vọng E[H_tilde] = H, giúp lượt suy luận không cần nhân lại hệ số.
    """
    if not (0.0 <= p < 1.0):
        raise ValueError(f"Xác suất drop p phải nằm trong [0, 1), nhận được p={p}.")

    H_arr = np.asarray(H, dtype=np.float64)
    if not training or p == 0.0:
        return H_arr.copy(), None

    keep_prob = 1.0 - p
    if mask is None:
        gen = rng if rng is not None else np.random.default_rng(SEED)
        used_mask = (gen.random(H_arr.shape) < keep_prob).astype(np.float64)
    else:
        used_mask = np.asarray(mask, dtype=np.float64)
        if used_mask.shape != H_arr.shape:
            raise ValueError(f"Kích thước mask {used_mask.shape} không khớp H {H_arr.shape}.")

    scale = 1.0 / keep_prob
    out = (H_arr * used_mask) * scale
    return out, used_mask


def inverted_dropout_backward(
    grad_out: np.ndarray,
    mask: np.ndarray | None,
    p: float,
    training: bool = True,
) -> np.ndarray:
    """Lan truyền ngược qua Inverted Dropout: chỉ truyền gradient qua các nút được giữ lại."""
    grad_arr = np.asarray(grad_out, dtype=np.float64)
    if not training or p == 0.0:
        return grad_arr.copy()
    if mask is None:
        raise ValueError("Cần cung cấp mask đã lưu từ lượt xuôi khi training=True.")
    scale = 1.0 / (1.0 - p)
    return grad_arr * mask * scale


def run_dropout_demo() -> None:
    """Chạy ví dụ tính tay (2, 4), kiểm chứng kỳ vọng Monte Carlo và đối chiếu shape tensor."""
    H_hand = np.array([[2.0, 0.0, 4.0, 1.0], [1.0, 3.0, 0.0, 2.0]], dtype=np.float64)
    M_hand = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    grad_up = np.array([[0.5, 1.0, -0.5, 2.0], [1.5, -1.0, 0.5, 1.0]], dtype=np.float64)
    p = 0.5

    H_train, used_mask = inverted_dropout_forward(H_hand, p=p, training=True, mask=M_hand)
    H_eval, _ = inverted_dropout_forward(H_hand, p=p, training=False)
    grad_H = inverted_dropout_backward(grad_up, used_mask, p=p, training=True)

    # Kiểm chứng tính không chệch E[H_tilde] = H qua 20.000 lượt lấy mẫu ngẫu nhiên
    rng = np.random.default_rng(SEED)
    n_trials = 20000
    keep_prob = 1.0 - p
    masks = (rng.random((n_trials, *H_hand.shape)) < keep_prob).astype(np.float64)
    mc_mean = np.mean(H_hand[None, :, :] * masks / keep_prob, axis=0)
    max_mc_err = float(np.max(np.abs(mc_mean - H_hand)))

    # Kiểm tra shape trên 3 chuẩn tensor trong PyTorch: (N, d), (N, C, H, W), (N, T, d_model)
    set_seed(SEED)
    x_tab = torch.ones((4, 8))
    x_img = torch.ones((2, 3, 4, 4))
    x_seq = torch.ones((2, 5, 16))

    drop_1d = nn.Dropout(p=0.5)
    drop_2d = nn.Dropout2d(p=0.5)
    drop_1d.train()
    drop_2d.train()
    out_tab = drop_1d(x_tab)
    out_img = drop_2d(x_img)
    out_seq = drop_1d(x_seq)

    # Đếm số kênh bị tắt hoàn toàn trong Dropout2d trên ảnh đầu tiên
    channel_sums = out_img[0].sum(dim=(1, 2)).tolist()

    print("=== 1. Inverted Dropout (tính tay & kiểm chứng kỳ vọng) ===")
    print("H_hand (2, 4):", H_hand.tolist())
    print("H_train (p=0.5, scale=2.0):", H_train.tolist())
    print("H_eval (inference):", H_eval.tolist())
    print("grad_H (backward):", grad_H.tolist())
    print(f"Sai số kỳ vọng Monte Carlo (20.000 mẫu): {max_mc_err:.4f}")
    print(
        f"Shapes PyTorch -> bảng: {tuple(out_tab.shape)}, ảnh: {tuple(out_img.shape)}, chuỗi: {tuple(out_seq.shape)}"
    )
    print("Tổng từng kênh ảnh 0 sau nn.Dropout2d(0.5):", [round(v, 1) for v in channel_sums])


# === SNIPPET: weight_decay_and_param_groups | Tách nhóm Weight Decay cho weights và không phạt bias ===
def build_optimizer_with_weight_decay(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    optimizer_type: str = "adamw",
) -> torch.optim.Optimizer:
    """Tạo optimizer tách riêng tham số 2D+ (phạt weight decay) và bias/1D (không phạt).

    Không phạt hệ số chặn (bias) giúp tránh làm lệch mức nền của đầu ra.
    """
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if optimizer_type == "sgd":
        return torch.optim.SGD(param_groups, lr=lr)
    if optimizer_type == "adamw":
        return torch.optim.AdamW(param_groups, lr=lr)
    raise ValueError(f"Không hỗ trợ optimizer_type='{optimizer_type}'.")


def run_weight_decay_demo() -> None:
    """Đối chiếu 1 bước SGD thủ công với PyTorch khi tách param_groups (áp dụng tương tự cho AdamW)."""
    w = torch.tensor([[2.0, -1.0]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    lr = 0.1
    wd = 0.1

    # Gán gradient giả định khớp với bài tính tay: grad_w = [1.0, -2.0], grad_b = [0.4]
    w.grad = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
    b.grad = torch.tensor([0.4], dtype=torch.float64)

    opt = torch.optim.SGD(
        [
            {"params": [w], "weight_decay": wd},
            {"params": [b], "weight_decay": 0.0},
        ],
        lr=lr,
    )
    opt.step()

    # So sánh nếu dùng thẳng weight_decay cho cả bias
    b_naive = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    b_naive.grad = torch.tensor([0.4], dtype=torch.float64)
    opt_naive = torch.optim.SGD([b_naive], lr=lr, weight_decay=wd)
    opt_naive.step()

    print("\n=== 2. Weight Decay & tách param_groups (1 bước SGD, lr=0.1, wd=0.1) ===")
    print("w sau 1 bước (tách decay):", np.round(w.detach().numpy(), 4).tolist())
    print(f"b sau 1 bước (không phạt bias): {b.item():.4f} | nếu phạt nhầm bias: {b_naive.item():.4f}")


# === SNIPPET: early_stopping_helper | Lớp EarlyStopping lưu bản sao trọng số tốt nhất ===
class EarlyStopping:
    """Theo dõi validation loss và khôi phục trọng số tốt nhất khi hết kiên nhẫn."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4) -> None:
        if patience < 1:
            raise ValueError("patience phải >= 1.")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """Cập nhật trạng thái sau mỗi epoch; trả về True nếu nên dừng huấn luyện."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            # Dùng copy.deepcopy để snapshot trọng số không bị ghi đè bởi các bước cập nhật sau
            self.best_state = copy.deepcopy(model.state_dict())
            return False

        self.counter += 1
        return self.counter >= self.patience

    def restore_best_weights(self, model: nn.Module) -> None:
        """Nạp lại trọng số tốt nhất đã lưu vào mô hình."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# === SNIPPET: overfitting_regularization_experiment | Thực nghiệm đối chiếu trên MLP ===
class RegularizedMLP(nn.Module):
    """Mạng MLP 3 lớp có cấu hình xác suất Dropout cho bài toán phân loại nhị phân."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_noisy_tabular_dataset(
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tạo dữ liệu phân loại nhị phân có 16 đặc trưng (12 chiều nhiễu) dễ gây quá khớp."""
    rng = np.random.default_rng(seed)
    n_total = 700
    d_total = 16

    X = rng.normal(0.0, 1.0, size=(n_total, d_total))
    # Quy luật thật phụ thuộc phi tuyến vào 4 đặc trưng đầu, 12 đặc trưng còn lại là nhiễu
    signal = (
        1.8 * np.sin(1.3 * X[:, 0])
        + 1.5 * X[:, 1]
        - 1.2 * (X[:, 2] ** 2 - 1.0)
        + 0.8 * X[:, 0] * X[:, 1]
    )
    probs = 1.0 / (1.0 + np.exp(-2.0 * (signal + rng.normal(0.0, 0.35, size=n_total))))
    y = (probs >= 0.5).astype(np.float32)

    # Chia train (180 mẫu), validation (150 mẫu), test (370 mẫu)
    X_train = torch.tensor(X[:180], dtype=torch.float32)
    y_train = torch.tensor(y[:180, None], dtype=torch.float32)
    X_val = torch.tensor(X[180:330], dtype=torch.float32)
    y_val = torch.tensor(y[180:330, None], dtype=torch.float32)
    X_test = torch.tensor(X[330:], dtype=torch.float32)
    y_test = torch.tensor(y[330:, None], dtype=torch.float32)
    return X_train, y_train, X_val, y_val, X_test, y_test


def evaluate_model(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
) -> tuple[float, float]:
    """Đánh giá loss và accuracy ở chế độ eval() cùng torch.no_grad()."""
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = float(criterion(logits, y).item())
        preds = (torch.sigmoid(logits) >= 0.5).float()
        acc = float((preds == y).float().mean().item())
    return loss, acc


def weight_l2_norm(model: nn.Module) -> float:
    """Tính chuẩn L2 của các ma trận trọng số (không tính bias)."""
    sq_sum = 0.0
    for name, param in model.named_parameters():
        if param.ndim >= 2 and not name.endswith(".bias"):
            sq_sum += float(torch.sum(param.detach() ** 2).item())
    return float(np.sqrt(sq_sum))


def train_experiment(
    name: str,
    init_state: dict[str, torch.Tensor],
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    dropout_p: float,
    weight_decay: float,
    use_early_stopping: bool,
    epochs: int = 200,
    lr: float = 0.004,
) -> dict[str, float | int | str]:
    """Huấn luyện một cấu hình điều chuẩn từ cùng điểm khởi tạo ban đầu."""
    set_seed(SEED)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    model = RegularizedMLP(in_dim=X_train.shape[1], hidden_dim=96, dropout_p=dropout_p)
    model.load_state_dict(copy.deepcopy(init_state))

    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer_with_weight_decay(
        model, lr=lr, weight_decay=weight_decay, optimizer_type="adamw"
    )
    stopper = EarlyStopping(patience=25, min_delta=1e-4) if use_early_stopping else None

    stopped_epoch = epochs
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

        val_loss, _ = evaluate_model(model, X_val, y_val, criterion)
        if stopper is not None and stopper.step(val_loss, model, epoch):
            stopped_epoch = epoch
            break

    if stopper is not None:
        stopper.restore_best_weights(model)
        best_epoch = stopper.best_epoch
    else:
        best_epoch = epochs

    train_loss, train_acc = evaluate_model(model, X_train, y_train, criterion)
    val_loss, val_acc = evaluate_model(model, X_val, y_val, criterion)
    test_loss, test_acc = evaluate_model(model, X_test, y_test, criterion)
    w_norm = weight_l2_norm(model)

    return {
        "name": name,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "test_loss": test_loss,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "w_norm": w_norm,
    }


def run_regularization_comparison() -> None:
    """So sánh Baseline và các kỹ thuật điều chuẩn, đồng thời kiểm tra train() vs eval()."""
    set_seed(SEED)
    data = make_noisy_tabular_dataset(SEED)
    base_model = RegularizedMLP(in_dim=16, hidden_dim=96, dropout_p=0.0)
    init_state = copy.deepcopy(base_model.state_dict())

    configs = [
        ("1. Không điều chuẩn (Baseline)", 0.0, 0.0, False),
        ("2. Chỉ Weight Decay (wd=1.2)", 0.0, 1.2, False),
        ("3. Chỉ Dropout (p=0.45)", 0.45, 0.0, False),
        ("4. Kết hợp (Drop=0.3, wd=1.2, ES)", 0.30, 1.2, True),
    ]

    print("\n=== 3. So sánh hiệu quả điều chuẩn trên MLP (180 train / 150 val / 370 test) ===")
    for label, drop_p, wd, use_es in configs:
        res = train_experiment(label, init_state, data, drop_p, wd, use_es)
        print(
            f"{res['name']:<37} | Ep={res['best_epoch']:>3}/{res['stopped_epoch']:<3} "
            f"| TrainL={res['train_loss']:.4f} | ValL={res['val_loss']:.4f} "
            f"| TestL={res['test_loss']:.4f} | TestAcc={res['test_acc']*100:.1f}% "
            f"| ||W||={res['w_norm']:.2f}"
        )

    # Minh họa sự khác biệt giữa quên model.eval() và dùng đúng model.eval() + torch.no_grad()
    set_seed(SEED)
    _, _, _, _, X_test, _ = data
    probe_model = RegularizedMLP(in_dim=16, hidden_dim=96, dropout_p=0.4)
    probe_model.train()
    pred_train_1 = torch.sigmoid(probe_model(X_test[:5])).detach().numpy().ravel()
    pred_train_2 = torch.sigmoid(probe_model(X_test[:5])).detach().numpy().ravel()
    train_mode_diff = float(np.max(np.abs(pred_train_1 - pred_train_2)))

    probe_model.eval()
    with torch.no_grad():
        pred_eval_1 = torch.sigmoid(probe_model(X_test[:5])).numpy().ravel()
        pred_eval_2 = torch.sigmoid(probe_model(X_test[:5])).numpy().ravel()
    eval_mode_diff = float(np.max(np.abs(pred_eval_1 - pred_eval_2)))

    print("\n=== 4. Kiểm tra model.train() vs model.eval() khi suy luận ===")
    print(f"Độ lệch giữa 2 lần chạy ở model.train(): {train_mode_diff:.4f} (nhiễu ngẫu nhiên do Dropout!)")
    print(f"Độ lệch giữa 2 lần chạy ở model.eval() : {eval_mode_diff:.4e} (ổn định tuyệt đối)")


def main() -> None:
    set_seed(SEED)
    run_dropout_demo()
    run_weight_decay_demo()
    run_regularization_comparison()


if __name__ == "__main__":
    main()
