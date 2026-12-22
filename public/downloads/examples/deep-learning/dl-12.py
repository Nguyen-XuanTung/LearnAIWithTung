"""DL-12: Regularization và Normalization trong PyTorch (Dropout, Weight Decay, BatchNorm, LayerNorm, Early Stopping)."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: dropout_and_normalization | Dropout, Dropout2d, BatchNorm vs LayerNorm trong PyTorch ===
def inspect_dropout_and_norms() -> None:
    """Kiểm chứng sự khác biệt train()/eval() của Dropout, Dropout2d, BatchNorm và LayerNorm."""
    print("=== 1. Dropout, Dropout2d, BatchNorm và LayerNorm trong PyTorch ===")
    set_seed(SEED)

    # A. Dropout (bảng/chuỗi) và Dropout2d (tắt cả kênh ảnh)
    x_tab = torch.ones((3, 6), dtype=torch.float32) * 2.0
    drop1d = nn.Dropout(p=0.5)
    drop1d.train()
    out_drop_tr = drop1d(x_tab)
    drop1d.eval()
    with torch.no_grad():
        out_drop_ev = drop1d(x_tab)
    print("Dropout(0.5) ở train() trên ma trận 3x6 toàn số 2.0 (giữ lại thì nhân 1/(1-p) = 2):")
    for row in out_drop_tr.tolist():
        print(f"  {row}")
    n_zero = int((out_drop_tr == 0).sum().item())
    print(f"Số phần tử bị tắt: {n_zero}/18 | trung bình train: {out_drop_tr.mean().item():.3f} | eval: {out_drop_ev[0].tolist()}")

    x_img = torch.ones((1, 8, 4, 4), dtype=torch.float32)
    drop2d = nn.Dropout2d(p=0.5)
    drop2d.train()
    ch_sums = drop2d(x_img)[0].sum(dim=(1, 2)).tolist()
    print(f"Dropout2d(0.5) tổng từng kênh 4x4 (16 ô) ở train(): {[round(v, 1) for v in ch_sums]}")

    # B. BatchNorm1d (theo cột batch N) vs LayerNorm (theo hàng đặc trưng d)
    X_mat = torch.tensor([[1.0, 1.0, 5.0, 5.0], [3.0, 7.0, 3.0, 7.0]], dtype=torch.float32)
    bn = nn.BatchNorm1d(4, momentum=0.1)
    ln = nn.LayerNorm(4)

    bn.train()
    bn_train = bn(X_mat)
    print(f"BatchNorm1d train(), chuẩn hóa từng cột: {[[round(float(v), 4) for v in r] for r in bn_train.detach()]}")
    print(f"LayerNorm, chuẩn hóa từng hàng:          {[[round(float(v), 4) for v in r] for r in ln(X_mat).detach()]}")
    bn.eval()
    with torch.no_grad():
        bn_eval_single = bn(X_mat[:1])

    ln.train()
    ln_tr_single = ln(X_mat[:1])
    ln.eval()
    with torch.no_grad():
        ln_ev_single = ln(X_mat[:1])

    ln_diff = float(torch.max(torch.abs(ln_tr_single - ln_ev_single)).item())
    print(f"BatchNorm1d eval() (N=1) chạy an toàn: {[round(float(v), 4) for v in bn_eval_single[0]]}")
    print(f"LayerNorm chạy trên N=1: sai lệch train() vs eval() = {ln_diff:.2e}")


# === SNIPPET: weight_decay_param_groups | Tách param_groups cho AdamW không phạt bias và norm 1D ===
def build_adamw_param_groups(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Tách ma trận trọng số (ndim >= 2) để phạt weight decay, giữ 0.0 cho bias và tham số norm 1D."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def demonstrate_param_groups() -> None:
    """Kiểm tra số tham số được phạt và không bị phạt weight decay."""
    print("\n=== 2. Tách param_groups trong AdamW (không phạt bias và BatchNorm/LayerNorm) ===")
    net = nn.Sequential(
        nn.Linear(16, 32, bias=False),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    opt = build_adamw_param_groups(net, lr=1e-3, weight_decay=0.05)
    n_decay = sum(p.numel() for p in opt.param_groups[0]["params"])
    n_no_decay = sum(p.numel() for p in opt.param_groups[1]["params"])
    print(f"Số phần tử chịu weight_decay=0.05 (2D weights): {n_decay} | weight_decay=0.0 (BN/bias): {n_no_decay}")


# === SNIPPET: early_stopping_and_ablation | EarlyStopping và thực nghiệm chống overfitting ===
class EarlyStopping:
    """Lưu snapshot trọng số có val_loss tốt nhất và dừng sớm khi hết patience."""

    def __init__(self, patience: int = 12, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


class FlexibleTabularNet(nn.Module):
    """MLP hỗ trợ bật/tắt BatchNorm1d và Dropout để đối chứng điều chuẩn."""

    def __init__(self, in_dim: int, hidden_dim: int = 96, dropout_p: float = 0.0, use_bn: bool = False) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=not use_bn),
            nn.BatchNorm1d(hidden_dim) if use_bn else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim, bias=not use_bn),
            nn.BatchNorm1d(hidden_dim) if use_bn else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_regularization_ablation() -> dict[str, dict[str, list[float]]]:
    """So sánh Không điều chuẩn vs Dropout+WeightDecay vs BN+Dropout+WeightDecay+EarlyStopping."""
    print("\n=== 3. Thực nghiệm chống overfitting trên dữ liệu nhiều chiều nhiễu (16 chiều, 12 chiều nhiễu) ===")
    rng = np.random.default_rng(SEED)
    n_total, d_total = 700, 16
    X = rng.normal(0.0, 1.0, size=(n_total, d_total))
    signal = X[:, 0] ** 2 - X[:, 1] ** 2 + 0.8 * X[:, 2] * X[:, 3] - 0.6
    probs = 1.0 / (1.0 + np.exp(-2.0 * signal))
    y = (rng.random(n_total) < probs).astype(np.float32)

    X_tr = torch.from_numpy(X[:180].astype(np.float32))
    y_tr = torch.from_numpy(y[:180]).unsqueeze(1)
    X_va = torch.from_numpy(X[180:330].astype(np.float32))
    y_va = torch.from_numpy(y[180:330]).unsqueeze(1)
    X_te = torch.from_numpy(X[330:].astype(np.float32))
    y_te = torch.from_numpy(y[330:]).unsqueeze(1)

    criterion = nn.BCEWithLogitsLoss()

    def eval_split(m: nn.Module, xs: torch.Tensor, ys: torch.Tensor) -> tuple[float, float]:
        m.eval()
        with torch.no_grad():
            logits = m(xs)
            loss = float(criterion(logits, ys).item())
            acc = float(((torch.sigmoid(logits) >= 0.5).float() == ys).float().mean().item())
        return loss, acc

    # Mức trần: đoán bằng chính xác suất đã sinh ra nhãn, không mô hình nào biết hơn thế
    p_te = torch.from_numpy(probs[330:].astype(np.float32)).unsqueeze(1)
    ceil_loss = float(nn.functional.binary_cross_entropy(p_te, y_te).item())
    ceil_acc = float(((p_te >= 0.5).float() == y_te).float().mean().item())
    print(f"  {'Công thức sinh nhãn (mức trần)':<32} | {'':<16} | {'':<13} | TestL={ceil_loss:.4f} | TestAcc={ceil_acc:.4f}")

    curves: dict[str, dict[str, list[float]]] = {}
    # Hai dòng cuối: cùng 180 mẫu nhưng chỉ giữ 4 cột tín hiệu, bỏ 12 cột nhiễu
    configs = [
        ("Baseline (không điều chuẩn)", 0.0, False, 0.0, False, d_total),
        ("Dropout(0.35) + AdamW(wd=0.05)", 0.35, False, 0.05, False, d_total),
        ("BN + Drop(0.3) + WD + EarlyStop", 0.30, True, 0.05, True, d_total),
        ("4 cột tín hiệu, không điều chuẩn", 0.0, False, 0.0, False, 4),
        ("4 cột tín hiệu + BN+Drop+WD+ES", 0.30, True, 0.05, True, 4),
    ]

    for name, drop_p, use_bn, wd, use_es, n_cols in configs:
        xs_tr, xs_va, xs_te = X_tr[:, :n_cols], X_va[:, :n_cols], X_te[:, :n_cols]
        set_seed(SEED)
        loader = DataLoader(TensorDataset(xs_tr, y_tr), batch_size=32, shuffle=True)
        model = FlexibleTabularNet(n_cols, hidden_dim=96, dropout_p=drop_p, use_bn=use_bn)
        opt = build_adamw_param_groups(model, lr=5e-3, weight_decay=wd)
        es = EarlyStopping(patience=12) if use_es else None

        stop_ep = 90
        tr_curve: list[float] = []
        va_curve: list[float] = []
        for epoch in range(1, 91):
            model.train()
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(bx), by)
                loss.backward()
                opt.step()
            va_loss, _ = eval_split(model, xs_va, y_va)
            tr_curve.append(eval_split(model, xs_tr, y_tr)[0])
            va_curve.append(va_loss)
            if es is not None and es.step(va_loss, model, epoch):
                stop_ep = epoch
                break

        if es is not None:
            es.restore(model)
        tr_loss, _ = eval_split(model, xs_tr, y_tr)
        te_loss, te_acc = eval_split(model, xs_te, y_te)
        w_norm = float(torch.sqrt(sum(p.detach().pow(2).sum() for p in model.parameters() if p.ndim >= 2)).item())
        ep_info = f"stop@{stop_ep}(best@{es.best_epoch})" if es is not None else "ep=90"
        print(f"  {name:<32} | {ep_info:<16} | TrainL={tr_loss:.4f} | TestL={te_loss:.4f} | TestAcc={te_acc:.4f} | ||W||={w_norm:.2f}")
        curves[name] = {"train": tr_curve, "val": va_curve, "best_epoch": [float(es.best_epoch)] if es else []}
    return curves


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    set_seed(SEED)
    inspect_dropout_and_norms()
    demonstrate_param_groups()
    run_regularization_ablation()


if __name__ == "__main__":
    main()
