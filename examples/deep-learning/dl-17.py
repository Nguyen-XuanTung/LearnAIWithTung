"""DL-17: LSTM và GRU thực dụng với PyTorch (cổng giữ ký ức và nhớ xa)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: keep_gate_by_hand | Cổng quên f = sigmoid(b_f): sau 74 bước ô nhớ còn bao nhiêu ===
def keep_gate_by_hand() -> None:
    """Ô nhớ c chỉ bị nhân với f ở mỗi bước: c_75 = f^74 * c_1 khi không ghi thêm gì."""
    print("=== 0. Ô nhớ qua 74 bước khi chỉ có cổng quên tác động ===")
    for b_f in (0.0, 3.0):
        f = 1.0 / (1.0 + math.exp(-b_f))
        print(f"b_f={b_f:.0f} -> f={f:.4f} -> f^74: log10 = {74 * math.log10(f):.1f}")


# === SNIPPET: lstm_vs_gru_api | Giải phẫu API và số tham số giữa nn.LSTM và nn.GRU ===
def inspect_lstm_and_gru_api() -> None:
    """Đối chiếu chữ ký trả về (h_n, c_n) vs h_n và tỷ lệ tham số 4x vs 3x."""
    print("=== 1. API và số tham số của nn.RNN vs nn.GRU vs nn.LSTM ===")
    torch.manual_seed(SEED)
    x = torch.randn(4, 15, 8)  # (N=4, T=15, d_in=8)

    rnn = nn.RNN(8, 16, batch_first=True)
    gru = nn.GRU(8, 16, batch_first=True)
    lstm = nn.LSTM(8, 16, batch_first=True)

    out_r, h_r = rnn(x)
    out_g, h_g = gru(x)
    out_l, (h_l, c_l) = lstm(x)  # Lưu ý: LSTM trả về tuple (h_n, c_n)

    p_r = sum(p.numel() for p in rnn.parameters())
    p_g = sum(p.numel() for p in gru.parameters())
    p_l = sum(p.numel() for p in lstm.parameters())

    print(f"nn.RNN  | out={tuple(out_r.shape)}, h_n={tuple(h_r.shape)} | params={p_r}")
    print(f"nn.GRU  | out={tuple(out_g.shape)}, h_n={tuple(h_g.shape)} | params={p_g} (3x RNN)")
    print(f"nn.LSTM | out={tuple(out_l.shape)}, h_n={tuple(h_l.shape)}, c_n={tuple(c_l.shape)} | params={p_l} (4x RNN)")


# === SNIPPET: long_dependency_benchmark | Đối đầu RNN vs GRU vs LSTM trên bài toán nhớ xa ===
class SequenceModel(nn.Module):
    """Mô hình thống nhất dùng nn.RNN, nn.GRU hoặc nn.LSTM với batch_first=True."""

    def __init__(self, cell_type: str, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.cell_type = cell_type.lower()
        if self.cell_type == "rnn":
            self.seq: nn.Module = nn.RNN(in_dim, hidden_dim, batch_first=True)
        elif self.cell_type == "gru":
            self.seq = nn.GRU(in_dim, hidden_dim, batch_first=True)
        elif self.cell_type == "lstm":
            self.seq = nn.LSTM(in_dim, hidden_dim, batch_first=True)
        else:
            raise ValueError("cell_type phải là 'rnn', 'gru' hoặc 'lstm'.")
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cell_type == "lstm":
            _, (h_n, _) = self.seq(x)
        else:
            _, h_n = self.seq(x)
        return self.head(h_n[-1])


def set_keep_gate_bias(model: SequenceModel, value: float) -> None:
    """Đặt bias của cổng giữ ký ức đúng bằng value: cổng quên f của LSTM, cổng cập nhật z của GRU.

    PyTorch xếp cổng LSTM theo thứ tự [i, f, g, o] và GRU theo [r, z, n], nên cổng cần đặt nằm ở
    khối thứ hai [H:2H]. Bias tổng là bias_ih + bias_hh, nên đặt bias_hh của khối này về 0.
    """
    h = model.seq.hidden_size
    with torch.no_grad():
        model.seq.bias_ih_l0[h : 2 * h].fill_(value)
        model.seq.bias_hh_l0[h : 2 * h].zero_()


def benchmark_long_range_memory() -> None:
    """So sánh khả năng lưu giữ và cộng dồn thông tin ở 2 vị trí đánh dấu qua T=30 bước (Adding Problem)."""
    print("\n=== 2. Bài toán nhớ xa T=30 (Adding Problem: phát hiện 2 vị trí mask=1 và tính tổng > 1.0) ===")
    rng = np.random.default_rng(SEED)
    n_samples, seq_len = 480, 30
    x_val = rng.uniform(0.0, 1.0, size=(n_samples, seq_len)).astype(np.float32)
    mask = np.zeros((n_samples, seq_len), dtype=np.float32)
    y = np.zeros((n_samples, 1), dtype=np.float32)
    for i in range(n_samples):
        p1 = rng.integers(0, seq_len // 2)
        p2 = rng.integers(seq_len // 2, seq_len)
        mask[i, p1] = 1.0
        mask[i, p2] = 1.0
        y[i, 0] = 1.0 if (x_val[i, p1] + x_val[i, p2]) > 1.0 else 0.0
    X = np.stack([x_val, mask], axis=-1)

    X_tr, y_tr = torch.from_numpy(X[:360]), torch.from_numpy(y[:360])
    X_va, y_va = torch.from_numpy(X[360:]), torch.from_numpy(y[360:])
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    for cell in ("rnn", "gru", "lstm"):
        torch.manual_seed(SEED)
        model = SequenceModel(cell, in_dim=2, hidden_dim=28, out_dim=1)
        if cell in ("gru", "lstm"):
            set_keep_gate_bias(model, 3.0)  # cổng giữ ký ức mở sẵn: sigmoid(3) = 0.95
        opt = torch.optim.AdamW(model.parameters(), lr=0.015)
        crit = nn.BCEWithLogitsLoss()
        for _ in range(50):
            model.train()
            for xb, yb in loader:
                opt.zero_grad(set_to_none=True)
                crit(model(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        model.eval()
        with torch.no_grad():
            acc = float(((torch.sigmoid(model(X_va)) >= 0.5).float() == y_va).float().mean().item())
        print(f"  {cell.upper():<4} | params={sum(p.numel() for p in model.parameters()):4d} | Val Acc={acc:.4f}")


# === SNIPPET: gate_bias_memory | Bài nhớ T=75: RNN, LSTM, GRU và bias của cổng giữ ký ức ===
MEMORY_CONFIGS = (
    ("RNN", "rnn", None),
    ("LSTM, bias mặc định", "lstm", None),
    ("LSTM, b_f=3", "lstm", 3.0),
    ("GRU, b_z=3", "gru", 3.0),
)


def build_memory_model(cell: str, keep_bias: float | None, hidden_dim: int = 16) -> SequenceModel:
    """Mô hình 16 nút ẩn cho bài nhớ; keep_bias=None giữ khởi tạo mặc định của PyTorch."""
    model = SequenceModel(cell, in_dim=2, hidden_dim=hidden_dim, out_dim=1)
    if keep_bias is not None:
        set_keep_gate_bias(model, keep_bias)
    return model


def memory_task_acc(cell: str, keep_bias: float | None, seq_len: int, seed: int, steps: int = 100) -> float:
    """Bài nhớ của bài RNN: nhãn là dấu của số ở bước đầu, mọi số còn lại là nhiễu N(0, 1)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(240, seq_len, 2)).astype(np.float32)
    signal = rng.choice([-1.0, 1.0], size=(240,)).astype(np.float32)
    X[:, 0, 0] = signal * 1.5
    y = (signal > 0).astype(np.float32)
    X_tr, y_tr = torch.from_numpy(X[:180]), torch.from_numpy(y[:180]).unsqueeze(1)
    X_va, y_va = torch.from_numpy(X[180:]), torch.from_numpy(y[180:]).unsqueeze(1)

    torch.manual_seed(seed)
    model = build_memory_model(cell, keep_bias)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    crit = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        crit(model(X_tr), y_tr).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        return float(((torch.sigmoid(model(X_va)) >= 0.5).float() == y_va).float().mean().item())


def grad_to_first_step(cell: str, keep_bias: float | None, seq_len: int) -> float:
    """Độ lớn trung bình của d h_T / d x_0 ở mô hình vừa khởi tạo."""
    torch.manual_seed(SEED)
    model = build_memory_model(cell, keep_bias)
    torch.manual_seed(0)
    x = torch.randn(64, seq_len, 2, requires_grad=True)
    out = model.seq(x)
    h_n = out[1][0] if cell == "lstm" else out[1]
    h_n[-1].sum().backward()
    return float(x.grad[:, 0, :].norm(dim=1).mean().item())


def compare_keep_gate_memory(seeds: int = 5) -> dict:
    """Gradient lúc khởi tạo theo T, rồi Val Acc trung bình trên bài nhớ T=75 cho bốn cấu hình."""
    print("\n=== 3. Bài nhớ của bài RNN: RNN, LSTM, GRU và bias của cổng giữ ký ức ===")
    grad_T = (1, 5, 10, 20, 30, 50, 75, 100)
    grads: dict[str, list[float]] = {}
    print("log10 |dh_T/dx_0| lúc khởi tạo, T =", ", ".join(str(t) for t in grad_T))
    for name, cell, keep_bias in MEMORY_CONFIGS:
        grads[name] = [grad_to_first_step(cell, keep_bias, t) for t in grad_T]
        print(f"  {name:<20}| " + " ".join(f"{math.log10(g):6.1f}" for g in grads[name]))

    print(f"Val Acc trung bình trên {seeds} seed, T=75, 100 bước AdamW:")
    accs: dict[str, float] = {}
    for name, cell, keep_bias in MEMORY_CONFIGS:
        accs[name] = float(np.mean([memory_task_acc(cell, keep_bias, 75, seed) for seed in range(seeds)]))
        print(f"  {name:<20}| {accs[name]:.2f}")
    return {"grad_T": grad_T, "grads": grads, "accs": accs}


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    torch.set_num_threads(1)  # mạng nhỏ, chạy tuần tự theo thời gian: một luồng CPU nhanh hơn
    set_seed(SEED)
    keep_gate_by_hand()
    inspect_lstm_and_gru_api()
    benchmark_long_range_memory()
    compare_keep_gate_memory()


if __name__ == "__main__":
    main()
