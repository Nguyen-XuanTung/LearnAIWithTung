"""DL-17: LSTM và GRU thực dụng với PyTorch (cổng giữ/quên và nhớ xa)."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "sensor_telemetry.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/sensor_telemetry.csv"


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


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
            # Khởi tạo bias cổng giữ/quên +1.5 giúp cell giữ ký ức dài hạn ổn định ngay từ đầu
            for name, p in model.seq.named_parameters():
                if "bias" in name:
                    with torch.no_grad():
                        p[28:56].fill_(1.5)
        opt = torch.optim.AdamW(model.parameters(), lr=0.015)
        crit = nn.BCEWithLogitsLoss()
        t0 = time.perf_counter()
        for _ in range(50):
            model.train()
            for xb, yb in loader:
                opt.zero_grad(set_to_none=True)
                crit(model(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        dt = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            acc = float(((torch.sigmoid(model(X_va)) >= 0.5).float() == y_va).float().mean().item())
        print(f"  {cell.upper():<4} | params={sum(p.numel() for p in model.parameters()):4d} | Val Acc={acc:.4f} | time={dt:.3f}s")


# === SNIPPET: sensor_gru_vs_lstm | Ứng dụng GRU và LSTM trên dữ liệu cảm biến sensor_telemetry.csv ===
def compare_gru_lstm_sensor() -> None:
    """So sánh GRU gọn nhẹ và LSTM trên chuỗi cảm biến thực tế."""
    print("\n=== 3. So sánh GRU vs LSTM trên sensor_telemetry.csv (T=16) ===")
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source).sort_values("timestamp_idx").reset_index(drop=True)
    cols = ["temp_c", "vibration_mm", "pressure_bar", "current_a"]
    split = int(0.70 * len(df))

    sc = StandardScaler()
    x_tr = sc.fit_transform(df[cols].iloc[:split].to_numpy(dtype=np.float32))
    x_te = sc.transform(df[cols].iloc[split:].to_numpy(dtype=np.float32))
    y_tr = df["is_anomaly"].iloc[:split].to_numpy(dtype=np.float32)
    y_te = df["is_anomaly"].iloc[split:].to_numpy(dtype=np.float32)

    def build_win(X: np.ndarray, y: np.ndarray, w: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.asarray([X[i : i + w] for i in range(len(X) - w + 1)], dtype=np.float32)
        ys = np.asarray([y[i + w - 1] for i in range(len(X) - w + 1)], dtype=np.float32)
        return torch.from_numpy(xs), torch.from_numpy(ys).unsqueeze(1)

    X_tr_t, y_tr_t = build_win(x_tr, y_tr)
    X_te_t, y_te_t = build_win(x_te, y_te)
    pos_w = torch.tensor([float((y_tr_t == 0).sum()) / max(float((y_tr_t == 1).sum()), 1.0)], dtype=torch.float32)

    for cell in ("gru", "lstm"):
        torch.manual_seed(SEED)
        loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=32, shuffle=True)
        model = SequenceModel(cell, in_dim=4, hidden_dim=24, out_dim=1)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        t0 = time.perf_counter()
        for _ in range(25):
            model.train()
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                crit(model(bx), by).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        dt = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            preds = (torch.sigmoid(model(X_te_t)).numpy() >= 0.5).astype(int).reshape(-1)
        acc = accuracy_score(y_te_t.numpy().reshape(-1), preds)
        print(f"  {cell.upper():<4} | params={sum(p.numel() for p in model.parameters()):4d} | Test Acc={acc:.4f} | time={dt:.3f}s")


def main() -> None:
    set_seed(SEED)
    inspect_lstm_and_gru_api()
    benchmark_long_range_memory()
    compare_gru_lstm_sensor()


if __name__ == "__main__":
    main()
