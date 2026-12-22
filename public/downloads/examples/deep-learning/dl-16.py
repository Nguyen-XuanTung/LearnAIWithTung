"""DL-16: RNN cho dữ liệu chuỗi với PyTorch (nn.RNN, batch_first và cảm biến thực tế)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "sensor_telemetry.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/sensor_telemetry.csv"


def set_seed(seed: int = SEED) -> None:
    """Cố định hạt giống cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: scalar_rnn_by_hand | RNN một chiều: h_t = tanh(0.5 x_t + 0.8 h_{t-1}) tính bằng nn.RNN ===
def scalar_rnn_by_hand() -> list[float]:
    """nn.RNN với 1 đầu vào, 1 trạng thái ẩn, trọng số đặt tay; chỉ bước đầu có tín hiệu."""
    print("=== 0. RNN một số: tín hiệu ở bước 1, các bước sau đầu vào bằng 0 ===")
    rnn = nn.RNN(input_size=1, hidden_size=1, batch_first=True)
    with torch.no_grad():
        rnn.weight_ih_l0.fill_(0.5)
        rnn.weight_hh_l0.fill_(0.8)
        rnn.bias_ih_l0.zero_()
        rnn.bias_hh_l0.zero_()
    x = torch.tensor([[[1.0], [0.0], [0.0], [0.0], [0.0]]])  # (N=1, T=5, d=1)
    with torch.no_grad():
        out, _ = rnn(x)
    hs = [round(float(v), 4) for v in out[0, :, 0]]
    print(f"x = [1, 0, 0, 0, 0] -> h = {hs}")
    return hs


# === SNIPPET: rnn_batch_first_shapes | Quy ước shape nn.RNN(batch_first=True) và tham số ===
def inspect_rnn_shapes_and_params() -> None:
    """Kiểm tra đầu ra (out, h_n) cho 1 tầng, nhiều tầng và hai chiều (bidirectional)."""
    print("=== 1. Quy ước tensor (N, T, d_in) của nn.RNN với batch_first=True ===")
    torch.manual_seed(SEED)
    x = torch.randn(4, 10, 6)  # batch=4, seq_len=10, d_in=6

    rnn_1 = nn.RNN(input_size=6, hidden_size=12, num_layers=1, batch_first=True)
    out_1, h_1 = rnn_1(x)
    p_1 = sum(p.numel() for p in rnn_1.parameters())
    print(f"1 tầng 1 chiều  | x={tuple(x.shape)} -> out={tuple(out_1.shape)}, h_n={tuple(h_1.shape)} | params={p_1}")

    rnn_bi = nn.RNN(input_size=6, hidden_size=12, num_layers=2, batch_first=True, bidirectional=True)
    out_bi, h_bi = rnn_bi(x)
    p_bi = sum(p.numel() for p in rnn_bi.parameters())
    print(f"2 tầng 2 chiều  | out={tuple(out_bi.shape)}, h_n={tuple(h_bi.shape)} | params={p_bi}")

    # Kiểm chứng h_n[0] ở 1 tầng 1 chiều trùng khít bước thời gian cuối out[:, -1, :]
    diff = float(torch.max(torch.abs(h_1[-1] - out_1[:, -1, :])).item())
    print(f"Sai lệch giữa h_n[-1] và out[:, -1, :]: {diff:.2e}")


# === SNIPPET: sensor_rnn_anomaly | Phát hiện bất thường chuỗi cảm biến bằng nn.RNN ===
class SensorRNNClassifier(nn.Module):
    """Mô hình nn.RNN phân loại chuỗi cửa sổ thời gian (N, T, 4) -> logit (N, 1)."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 24, num_layers: int = 1) -> None:
        super().__init__()
        self.rnn = nn.RNN(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.rnn(x)  # h_n: (num_layers, N, hidden_dim)
        return self.head(h_n[-1])


def make_sliding_windows(X: np.ndarray, y: np.ndarray, window: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Biến chuỗi 2D (L, d) thành tập cửa sổ 3D (L - window + 1, window, d)."""
    xs, ys = [], []
    for i in range(len(X) - window + 1):
        xs.append(X[i : i + window])
        ys.append(y[i + window - 1])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_sensor_rnn() -> None:
    """Huấn luyện nn.RNN phát hiện bất thường trên sensor_telemetry.csv không rò rỉ tương lai."""
    print("\n=== 2. Phân loại bất thường trên chuỗi sensor_telemetry.csv ===")
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source).sort_values("timestamp_idx").reset_index(drop=True)
    feat_cols = ["temp_c", "vibration_mm", "pressure_bar", "current_a"]

    # Tách theo thứ tự thời gian (70% đầu train, 30% sau test) trước khi chuẩn hóa
    split_idx = int(0.70 * len(df))
    scaler = StandardScaler()
    X_tr_raw = scaler.fit_transform(df[feat_cols].iloc[:split_idx].to_numpy(dtype=np.float32))
    X_te_raw = scaler.transform(df[feat_cols].iloc[split_idx:].to_numpy(dtype=np.float32))
    y_tr_raw = df["is_anomaly"].iloc[:split_idx].to_numpy(dtype=np.float32)
    y_te_raw = df["is_anomaly"].iloc[split_idx:].to_numpy(dtype=np.float32)

    X_tr_win, y_tr_win = make_sliding_windows(X_tr_raw, y_tr_raw, window=12)
    X_te_win, y_te_win = make_sliding_windows(X_te_raw, y_te_raw, window=12)

    n_pos = float((y_tr_win == 1).sum())
    n_neg = float((y_tr_win == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)

    torch.manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_win), torch.from_numpy(y_tr_win).unsqueeze(1)),
        batch_size=32,
        shuffle=True,
    )
    model = SensorRNNClassifier(in_dim=4, hidden_dim=24, num_layers=1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)

    for epoch in range(1, 26):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_te_win))).squeeze(1).numpy()
    preds = (probs >= 0.5).astype(int)
    print(f"Cửa sổ (T=12) -> Train={X_tr_win.shape}, Test={X_te_win.shape}, pos_weight={pos_weight.item():.2f}")
    print(f"Số cửa sổ bất thường trong tập test: {int(y_te_win.sum())}")
    print(f"SensorRNN Test Accuracy={accuracy_score(y_te_win, preds):.4f} | F1={f1_score(y_te_win, preds):.4f}")

    # Mốc so sánh không dùng thứ tự: hồi quy logistic chỉ nhìn hàng cuối của mỗi cửa sổ
    base = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_tr_win[:, -1, :], y_tr_win)
    base_pred = base.predict(X_te_win[:, -1, :])
    print(f"Hồi quy logistic chỉ nhìn hàng cuối: Accuracy={accuracy_score(y_te_win, base_pred):.4f} | F1={f1_score(y_te_win, base_pred):.4f}")


# === SNIPPET: rnn_long_memory_limit | Giới hạn nhớ xa và xử lý chuỗi độ dài khác nhau ===
def memory_task_acc(seq_len: int, seed: int = SEED) -> float:
    """Huấn luyện RNN thuần trên bài nhớ: nhãn là dấu của số ở bước t=0, các bước sau là nhiễu."""
    rng = np.random.default_rng(seed)
    n_samples = 240
    X = rng.normal(0.0, 1.0, size=(n_samples, seq_len, 2)).astype(np.float32)
    signal = rng.choice([-1.0, 1.0], size=(n_samples,)).astype(np.float32)
    X[:, 0, 0] = signal * 1.5  # Thông tin quyết định chỉ nằm ở bước t=0, sau đó là nhiễu N(0, 1)
    y = (signal > 0).astype(np.float32)

    X_tr, y_tr = torch.from_numpy(X[:180]), torch.from_numpy(y[:180]).unsqueeze(1)
    X_va, y_va = torch.from_numpy(X[180:]), torch.from_numpy(y[180:]).unsqueeze(1)

    torch.manual_seed(seed)
    net = SensorRNNClassifier(in_dim=2, hidden_dim=16)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    crit = nn.BCEWithLogitsLoss()
    for _ in range(45):
        net.train()
        opt.zero_grad(set_to_none=True)
        crit(net(X_tr), y_tr).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    net.eval()
    with torch.no_grad():
        return float(((torch.sigmoid(net(X_va)) >= 0.5).float() == y_va).float().mean().item())


def grad_to_first_step(seq_len: int) -> float:
    """Độ lớn trung bình của d h_T / d x_0 ở RNN vừa khởi tạo: x_0 còn tác động bao nhiêu sau T bước."""
    torch.manual_seed(SEED)
    net = SensorRNNClassifier(in_dim=2, hidden_dim=16)
    torch.manual_seed(0)
    x = torch.randn(64, seq_len, 2, requires_grad=True)
    _, h_n = net.rnn(x)
    h_n[-1].sum().backward()
    return float(x.grad[:, 0, :].norm(dim=1).mean().item())


def demonstrate_rnn_memory_decay_and_gather() -> dict:
    """Chứng minh RNN thuần quên nhanh khi khoảng cách T tăng và cách lấy đúng bước cuối thực."""
    print("\n=== 3. Giới hạn nhớ xa của RNN thuần và trích trạng thái cuối hợp lệ ===")
    for seq_len in (6, 75):
        acc = memory_task_acc(seq_len)
        print(f"  T={seq_len:2d} (tín hiệu tại t=0) -> RNN thuần Val Acc={acc:.4f}")

    torch.manual_seed(SEED)
    w_hh = SensorRNNClassifier(in_dim=2, hidden_dim=16).rnn.weight_hh_l0.detach().numpy()
    print(f"Bán kính phổ của W_hh lúc khởi tạo: {max(abs(np.linalg.eigvals(w_hh))):.2f}")
    print("Gradient của h_T theo x_0 ở RNN vừa khởi tạo (log10, càng âm càng nhỏ):")
    grads = {}
    for seq_len in (1, 5, 10, 20, 30, 50, 75):
        grads[seq_len] = grad_to_first_step(seq_len)
        print(f"  T={seq_len:2d}: log10 |dh_T/dx_0| = {math.log10(grads[seq_len]):.1f}")

    print("Số lần chạy đạt Val Acc >= 0.9 trên 10 seed:")
    wins = {}
    for seq_len in (6, 15, 30, 50, 75):
        accs = [memory_task_acc(seq_len, seed=s) for s in range(10)]
        wins[seq_len] = sum(a >= 0.9 for a in accs)
        print(f"  T={seq_len:2d}: {wins[seq_len]}/10")

    # Trích bước cuối thực (bỏ qua padding phía sau) bằng chỉ số lengths - 1
    out_seq = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    lengths = torch.tensor([2, 4], dtype=torch.long)
    last_valid = out_seq[torch.arange(out_seq.size(0)), lengths - 1]
    print(f"Trích đúng bước cuối thực với lengths=[2, 4] -> shape={tuple(last_valid.shape)}, mẫu 0={last_valid[0].tolist()}")
    return {"grad": grads, "wins": wins}


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    set_seed(SEED)
    scalar_rnn_by_hand()
    inspect_rnn_shapes_and_params()
    train_sensor_rnn()
    demonstrate_rnn_memory_decay_and_gather()


if __name__ == "__main__":
    main()
