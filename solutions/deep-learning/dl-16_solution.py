"""Lời giải tham khảo DL-16 (4 dạng bài tập): RNN cho dữ liệu chuỗi với PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def analyze_rnn_shapes() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích out và h_n của nn.RNN(batch_first=True)."""
    # nn.RNN(input_size=8, hidden_size=16, num_layers=2, batch_first=True) trên x (4, 12, 8)
    return {
        "out_shape": (4, 12, 16),
        "hn_shape": (2, 4, 16),
        "uses_batch_first": True,
        "last_layer_hn_matches_last_step": True,
    }


class SensorRNNPredictor(nn.Module):
    """Dạng B (Chỉnh sửa code): Hỗ trợ cấu hình bidirectional ghép đúng trạng thái cuối hai chiều."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, bidirectional: bool = False) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.rnn = nn.RNN(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        feat_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.rnn(x)
        if self.bidirectional:
            # h_n có shape (2, N, H): ghép chiều xuôi h_n[-2] và chiều ngược h_n[-1]
            feat = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        else:
            feat = h_n[-1]
        return self.fc(feat)


def fixed_padded_rnn_classification(
    seqs: torch.Tensor,
    lengths: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, object]:
    """Dạng C (Debug): Sửa 3 lỗi thiếu batch_first=True, lấy nhầm bước padding cuối và quên clip_grad_norm_."""
    torch.manual_seed(42)
    rnn = nn.RNN(input_size=seqs.shape[2], hidden_size=12, batch_first=True)
    head = nn.Linear(12, 2)
    opt = torch.optim.AdamW(list(rnn.parameters()) + list(head.parameters()), lr=0.02)
    crit = nn.CrossEntropyLoss()

    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        out, _ = rnn(seqs)
        # Chỉ lấy trạng thái tại bước thực cuối cùng lengths - 1 (tránh bước <PAD>)
        last_valid = out[torch.arange(seqs.size(0)), lengths - 1]
        loss = crit(head(last_valid), labels)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(rnn.parameters()) + list(head.parameters()), max_norm=1.0).item())
        opt.step()

    with torch.no_grad():
        out_eval, _ = rnn(seqs)
        valid_eval = out_eval[torch.arange(seqs.size(0)), lengths - 1]
        acc = float((head(valid_eval).argmax(dim=1) == labels).float().mean().item())
    return {
        "valid_hidden_shape": tuple(valid_eval.shape),
        "final_loss": round(float(loss.item()), 4),
        "last_grad_norm_before_clip": round(grad_norm, 4),
        "acc": round(acc, 4),
    }


def train_sensor_rnn_window(df: pd.DataFrame) -> dict[str, object]:
    """Dạng D (Áp dụng): Chia theo thời gian trên sensor_telemetry.csv, tạo cửa sổ T=10 và chạy nn.RNN."""
    df_sorted = df.sort_values("timestamp_idx").reset_index(drop=True)
    cols = ["temp_c", "vibration_mm", "pressure_bar", "current_a"]
    split = int(0.75 * len(df_sorted))

    sc = StandardScaler()
    x_tr_raw = sc.fit_transform(df_sorted[cols].iloc[:split].to_numpy(dtype=np.float32))
    x_te_raw = sc.transform(df_sorted[cols].iloc[split:].to_numpy(dtype=np.float32))
    y_tr_raw = df_sorted["is_anomaly"].iloc[:split].to_numpy(dtype=np.float32)
    y_te_raw = df_sorted["is_anomaly"].iloc[split:].to_numpy(dtype=np.float32)

    def make_win(X: np.ndarray, y: np.ndarray, w: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        xs = [X[i : i + w] for i in range(len(X) - w + 1)]
        ys = [y[i + w - 1] for i in range(len(X) - w + 1)]
        return torch.from_numpy(np.asarray(xs, dtype=np.float32)), torch.from_numpy(np.asarray(ys, dtype=np.float32)).unsqueeze(1)

    X_tr, y_tr = make_win(x_tr_raw, y_tr_raw, w=10)
    X_te, y_te = make_win(x_te_raw, y_te_raw, w=10)

    torch.manual_seed(42)
    model = SensorRNNPredictor(in_dim=4, hidden_dim=16, num_classes=1, bidirectional=False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    crit = nn.BCEWithLogitsLoss()

    last_loss = 0.0
    model.train()
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = crit(model(X_tr), y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(X_te)).numpy() >= 0.5).astype(int).reshape(-1)
    return {
        "train_windows": int(X_tr.shape[0]),
        "test_acc": round(float(accuracy_score(y_te.numpy().reshape(-1), preds)), 4),
        "last_loss": round(last_loss, 4),
    }


if __name__ == "__main__":
    print("EX1:", analyze_rnn_shapes())
    torch.manual_seed(42)
    bi_net = SensorRNNPredictor(in_dim=4, hidden_dim=10, num_classes=3, bidirectional=True)
    out_bi = bi_net(torch.randn(3, 8, 4))
    print("EX2:", {"out_shape": tuple(out_bi.shape), "params": sum(p.numel() for p in bi_net.parameters())})
    torch.manual_seed(42)
    s_seqs = torch.randn(6, 5, 3)
    s_lens = torch.tensor([2, 4, 3, 5, 2, 4], dtype=torch.long)
    s_lbls = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
    print("EX3:", fixed_padded_rnn_classification(s_seqs, s_lens, s_lbls))
    df_sensor = pd.read_csv(ROOT / "datasets" / "sensor_telemetry.csv")
    print("EX4:", train_sensor_rnn_window(df_sensor))
