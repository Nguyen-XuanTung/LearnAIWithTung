"""Lời giải tham khảo DL-17 (4 dạng bài tập): LSTM và GRU thực dụng với PyTorch."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def analyze_lstm_gru_outputs() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích khác biệt chữ ký đầu ra và tỷ lệ tham số của LSTM vs GRU."""
    return {
        "lstm_state_tuple": "(h_n, c_n)",
        "gru_returns_cell_state": False,
        "gru_to_lstm_param_ratio": 0.75,
        "cell_state_purpose": "Đường cao tốc truyền thông tin dài hạn giúp giảm triệt tiêu gradient.",
    }


class SequenceGatedClassifier(nn.Module):
    """Dạng B (Chỉnh sửa code): Hỗ trợ chọn lstm hoặc gru, tự xử lý dropout khi num_layers == 1."""

    def __init__(
        self,
        cell_type: str,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.cell_type = cell_type.strip().lower()
        effective_drop = dropout if num_layers > 1 else 0.0
        if self.cell_type == "lstm":
            self.rnn: nn.Module = nn.LSTM(
                in_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=effective_drop
            )
        elif self.cell_type == "gru":
            self.rnn = nn.GRU(
                in_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=effective_drop
            )
        else:
            raise ValueError("cell_type phải là 'lstm' hoặc 'gru'.")
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cell_type == "lstm":
            _, (h_n, _) = self.rnn(x)
        else:
            _, h_n = self.rnn(x)
        return self.head(h_n[-1])


def fixed_lstm_forward_bugs(x: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa 3 lỗi thiếu batch_first=True, unpack sai (h_n, c_n) và lấy sai chiều h_n."""
    torch.manual_seed(42)
    lstm = nn.LSTM(input_size=x.shape[2], hidden_size=12, num_layers=2, batch_first=True)
    head = nn.Linear(12, 3)
    out, (h_n, c_n) = lstm(x)
    logits = head(h_n[-1])
    return {
        "out_shape": tuple(out.shape),
        "hn_shape": tuple(h_n.shape),
        "cn_shape": tuple(c_n.shape),
        "logits_shape": tuple(logits.shape),
    }


def compare_rnn_lstm_gru_memory() -> dict[str, dict[str, float]]:
    """Dạng D (So sánh): Đối chiếu RNN, GRU và LSTM trên bài toán nhớ xa T=30 (Adding Problem)."""
    rng = np.random.default_rng(42)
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

    res: dict[str, dict[str, float]] = {}
    for cell in ("rnn", "gru", "lstm"):
        torch.manual_seed(42)
        if cell == "rnn":
            seq: nn.Module = nn.RNN(2, 28, batch_first=True)
        elif cell == "gru":
            seq = nn.GRU(2, 28, batch_first=True)
        else:
            seq = nn.LSTM(2, 28, batch_first=True)
        if cell in ("gru", "lstm"):
            for name, p in seq.named_parameters():
                if "bias" in name:
                    with torch.no_grad():
                        p[28:56].fill_(1.5)
        head = nn.Linear(28, 1)
        params = list(seq.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=0.015)
        crit = nn.BCEWithLogitsLoss()

        for _ in range(50):
            seq.train()
            head.train()
            for xb, yb in loader:
                opt.zero_grad(set_to_none=True)
                out_tuple = seq(xb)
                h_n = out_tuple[1][0] if cell == "lstm" else out_tuple[1]
                crit(head(h_n[-1]), yb).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

        seq.eval()
        head.eval()
        with torch.no_grad():
            out_eval = seq(X_va)
            h_eval = out_eval[1][0] if cell == "lstm" else out_eval[1]
            acc = float(((torch.sigmoid(head(h_eval[-1])) >= 0.5).float() == y_va).float().mean().item())
        res[cell.upper()] = {"params": sum(p.numel() for p in params), "val_acc": round(acc, 4)}
    return res


if __name__ == "__main__":
    print("EX1:", analyze_lstm_gru_outputs())
    torch.manual_seed(42)
    gru_clf = SequenceGatedClassifier("gru", in_dim=6, hidden_dim=16, num_classes=4, num_layers=1, dropout=0.3)
    print("EX2:", {"out_shape": tuple(gru_clf(torch.randn(3, 10, 6)).shape), "params": sum(p.numel() for p in gru_clf.parameters())})
    torch.manual_seed(42)
    print("EX3:", fixed_lstm_forward_bugs(torch.randn(5, 7, 4)))
    print("EX4:", compare_rnn_lstm_gru_memory())
