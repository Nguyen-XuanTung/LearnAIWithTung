"""DL-17: LSTM và GRU từ NumPy đến PyTorch."""

from __future__ import annotations

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU.

    Lưu ý: PyTorch không đảm bảo tính tái lập tuyệt đối 100% giữa các phiên bản
    hoặc khi chạy trên các backend phần cứng khác nhau (CPU so với GPU).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: lstm_gru_scratch | Cài đặt LSTM và GRU từ đầu bằng NumPy ===
def sigmoid_np(z: np.ndarray) -> np.ndarray:
    """Tính hàm Sigmoid ổn định số học cho mảng NumPy."""
    z_clip = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def lstm_step_numpy(
    x_t: np.ndarray,
    h_prev: np.ndarray,
    c_prev: np.ndarray,
    W_ih: np.ndarray,
    W_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Thực hiện một bước thời gian LSTM cho batch (N, d_in) theo thứ tự cổng [i, f, g, o] của PyTorch."""
    d_h = h_prev.shape[1]
    # Gộp 4 phép chiếu tuyến tính vào một phép nhân ma trận để tối ưu hóa tốc độ
    gates = x_t @ W_ih.T + b_ih + h_prev @ W_hh.T + b_hh
    g_i, g_f, g_g, g_o = np.split(gates, 4, axis=1)

    i_t = sigmoid_np(g_i)
    f_t = sigmoid_np(g_f)
    c_tilde = np.tanh(g_g)
    o_t = sigmoid_np(g_o)

    # Đường truyền cộng (additive highway) giúp gradient đi qua các bước mà không bị triệt tiêu nhanh
    c_t = f_t * c_prev + i_t * c_tilde
    h_t = o_t * np.tanh(c_t)
    cache = {"i": i_t, "f": f_t, "c_tilde": c_tilde, "o": o_t, "c": c_t, "h": h_t}
    if h_t.shape[1] != d_h:
        raise RuntimeError("Chiều ẩn h_t không nhất quán.")
    return h_t, c_t, cache


def lstm_forward_numpy(
    X: np.ndarray,
    W_ih: np.ndarray,
    W_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
    h0: np.ndarray | None = None,
    c0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lan truyền xuôi LSTM cho chuỗi batch-first (N, T, d_in)."""
    x_arr = np.asarray(X, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError("X phải là tensor 3 chiều dạng (N, T, d_in).")
    n_batch, seq_len, _ = x_arr.shape
    d_h = W_hh.shape[1]

    h_t = np.zeros((n_batch, d_h), dtype=np.float64) if h0 is None else np.asarray(h0, dtype=np.float64)
    c_t = np.zeros((n_batch, d_h), dtype=np.float64) if c0 is None else np.asarray(c0, dtype=np.float64)

    outputs = np.zeros((n_batch, seq_len, d_h), dtype=np.float64)
    for t in range(seq_len):
        h_t, c_t, _ = lstm_step_numpy(x_arr[:, t, :], h_t, c_t, W_ih, W_hh, b_ih, b_hh)
        outputs[:, t, :] = h_t
    return outputs, h_t, c_t


def gru_step_numpy(
    x_t: np.ndarray,
    h_prev: np.ndarray,
    W_ih: np.ndarray,
    W_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Thực hiện một bước thời gian GRU theo chuẩn nn.GRU của PyTorch với thứ tự cổng [r, z, n]."""
    gx = x_t @ W_ih.T + b_ih
    gh = h_prev @ W_hh.T + b_hh

    gx_r, gx_z, gx_n = np.split(gx, 3, axis=1)
    gh_r, gh_z, gh_n = np.split(gh, 3, axis=1)

    r_t = sigmoid_np(gx_r + gh_r)
    z_t = sigmoid_np(gx_z + gh_z)
    # PyTorch nhân cổng reset r_t sau phép chiếu tuyến tính (W_hn * h_{t-1} + b_hn)
    n_t = np.tanh(gx_n + r_t * gh_n)
    # Cổng cập nhật z_t nội suy lồi giữa trạng thái mới n_t và trạng thái cũ h_{t-1}
    h_t = (1.0 - z_t) * n_t + z_t * h_prev
    return h_t, {"r": r_t, "z": z_t, "n": n_t, "h": h_t}


def gru_forward_numpy(
    X: np.ndarray,
    W_ih: np.ndarray,
    W_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
    h0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lan truyền xuôi GRU cho chuỗi batch-first (N, T, d_in)."""
    x_arr = np.asarray(X, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError("X phải là tensor 3 chiều dạng (N, T, d_in).")
    n_batch, seq_len, _ = x_arr.shape
    d_h = W_hh.shape[1]

    h_t = np.zeros((n_batch, d_h), dtype=np.float64) if h0 is None else np.asarray(h0, dtype=np.float64)
    outputs = np.zeros((n_batch, seq_len, d_h), dtype=np.float64)
    for t in range(seq_len):
        h_t, _ = gru_step_numpy(x_arr[:, t, :], h_t, W_ih, W_hh, b_ih, b_hh)
        outputs[:, t, :] = h_t
    return outputs, h_t


def run_hand_and_pytorch_check(rng: np.random.Generator) -> None:
    """Chạy ví dụ tính tay nhỏ và đối chiếu NumPy với nn.LSTM, nn.GRU của PyTorch."""
    print("=== 1. Vi du tinh tay LSTM (d_in=2, d_h=2, N=1, T=2) ===")
    # Chọn trọng số đơn giản để sinh viên có thể kiểm chứng từng bước bằng tay
    X_hand = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float64)
    W_ih_hand = np.array(
        [
            [0.0, 0.0], [0.0, 0.0],   # i_t: logit = 0 -> sigmoid(0) = 0.5
            [1.0, 0.0], [0.0, 1.0],   # f_t
            [1.0, 0.5], [-0.5, 1.0],  # c_tilde
            [0.0, 1.0], [1.0, 0.0],   # o_t
        ],
        dtype=np.float64,
    )
    W_hh_hand = np.zeros((8, 2), dtype=np.float64)
    b_ih_hand = np.zeros(8, dtype=np.float64)
    b_hh_hand = np.zeros(8, dtype=np.float64)

    h_t = np.zeros((1, 2), dtype=np.float64)
    c_t = np.zeros((1, 2), dtype=np.float64)
    for t in range(2):
        h_t, c_t, cache = lstm_step_numpy(
            X_hand[:, t, :], h_t, c_t, W_ih_hand, W_hh_hand, b_ih_hand, b_hh_hand
        )
        print(
            f"t={t+1}: i={np.round(cache['i'][0], 4).tolist()}, "
            f"f={np.round(cache['f'][0], 4).tolist()}, "
            f"c_tilde={np.round(cache['c_tilde'][0], 4).tolist()}, "
            f"o={np.round(cache['o'][0], 4).tolist()}, "
            f"c={np.round(c_t[0], 4).tolist()}, "
            f"h={np.round(h_t[0], 4).tolist()}"
        )

    # Đối chiếu tensor ngẫu nhiên (N=2, T=5, d_in=4) -> d_h=3 giữa NumPy và PyTorch
    X_rand = rng.normal(size=(2, 5, 4)).astype(np.float64)
    x_torch = torch.tensor(X_rand, dtype=torch.float64)

    pt_lstm = nn.LSTM(input_size=4, hidden_size=3, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        out_pt_lstm, (hn_pt_lstm, cn_pt_lstm) = pt_lstm(x_torch)
        out_np_lstm, hn_np_lstm, cn_np_lstm = lstm_forward_numpy(
            X_rand,
            pt_lstm.weight_ih_l0.detach().numpy(),
            pt_lstm.weight_hh_l0.detach().numpy(),
            pt_lstm.bias_ih_l0.detach().numpy(),
            pt_lstm.bias_hh_l0.detach().numpy(),
        )
    diff_lstm = float(np.max(np.abs(out_np_lstm - out_pt_lstm.numpy())))
    diff_c = float(np.max(np.abs(cn_np_lstm - cn_pt_lstm[0].numpy())))

    pt_gru = nn.GRU(input_size=4, hidden_size=3, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        out_pt_gru, hn_pt_gru = pt_gru(x_torch)
        out_np_gru, hn_np_gru = gru_forward_numpy(
            X_rand,
            pt_gru.weight_ih_l0.detach().numpy(),
            pt_gru.weight_hh_l0.detach().numpy(),
            pt_gru.bias_ih_l0.detach().numpy(),
            pt_gru.bias_hh_l0.detach().numpy(),
        )
    diff_gru = float(np.max(np.abs(out_np_gru - out_pt_gru.numpy())))
    print(
        f"PyTorch parity (N=2, T=5, d_in=4, d_h=3): "
        f"LSTM max_diff={diff_lstm:.2e} (c_T diff={diff_c:.2e}) | GRU max_diff={diff_gru:.2e}"
    )


# === SNIPPET: gradient_flow_and_params | So sánh số tham số và dòng chảy gradient qua 40 bước ===
def measure_input_gradient_decay(model_kind: str, seq_len: int = 40, d_in: int = 8, d_h: int = 16) -> tuple[float, float, float]:
    """Đo chuẩn gradient của đầu ra bước cuối ||d(sum(h_T))/d(x_t)|| tại t=0 và t=T-1."""
    torch.manual_seed(SEED)
    if model_kind == "rnn":
        layer: nn.Module = nn.RNN(d_in, d_h, batch_first=True)
    elif model_kind == "gru":
        layer = nn.GRU(d_in, d_h, batch_first=True)
        # Khởi tạo bias cổng cập nhật z_t bằng 1.0 để so sánh công bằng với cổng quên LSTM
        with torch.no_grad():
            layer.bias_ih_l0[d_h : 2 * d_h].fill_(1.0)
    elif model_kind == "lstm":
        layer = nn.LSTM(d_in, d_h, batch_first=True)
        # Khởi tạo bias cổng quên bằng 1.0 giúp duy trì dòng thông tin qua chuỗi dài ngay từ đầu
        with torch.no_grad():
            layer.bias_ih_l0[d_h : 2 * d_h].fill_(1.0)
    else:
        raise ValueError("model_kind không hợp lệ.")

    x = torch.randn(4, seq_len, d_in, requires_grad=True)
    out, _ = layer(x)
    target_scalar = out[:, -1, :].sum()
    target_scalar.backward()

    grad_t0 = float(x.grad[:, 0, :].norm().item())
    grad_last = float(x.grad[:, -1, :].norm().item())
    ratio = grad_t0 / (grad_last + 1e-12)
    return grad_t0, grad_last, ratio


def inspect_params_and_gradients() -> None:
    """In bảng so sánh tham số (d_in=16, d_h=32) và tỷ lệ giữ gradient qua T=40 bước."""
    print("\n=== 2. So sánh tham số (d_in=16, d_h=32) và gradient flow (T=40) ===")
    d_in, d_h = 16, 32
    models = {
        "RNN": nn.RNN(d_in, d_h, batch_first=True),
        "GRU": nn.GRU(d_in, d_h, batch_first=True),
        "LSTM": nn.LSTM(d_in, d_h, batch_first=True),
    }
    base_params = sum(p.numel() for p in models["RNN"].parameters())
    for name, mod in models.items():
        n_params = sum(p.numel() for p in mod.parameters())
        print(f"{name:4s}: params={n_params:5d} ({n_params / base_params:.1f}x RNN)")

    for kind in ("rnn", "gru", "lstm"):
        g0, g_last, ratio = measure_input_gradient_decay(kind, seq_len=40)
        print(
            f"{kind.upper():4s} grad norm: t=0 -> {g0:.6e}, t=39 -> {g_last:.6e}, "
            f"ratio(t=0/t=39)={ratio:.6e}"
        )


# === SNIPPET: long_dependency_benchmark | Huấn luyện phân loại phụ thuộc dài (T=24) ===
class SequenceClassifier(nn.Module):
    """Bộ phân loại chuỗi dùng RNN, GRU hoặc LSTM và lấy trạng thái bước cuối."""

    def __init__(self, cell_type: str, d_in: int, d_h: int, num_classes: int = 2) -> None:
        super().__init__()
        self.cell_type = cell_type
        if cell_type == "rnn":
            self.seq = nn.RNN(d_in, d_h, batch_first=True)
        elif cell_type == "gru":
            self.seq = nn.GRU(d_in, d_h, batch_first=True)
            # Khởi tạo bias cổng cập nhật z_t = 1.0 giúp giữ trạng thái cũ qua nhiều bước đầu huấn luyện
            with torch.no_grad():
                self.seq.bias_ih_l0[d_h : 2 * d_h].fill_(1.0)
        elif cell_type == "lstm":
            self.seq = nn.LSTM(d_in, d_h, batch_first=True)
            # Khởi tạo bias cổng quên f_t = 1.0 hỗ trợ nhớ tín hiệu xa ngay từ những epoch đầu
            with torch.no_grad():
                self.seq.bias_ih_l0[d_h : 2 * d_h].fill_(1.0)
        else:
            raise ValueError(f"Không hỗ trợ cell_type={cell_type}.")
        self.head = nn.Linear(d_h, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Nhận chuỗi (N, T, d_in) và trả về raw logits (N, num_classes)."""
        out, _ = self.seq(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden)


def make_long_memory_dataset(
    rng: np.random.Generator, n_samples: int = 800, seq_len: int = 24, d_in: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tạo bài toán nhớ tín hiệu đầu chuỗi: nhãn là XOR dấu ở bước t=0, các bước sau là nhiễu."""
    X = rng.normal(0.0, 0.3, size=(n_samples, seq_len, d_in)).astype(np.float32)
    s0 = rng.choice([-1.2, 1.2], size=n_samples).astype(np.float32)
    s1 = rng.choice([-1.2, 1.2], size=n_samples).astype(np.float32)
    X[:, 0, 0] = s0
    X[:, 0, 1] = s1
    y = ((s0 * s1) > 0).astype(np.int64)
    return torch.from_numpy(X), torch.from_numpy(y)


def train_and_evaluate_cell(
    cell_type: str,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 20,
) -> tuple[float, float, int]:
    """Huấn luyện một kiến trúc hồi quy trên CPU và trả về (val_loss, val_acc, n_params)."""
    torch.manual_seed(SEED)
    model = SequenceClassifier(cell_type=cell_type, d_in=X_val.shape[2], d_h=16, num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            # Cắt gradient theo chuẩn L2 để tránh bùng nổ gradient trên chuỗi dài
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_loss = float(criterion(val_logits, y_val).item())
        val_acc = float((val_logits.argmax(dim=1) == y_val).float().mean().item())
    n_params = sum(p.numel() for p in model.parameters())
    return val_loss, val_acc, n_params


def run_benchmark(rng: np.random.Generator) -> None:
    """Chạy thí nghiệm so sánh RNN, GRU và LSTM trên bài toán phụ thuộc dài T=24."""
    print("\n=== 3. Thực nghiệm bài toán phụ thuộc dài (N=800, T=24, d_in=4) ===")
    X, y = make_long_memory_dataset(rng, n_samples=800, seq_len=24, d_in=4)
    X_train, y_train = X[:600], y[:600]
    X_val, y_val = X[600:], y[600:]
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True)

    for cell in ("rnn", "gru", "lstm"):
        val_loss, val_acc, n_params = train_and_evaluate_cell(cell, train_loader, X_val, y_val, epochs=20)
        print(f"{cell.upper():4s} | params={n_params:4d} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")


def main() -> None:
    t0 = time.perf_counter()
    rng = set_seed(SEED)
    run_hand_and_pytorch_check(rng)
    inspect_params_and_gradients()
    run_benchmark(rng)
    print(f"\nTổng thời gian chạy: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
