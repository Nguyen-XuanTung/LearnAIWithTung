"""DL-16: Mạng hồi quy (RNN) và thuật toán lan truyền ngược qua thời gian (BPTT)."""

from __future__ import annotations

import math
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU.

    Lưu ý: PyTorch không đảm bảo tính tái lập tuyệt đối 100% giữa các phiên bản
    hoặc khi thay đổi backend phần cứng (CPU so với GPU).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: rnn_scratch_and_bptt | Cài đặt RNN forward và BPTT từ đầu bằng NumPy ===
def rnn_forward_numpy(
    X: np.ndarray,
    W_xh: np.ndarray,
    W_hh: np.ndarray,
    b_h: np.ndarray,
    W_hq: np.ndarray,
    b_q: np.ndarray,
    h_0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Lan truyền xuôi RNN với kích hoạt tanh cho tensor chuỗi (N, T, d_in).

    Quy ước nhân ma trận theo hàng (row-vector batching):
        h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)
        y_hat_t = h_t @ W_hq + b_q
    """
    x_arr = np.asarray(X, dtype=np.float64)
    w_xh = np.asarray(W_xh, dtype=np.float64)
    w_hh = np.asarray(W_hh, dtype=np.float64)
    bh_arr = np.asarray(b_h, dtype=np.float64)
    w_hq = np.asarray(W_hq, dtype=np.float64)
    bq_arr = np.asarray(b_q, dtype=np.float64)

    if x_arr.ndim != 3:
        raise ValueError("X phải là tensor 3 chiều dạng (N, T, d_in).")
    n_batch, seq_len, d_in = x_arr.shape
    if n_batch <= 0 or seq_len <= 0 or d_in <= 0:
        raise ValueError("Các chiều N, T, d_in của X phải lớn hơn 0.")

    if w_xh.ndim != 2 or w_xh.shape[0] != d_in:
        raise ValueError(f"W_xh phải có dạng ({d_in}, d_h).")
    d_h = w_xh.shape[1]
    if w_hh.shape != (d_h, d_h):
        raise ValueError(f"W_hh phải có dạng ({d_h}, {d_h}).")
    if bh_arr.shape != (d_h,):
        raise ValueError(f"b_h phải có dạng ({d_h},).")
    if w_hq.ndim != 2 or w_hq.shape[0] != d_h:
        raise ValueError(f"W_hq phải có dạng ({d_h}, d_out).")
    d_out = w_hq.shape[1]
    if bq_arr.shape != (d_out,):
        raise ValueError(f"b_q phải có dạng ({d_out},).")

    if h_0 is None:
        h_prev = np.zeros((n_batch, d_h), dtype=np.float64)
    else:
        h_prev = np.asarray(h_0, dtype=np.float64)
        if h_prev.shape != (n_batch, d_h):
            raise ValueError(f"h_0 phải có dạng ({n_batch}, {d_h}).")

    h_init = h_prev.copy()
    h_states = np.zeros((n_batch, seq_len, d_h), dtype=np.float64)
    y_hat = np.zeros((n_batch, seq_len, d_out), dtype=np.float64)

    for t in range(seq_len):
        z_t = x_arr[:, t, :] @ w_xh + h_prev @ w_hh + bh_arr
        h_t = np.tanh(z_t)
        y_t = h_t @ w_hq + bq_arr
        h_states[:, t, :] = h_t
        y_hat[:, t, :] = y_t
        h_prev = h_t

    cache = {
        "X": x_arr,
        "H": h_states,
        "h_init": h_init,
        "W_xh": w_xh,
        "W_hh": w_hh,
        "W_hq": w_hq,
    }
    return h_states, y_hat, cache


def rnn_bptt_mse_numpy(
    X: np.ndarray,
    Y: np.ndarray,
    W_xh: np.ndarray,
    W_hh: np.ndarray,
    b_h: np.ndarray,
    W_hq: np.ndarray,
    b_q: np.ndarray,
    h_0: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Tính hàm mất mát MSE theo chuỗi và toàn bộ gradient bằng BPTT.

    Hàm mất mát: L = (1 / N) * sum_{n, t} 0.5 * ||y_hat_{n, t} - y_{n, t}||_2^2.
    """
    y_arr = np.asarray(Y, dtype=np.float64)
    h_states, y_hat, cache = rnn_forward_numpy(X, W_xh, W_hh, b_h, W_hq, b_q, h_0=h_0)
    if y_arr.shape != y_hat.shape:
        raise ValueError(f"Y phải có dạng {y_hat.shape}, nhận được {y_arr.shape}.")

    n_batch, seq_len, d_out = y_hat.shape
    x_arr = cache["X"]
    w_xh = cache["W_xh"]
    w_hh = cache["W_hh"]
    w_hq = cache["W_hq"]
    h_init = cache["h_init"]

    loss = float(0.5 * np.sum((y_hat - y_arr) ** 2) / n_batch)

    d_w_xh = np.zeros_like(w_xh)
    d_w_hh = np.zeros_like(w_hh)
    d_b_h = np.zeros(w_hh.shape[0], dtype=np.float64)
    d_w_hq = np.zeros_like(w_hq)
    d_b_q = np.zeros(d_out, dtype=np.float64)

    # Gradient truyền từ bước tương lai t+1 về bước hiện tại t
    dh_next = np.zeros((n_batch, w_hh.shape[0]), dtype=np.float64)

    for t in range(seq_len - 1, -1, -1):
        dy_t = (y_hat[:, t, :] - y_arr[:, t, :]) / n_batch
        h_t = h_states[:, t, :]
        h_prev = h_init if t == 0 else h_states[:, t - 1, :]

        d_w_hq += h_t.T @ dy_t
        d_b_q += np.sum(dy_t, axis=0)

        # Tổng hợp gradient từ đầu ra tại bước t và gradient hồi tiếp từ bước t+1
        dh_t = dy_t @ w_hq.T + dh_next
        dz_t = dh_t * (1.0 - h_t ** 2)

        d_w_xh += x_arr[:, t, :].T @ dz_t
        d_w_hh += h_prev.T @ dz_t
        d_b_h += np.sum(dz_t, axis=0)
        dh_next = dz_t @ w_hh.T

    grads = {
        "dW_xh": d_w_xh,
        "dW_hh": d_w_hh,
        "db_h": d_b_h,
        "dW_hq": d_w_hq,
        "db_q": d_b_q,
        "dh_0": dh_next,
    }
    return loss, h_states, y_hat, grads


def verify_hand_and_pytorch_bptt(rng: np.random.Generator) -> None:
    """Kiểm chứng ví dụ tính bằng tay và đối chiếu NumPy BPTT với PyTorch autograd."""
    print("=== 1. Ví dụ tính bằng tay (N=1, T=2, d_in=1, d_h=1, d_out=1) ===")
    x_hand = np.array([[[1.0], [2.0]]], dtype=np.float64)
    y_hand = np.array([[[0.5], [1.0]]], dtype=np.float64)
    w_xh = np.array([[0.5]], dtype=np.float64)
    w_hh = np.array([[0.5]], dtype=np.float64)
    b_h = np.array([0.0], dtype=np.float64)
    w_hq = np.array([[1.0]], dtype=np.float64)
    b_q = np.array([0.0], dtype=np.float64)

    loss_h, h_h, yhat_h, g_h = rnn_bptt_mse_numpy(x_hand, y_hand, w_xh, w_hh, b_h, w_hq, b_q)
    print(f"h_1 = {h_h[0, 0, 0]:.6f}, h_2 = {h_h[0, 1, 0]:.6f}")
    print(f"loss = {loss_h:.6f}")
    print(
        "dW_xh = {dW_xh:.6f}, dW_hh = {dW_hh:.6f}, dW_hq = {dW_hq:.6f}, db_h = {db_h:.6f}, db_q = {db_q:.6f}".format(
            dW_xh=g_h["dW_xh"][0, 0],
            dW_hh=g_h["dW_hh"][0, 0],
            dW_hq=g_h["dW_hq"][0, 0],
            db_h=g_h["db_h"][0],
            db_q=g_h["db_q"][0],
        )
    )

    # Đối chiếu trên tensor đa chiều (N=2, T=5, d_in=3, d_h=4, d_out=2) bằng float64
    n_b, t_len, d_in, d_h, d_out = 2, 5, 3, 4, 2
    x_np = rng.normal(0.0, 0.7, size=(n_b, t_len, d_in))
    y_np = rng.normal(0.0, 0.7, size=(n_b, t_len, d_out))
    w_xh_np = rng.normal(0.0, 0.4, size=(d_in, d_h))
    w_hh_np = rng.normal(0.0, 0.4, size=(d_h, d_h))
    b_h_np = rng.normal(0.0, 0.2, size=(d_h,))
    w_hq_np = rng.normal(0.0, 0.4, size=(d_h, d_out))
    b_q_np = rng.normal(0.0, 0.2, size=(d_out,))
    h0_np = rng.normal(0.0, 0.2, size=(n_b, d_h))

    loss_np, h_np, yhat_np, grads_np = rnn_bptt_mse_numpy(
        x_np, y_np, w_xh_np, w_hh_np, b_h_np, w_hq_np, b_q_np, h_0=h0_np
    )

    rnn_pt = nn.RNN(d_in, d_h, nonlinearity="tanh", batch_first=True, dtype=torch.float64)
    head_pt = nn.Linear(d_h, d_out, dtype=torch.float64)
    with torch.no_grad():
        # PyTorch nn.RNN lưu trọng số dạng (d_h, d_in) và (d_h, d_h), tức chuyển vị của quy ước hàng
        rnn_pt.weight_ih_l0.copy_(torch.from_numpy(w_xh_np.T))
        rnn_pt.weight_hh_l0.copy_(torch.from_numpy(w_hh_np.T))
        rnn_pt.bias_ih_l0.copy_(torch.from_numpy(b_h_np))
        rnn_pt.bias_hh_l0.zero_()
        head_pt.weight.copy_(torch.from_numpy(w_hq_np.T))
        head_pt.bias.copy_(torch.from_numpy(b_q_np))

    x_pt = torch.from_numpy(x_np)
    y_pt = torch.from_numpy(y_np)
    h0_pt = torch.from_numpy(h0_np).unsqueeze(0)  # (num_layers=1, N, d_h)

    h_pt, _ = rnn_pt(x_pt, h0_pt)
    yhat_pt = head_pt(h_pt)
    loss_pt = 0.5 * torch.sum((yhat_pt - y_pt) ** 2) / n_b
    loss_pt.backward()

    print("=== 2. Đối chiếu NumPy BPTT với PyTorch nn.RNN + autograd (N=2, T=5, d_in=3, d_h=4) ===")
    print(f"max_diff_H     : {np.max(np.abs(h_np - h_pt.detach().numpy())):.2e}")
    print(f"max_diff_Y_hat : {np.max(np.abs(yhat_np - yhat_pt.detach().numpy())):.2e}")
    print(f"max_diff_dW_xh : {np.max(np.abs(grads_np['dW_xh'] - rnn_pt.weight_ih_l0.grad.numpy().T)):.2e}")
    print(f"max_diff_dW_hh : {np.max(np.abs(grads_np['dW_hh'] - rnn_pt.weight_hh_l0.grad.numpy().T)):.2e}")
    print(f"max_diff_db_h  : {np.max(np.abs(grads_np['db_h'] - rnn_pt.bias_ih_l0.grad.numpy())):.2e}")
    print(f"max_diff_dW_hq : {np.max(np.abs(grads_np['dW_hq'] - head_pt.weight.grad.numpy().T)):.2e}")
    print(f"max_diff_db_q  : {np.max(np.abs(grads_np['db_q'] - head_pt.bias.grad.numpy())):.2e}")
    print(f"loss_diff      : {abs(loss_np - float(loss_pt.item())):.2e}")


# === SNIPPET: bptt_vanishing_exploding | Phân tích triệt tiêu, bùng nổ gradient và cắt gradient ===
def measure_hidden_jacobian_norms(rho: float, seq_len: int = 30, d_h: int = 4) -> list[tuple[int, float]]:
    """Đo chuẩn L2 của Jacobian dh_T / dh_t khi bán kính phổ của W_hh bằng rho."""
    # Dùng ma trận trực giao nhân với rho để mọi giá trị kỳ dị đều bằng rho
    q_mat, _ = np.linalg.qr(np.random.default_rng(SEED).normal(size=(d_h, d_h)))
    w_hh = torch.tensor(rho * q_mat, dtype=torch.float64)

    # Xuất phát tại h_0 = 0 (không cần x_seq giả) để tanh'(0) = 1, cô lập tác động của tích W_hh^(T-t)
    h_list: list[torch.Tensor] = []
    h_curr = torch.zeros((1, d_h), dtype=torch.float64, requires_grad=True)
    h_list.append(h_curr)

    for _ in range(seq_len):
        h_curr = torch.tanh(h_curr @ w_hh)
        h_curr.retain_grad()
        h_list.append(h_curr)

    # Chiếu theo vector đơn vị u (||u||_2 = 1) để tránh phóng đại chuẩn thêm sqrt(d_h) = 2x
    u = torch.ones_like(h_list[-1]) / math.sqrt(d_h)
    target_scalar = (h_list[-1] * u).sum()
    target_scalar.backward()

    checkpoints = [0, 5, 10, 15, 20, 25, 29]
    return [(t, float(h_list[t].grad.norm().item())) for t in checkpoints]


def demonstrate_clipping_and_tbptt() -> None:
    """Minh họa cắt chuẩn gradient và Truncated BPTT trên chuỗi dài."""
    print("\n=== 3. Triệt tiêu và bùng nổ gradient qua 30 bước thời gian ===")
    vanishing = measure_hidden_jacobian_norms(rho=0.75, seq_len=30)
    exploding = measure_hidden_jacobian_norms(rho=1.35, seq_len=30)
    print("rho=0.75 (vanishing):", [(t, round(val, 6)) for t, val in vanishing])
    print("rho=1.35 (exploding):", [(t, round(val, 2)) for t, val in exploding])

    # Minh họa gradient norm clipping với ma trận W_hh có bán kính phổ lớn
    torch.manual_seed(SEED)
    rnn = nn.RNN(input_size=2, hidden_size=8, batch_first=True)
    with torch.no_grad():
        q_mat, _ = np.linalg.qr(np.random.default_rng(SEED).normal(size=(8, 8)))
        rnn.weight_hh_l0.copy_(torch.tensor(1.45 * q_mat, dtype=torch.float32))
    x_demo = torch.randn(4, 25, 2) * 0.05
    out_full, _ = rnn(x_demo)
    loss_full = (out_full[:, -1, :] ** 2).sum()
    loss_full.backward()

    raw_norm = float(nn.utils.clip_grad_norm_(rnn.parameters(), max_norm=1.0).item())
    clipped_norm = float(
        torch.sqrt(sum(p.grad.detach().pow(2).sum() for p in rnn.parameters() if p.grad is not None)).item()
    )
    print(f"Gradient clipping (max_norm=1.0): trước cắt={raw_norm:.4f} -> sau cắt={clipped_norm:.4f}")

    # Minh họa Truncated BPTT (ngắt đồ thị sau mỗi k=5 bước nên loss cuối chỉ truyền ngược qua chunk cuối 5 bước)
    rnn.zero_grad()
    h_state = torch.zeros(1, 4, 8)
    chunk_size = 5
    for start in range(0, 25, chunk_size):
        h_state = h_state.detach()  # Chặn gradient truyền ngược qua ranh giới chunk trước
        _, h_state = rnn(x_demo[:, start : start + chunk_size, :], h_state)
    loss_tbptt = (h_state.squeeze(0) ** 2).sum()
    loss_tbptt.backward()
    tbptt_norm = float(
        torch.sqrt(sum(p.grad.detach().pow(2).sum() for p in rnn.parameters() if p.grad is not None)).item()
    )
    print(f"Truncated BPTT (k={chunk_size} bước cuối): grad_norm={tbptt_norm:.4f} (chỉ truyền ngược qua {chunk_size} bước cuối)")


# === SNIPPET: rnn_sequence_classification | Huấn luyện RNN phân loại chuỗi thời gian ===
def make_temporal_order_dataset(
    n_samples: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Tạo bài toán nhận diện thứ tự hai xung sự kiện trong chuỗi độ dài seq_len.

    Kênh 0 chứa xung A (+1.6), kênh 1 chứa xung B (+1.6) kéo dài 2 bước:
    - Lớp 0: xung A xuất hiện trước xung B.
    - Lớp 1: xung B xuất hiện trước xung A.
    - Lớp 2: chỉ có hai xung A xuất hiện liên tiếp (không có xung B).
    Vị trí xuất hiện dịch chuyển ngẫu nhiên nên trung bình cộng theo thời gian không phân biệt được lớp 0 và lớp 1.
    """
    x_data = rng.normal(0.0, 0.18, size=(n_samples, seq_len, 2)).astype(np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        cls = i % 3
        labels[i] = cls
        t1 = int(rng.integers(1, max(2, seq_len // 3)))
        t2 = int(rng.integers(max(t1 + 3, seq_len // 2), seq_len - 2))
        if cls == 0:
            x_data[i, t1 : t1 + 2, 0] += 1.6
            x_data[i, t2 : t2 + 2, 1] += 1.6
        elif cls == 1:
            x_data[i, t1 : t1 + 2, 1] += 1.6
            x_data[i, t2 : t2 + 2, 0] += 1.6
        else:
            x_data[i, t1 : t1 + 2, 0] += 1.6
            x_data[i, t2 : t2 + 2, 0] += 1.6
    return x_data, labels


class SequenceClassifierRNN(nn.Module):
    """Mạng RNN một tầng phân loại chuỗi dựa trên trạng thái ẩn cuối cùng h_T."""

    def __init__(self, input_size: int = 2, hidden_size: int = 32, num_classes: int = 3) -> None:
        super().__init__()
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x có dạng (N, T, d_in); h_last có dạng (1, N, d_h)
        _, h_last = self.rnn(x)
        return self.classifier(h_last.squeeze(0))


class TemporalPoolMLP(nn.Module):
    """Mô hình baseline lấy trung bình theo trục thời gian rồi đưa qua MLP (mất thông tin thứ tự)."""

    def __init__(self, input_size: int = 2, hidden_size: int = 32, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=1)  # (N, T, d_in) -> (N, d_in)
        return self.net(pooled)


def train_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 35,
    lr: float = 4e-3,
    clip_norm: float | None = 1.0,
) -> tuple[float, float]:
    """Huấn luyện mô hình với train()/eval(), torch.no_grad() và gradient clipping."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if clip_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(x_val)
        val_loss = float(criterion(val_logits, y_val).item())
        val_acc = float((val_logits.argmax(dim=1) == y_val).float().mean().item())
    return val_loss, val_acc


def run_sequence_experiments(rng: np.random.Generator) -> None:
    """So sánh RNN với TemporalPoolMLP và khảo sát suy giảm khi chuỗi kéo dài."""
    print("\n=== 4. Huấn luyện RNN phân loại thứ tự chuỗi trên CPU ===")
    for seq_len in (16, 48):
        x_np, y_np = make_temporal_order_dataset(n_samples=450, seq_len=seq_len, rng=rng)
        x_tr, x_va, y_tr, y_va = train_test_split(
            x_np, y_np, test_size=0.2, random_state=SEED, stratify=y_np
        )
        train_ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr))
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        x_va_t = torch.from_numpy(x_va)
        y_va_t = torch.from_numpy(y_va)

        torch.manual_seed(SEED)
        rnn_model = SequenceClassifierRNN(input_size=2, hidden_size=32, num_classes=3)
        rnn_loss, rnn_acc = train_and_evaluate(rnn_model, train_loader, x_va_t, y_va_t, epochs=35)

        if seq_len == 16:
            torch.manual_seed(SEED)
            mlp_model = TemporalPoolMLP(input_size=2, hidden_size=32, num_classes=3)
            mlp_loss, mlp_acc = train_and_evaluate(
                mlp_model, train_loader, x_va_t, y_va_t, epochs=35, clip_norm=None
            )
            rnn_params = sum(p.numel() for p in rnn_model.parameters())
            mlp_params = sum(p.numel() for p in mlp_model.parameters())
            print(f"T={seq_len} | SequenceClassifierRNN ({rnn_params} params): val_loss={rnn_loss:.4f}, val_acc={rnn_acc:.4f}")
            print(f"T={seq_len} | TemporalPoolMLP       ({mlp_params} params): val_loss={mlp_loss:.4f}, val_acc={mlp_acc:.4f}")
        else:
            print(f"T={seq_len} | SequenceClassifierRNN (chuỗi dài): val_loss={rnn_loss:.4f}, val_acc={rnn_acc:.4f}")


def main() -> None:
    rng = set_seed(SEED)
    verify_hand_and_pytorch_bptt(rng)
    demonstrate_clipping_and_tbptt()
    run_sequence_experiments(rng)


if __name__ == "__main__":
    main()
