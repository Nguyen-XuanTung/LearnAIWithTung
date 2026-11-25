"""Lời giải bài tập DL-16: Cài đặt lan truyền xuôi RNN và BPTT bằng NumPy."""

from __future__ import annotations

import numpy as np


def rnn_forward_numpy(
    X: np.ndarray,
    W_xh: np.ndarray,
    W_hh: np.ndarray,
    b_h: np.ndarray,
    W_hq: np.ndarray,
    b_q: np.ndarray,
    h_0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Tính lan truyền xuôi của RNN một tầng với kích hoạt tanh cho tensor (N, T, d_in)."""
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
        raise ValueError("Các chiều N, T, d_in phải lớn hơn 0.")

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


def rnn_bptt_mse(
    X: np.ndarray,
    Y: np.ndarray,
    W_xh: np.ndarray,
    W_hh: np.ndarray,
    b_h: np.ndarray,
    W_hq: np.ndarray,
    b_q: np.ndarray,
    h_0: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Tính mất mát L = (1/N) * sum 0.5*||Y_hat - Y||^2 và gradient BPTT."""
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
    dh_next = np.zeros((n_batch, w_hh.shape[0]), dtype=np.float64)

    for t in range(seq_len - 1, -1, -1):
        dy_t = (y_hat[:, t, :] - y_arr[:, t, :]) / n_batch
        h_t = h_states[:, t, :]
        h_prev = h_init if t == 0 else h_states[:, t - 1, :]

        d_w_hq += h_t.T @ dy_t
        d_b_q += np.sum(dy_t, axis=0)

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


if __name__ == "__main__":
    x_sample = np.array([[[1.0], [2.0]]], dtype=np.float64)
    y_sample = np.array([[[0.5], [1.0]]], dtype=np.float64)
    w_xh_s = np.array([[0.5]], dtype=np.float64)
    w_hh_s = np.array([[0.5]], dtype=np.float64)
    b_h_s = np.array([0.0], dtype=np.float64)
    w_hq_s = np.array([[1.0]], dtype=np.float64)
    b_q_s = np.array([0.0], dtype=np.float64)

    loss_s, h_s, _, grads_s = rnn_bptt_mse(x_sample, y_sample, w_xh_s, w_hh_s, b_h_s, w_hq_s, b_q_s)
    print("H_shape:", h_s.shape)
    print("H_vals:", [round(float(v), 4) for v in h_s[0, :, 0]])
    print("loss:", round(loss_s, 6))
    print("dW_xh:", round(float(grads_s["dW_xh"][0, 0]), 6))
    print("dW_hh:", round(float(grads_s["dW_hh"][0, 0]), 6))
    print("dW_hq:", round(float(grads_s["dW_hq"][0, 0]), 6))
