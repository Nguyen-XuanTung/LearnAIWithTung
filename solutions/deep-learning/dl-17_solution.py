"""Lời giải bài tập DL-17: Cài đặt LSTM cell và lan truyền xuôi theo chuỗi bằng NumPy."""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Tính hàm Sigmoid ổn định số học."""
    z_clip = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def lstm_cell_forward(
    x_t: np.ndarray,
    h_prev: np.ndarray,
    c_prev: np.ndarray,
    W_x: np.ndarray,
    W_h: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính một bước thời gian LSTM cho batch (N, d_in) theo thứ tự cổng [i, f, g, o]."""
    x_arr = np.asarray(x_t, dtype=np.float64)
    h_arr = np.asarray(h_prev, dtype=np.float64)
    c_arr = np.asarray(c_prev, dtype=np.float64)
    wx_arr = np.asarray(W_x, dtype=np.float64)
    wh_arr = np.asarray(W_h, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)

    if x_arr.ndim != 2 or h_arr.ndim != 2 or c_arr.ndim != 2:
        raise ValueError("x_t, h_prev và c_prev phải là mảng 2 chiều.")
    if h_arr.shape != c_arr.shape or x_arr.shape[0] != h_arr.shape[0] or x_arr.shape[0] == 0:
        raise ValueError("Kích thước batch của x_t, h_prev, c_prev phải khớp nhau và khác 0.")

    _, d_in = x_arr.shape
    _, d_h = h_arr.shape
    if wx_arr.shape != (4 * d_h, d_in) or wh_arr.shape != (4 * d_h, d_h) or b_arr.shape != (4 * d_h,):
        raise ValueError("Kích thước W_x, W_h hoặc b không khớp với (4*d_h, d_in), (4*d_h, d_h), (4*d_h,).")

    gates = x_arr @ wx_arr.T + h_arr @ wh_arr.T + b_arr
    g_i, g_f, g_g, g_o = np.split(gates, 4, axis=1)

    i_t = _sigmoid(g_i)
    f_t = _sigmoid(g_f)
    c_tilde = np.tanh(g_g)
    o_t = _sigmoid(g_o)

    c_t = f_t * c_arr + i_t * c_tilde
    h_t = o_t * np.tanh(c_t)
    return h_t, c_t


def lstm_sequence_forward(
    X: np.ndarray,
    W_x: np.ndarray,
    W_h: np.ndarray,
    b: np.ndarray,
    h0: np.ndarray | None = None,
    c0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lan truyền xuôi LSTM cho chuỗi 3D (N, T, d_in) và trả về (H_seq, h_T, c_T)."""
    x_arr = np.asarray(X, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError("X phải là tensor 3 chiều dạng (N, T, d_in).")
    n_batch, seq_len, d_in = x_arr.shape
    if n_batch == 0 or seq_len == 0 or d_in == 0:
        raise ValueError("N, T và d_in phải lớn hơn 0.")

    wx_arr = np.asarray(W_x, dtype=np.float64)
    if wx_arr.ndim != 2 or wx_arr.shape[0] == 0 or wx_arr.shape[0] % 4 != 0 or wx_arr.shape[1] != d_in:
        raise ValueError("W_x phải có dạng (4*d_h, d_in).")
    d_h = wx_arr.shape[0] // 4

    h_t = np.zeros((n_batch, d_h), dtype=np.float64) if h0 is None else np.asarray(h0, dtype=np.float64)
    c_t = np.zeros((n_batch, d_h), dtype=np.float64) if c0 is None else np.asarray(c0, dtype=np.float64)

    h_seq = np.zeros((n_batch, seq_len, d_h), dtype=np.float64)
    for t in range(seq_len):
        h_t, c_t = lstm_cell_forward(x_arr[:, t, :], h_t, c_t, W_x, W_h, b)
        h_seq[:, t, :] = h_t
    return h_seq, h_t, c_t


if __name__ == "__main__":
    X_sample = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float64)
    W_x_sample = np.array(
        [
            [0.0, 0.0], [0.0, 0.0],
            [1.0, 0.0], [0.0, 1.0],
            [1.0, 0.5], [-0.5, 1.0],
            [0.0, 1.0], [1.0, 0.0],
        ],
        dtype=np.float64,
    )
    W_h_sample = np.zeros((8, 2), dtype=np.float64)
    b_sample = np.zeros(8, dtype=np.float64)

    H_seq, h_last, c_last = lstm_sequence_forward(X_sample, W_x_sample, W_h_sample, b_sample)
    print("H_seq_shape:", H_seq.shape)
    print("c_last:", np.round(c_last[0], 4).tolist())
    print("h_last:", np.round(h_last[0], 4).tolist())
