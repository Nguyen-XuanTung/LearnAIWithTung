"""Lời giải bài tập DL-14: Cài đặt Conv2D đa kênh và MaxPool2D bằng NumPy."""

from __future__ import annotations

import numpy as np


def _compute_out_dim(size_in: int, kernel_size: int, padding: int, stride: int) -> int:
    """Tính kích thước đầu ra 1 chiều và kiểm tra tính hợp lệ."""
    if size_in <= 0 or kernel_size <= 0 or stride <= 0 or padding < 0:
        raise ValueError("size_in, kernel_size, stride phải > 0 và padding phải >= 0.")
    out_dim = (size_in + 2 * padding - kernel_size) // stride + 1
    if out_dim <= 0:
        raise ValueError("Kích thước đầu ra <= 0; hãy kiểm tra lại kernel_size, stride, padding.")
    return out_dim


def conv2d_nchw(
    X: np.ndarray,
    W: np.ndarray,
    b: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Cài đặt tích chập 2D đa kênh trên tensor (N, C_in, H, W_in) bằng NumPy."""
    x_arr = np.asarray(X, dtype=np.float64)
    w_arr = np.asarray(W, dtype=np.float64)

    if x_arr.ndim != 4 or w_arr.ndim != 4:
        raise ValueError("X phải có 4 chiều (N, C_in, H, W_in) và W phải có 4 chiều (C_out, C_in, K_h, K_w).")

    n_batch, c_in, h_in, w_in = x_arr.shape
    c_out, w_c_in, k_h, k_w = w_arr.shape
    if n_batch == 0 or c_in == 0 or c_out == 0:
        raise ValueError("Số lượng mẫu và số kênh phải lớn hơn 0.")
    if c_in != w_c_in:
        raise ValueError("Số kênh đầu vào của X và W phải khớp nhau.")
    if stride <= 0 or padding < 0:
        raise ValueError("stride phải >= 1 và padding phải >= 0.")

    b_arr: np.ndarray | None = None
    if b is not None:
        b_arr = np.asarray(b, dtype=np.float64)
        if b_arr.shape != (c_out,):
            raise ValueError(f"bias b phải có dạng ({c_out},).")

    h_out = _compute_out_dim(h_in, k_h, padding, stride)
    w_out = _compute_out_dim(w_in, k_w, padding, stride)

    if padding > 0:
        x_padded = np.pad(
            x_arr,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
            constant_values=0.0,
        )
    else:
        x_padded = x_arr

    out = np.zeros((n_batch, c_out, h_out, w_out), dtype=np.float64)
    for oh in range(h_out):
        hs = oh * stride
        for ow in range(w_out):
            ws = ow * stride
            patch = x_padded[:, :, hs : hs + k_h, ws : ws + k_w]
            out[:, :, oh, ow] = np.einsum("nchw,ochw->no", patch, w_arr)

    if b_arr is not None:
        out += b_arr.reshape(1, c_out, 1, 1)
    return out


def maxpool2d_nchw(
    X: np.ndarray,
    kernel_size: int = 2,
    stride: int = 2,
    padding: int = 0,
) -> np.ndarray:
    """Cài đặt Max Pooling 2D độc lập theo kênh cho tensor (N, C, H, W) bằng NumPy."""
    x_arr = np.asarray(X, dtype=np.float64)
    if x_arr.ndim != 4 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValueError("X phải là tensor 4 chiều khác rỗng (N, C, H, W).")

    n_batch, channels, h_in, w_in = x_arr.shape
    h_out = _compute_out_dim(h_in, kernel_size, padding, stride)
    w_out = _compute_out_dim(w_in, kernel_size, padding, stride)

    if padding > 0:
        x_padded = np.pad(
            x_arr,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
            constant_values=-np.inf,
        )
    else:
        x_padded = x_arr

    out = np.zeros((n_batch, channels, h_out, w_out), dtype=np.float64)
    for oh in range(h_out):
        hs = oh * stride
        for ow in range(w_out):
            ws = ow * stride
            window = x_padded[:, :, hs : hs + kernel_size, ws : ws + kernel_size]
            out[:, :, oh, ow] = np.max(window, axis=(2, 3))
    return out


if __name__ == "__main__":
    x_sample = np.array(
        [[[[1.0, 2.0, 0.0, 3.0], [4.0, 1.0, 2.0, 1.0], [0.0, 3.0, 1.0, 2.0], [2.0, 1.0, 0.0, 1.0]]]]
    )
    w_sample = np.array([[[[1.0, 0.0], [-1.0, 2.0]]]])
    b_sample = np.array([1.0])

    c_out = conv2d_nchw(x_sample, w_sample, b=b_sample, stride=1, padding=0)
    p_out = maxpool2d_nchw(c_out, kernel_size=2, stride=1, padding=0)
    print("conv_shape:", c_out.shape)
    print("conv_row0:", c_out[0, 0, 0].astype(int).tolist())
    print("pool_shape:", p_out.shape)
    print("pool_vals:", p_out[0, 0].astype(int).tolist())
