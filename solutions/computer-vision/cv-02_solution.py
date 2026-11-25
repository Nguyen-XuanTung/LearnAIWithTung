"""Lời giải bài tập CV-02: Chuyển đổi RGB sang HSV (OpenCV uint8) và biến đổi Affine song tuyến tính."""

from __future__ import annotations

import numpy as np


def rgb_to_hsv_uint8(rgb: np.ndarray) -> np.ndarray:
    """Chuyển ảnh RGB uint8 (H, W, 3) sang HSV uint8 theo thang OpenCV (H in [0,179], S,V in [0,255])."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Ảnh đầu vào phải có kích thước 3 chiều (H, W, 3).")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Chiều cao và chiều rộng ảnh phải lớn hơn 0.")
    if arr.dtype != np.uint8:
        raise ValueError("Ảnh RGB đầu vào phải có kiểu dữ liệu np.uint8.")

    rgb_f = arr.astype(np.float64) / 255.0
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]

    c_max = np.max(rgb_f, axis=-1)
    c_min = np.min(rgb_f, axis=-1)
    delta = c_max - c_min

    hue_deg = np.zeros_like(c_max)
    nz = delta > 0.0
    mask_r = nz & (c_max == r)
    mask_g = nz & (c_max == g) & ~mask_r
    mask_b = nz & ~mask_r & ~mask_g

    hue_deg[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0)
    hue_deg[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0)
    hue_deg[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0)
    hue_deg = np.where(hue_deg < 0.0, hue_deg + 360.0, hue_deg)

    sat = np.divide(delta, c_max, out=np.zeros_like(c_max), where=c_max > 0.0)
    val = c_max

    h_u8 = (np.round(hue_deg / 2.0).astype(np.int32) % 180).astype(np.uint8)
    s_u8 = np.clip(np.round(sat * 255.0), 0, 255).astype(np.uint8)
    v_u8 = np.clip(np.round(val * 255.0), 0, 255).astype(np.uint8)
    return np.stack([h_u8, s_u8, v_u8], axis=-1)


def warp_affine_bilinear(
    img: np.ndarray,
    M: np.ndarray,
    out_hw: tuple[int, int],
) -> np.ndarray:
    """Áp dụng ma trận Affine 2x3 bằng ánh xạ ngược và nội suy song tuyến tính với biên bằng 0."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim not in {2, 3}:
        raise ValueError("Ảnh đầu vào phải có dạng (H, W) hoặc (H, W, C).")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Ảnh đầu vào không được rỗng.")

    m_mat = np.asarray(M, dtype=np.float64)
    if m_mat.shape != (2, 3):
        raise ValueError("Ma trận Affine M phải có kích thước (2, 3).")

    h_out, w_out = out_hw
    if h_out <= 0 or w_out <= 0:
        raise ValueError("Kích thước đầu ra out_hw phải có H_out > 0 và W_out > 0.")

    m_full = np.vstack([m_mat, [0.0, 0.0, 1.0]])
    if abs(float(np.linalg.det(m_full))) < 1e-12:
        raise ValueError("Ma trận Affine M bị suy biến, không thể tính ánh xạ ngược.")
    m_inv = np.linalg.inv(m_full)

    h_in, w_in = arr.shape[:2]
    ys, xs = np.meshgrid(
        np.arange(h_out, dtype=np.float64),
        np.arange(w_out, dtype=np.float64),
        indexing="ij",
    )
    src_x = m_inv[0, 0] * xs + m_inv[0, 1] * ys + m_inv[0, 2]
    src_y = m_inv[1, 0] * xs + m_inv[1, 1] * ys + m_inv[1, 2]

    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    ax = src_x - x0
    ay = src_y - y0
    if arr.ndim == 3:
        ax = ax[..., None]
        ay = ay[..., None]

    def _sample(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        valid = (px >= 0) & (px < w_in) & (py >= 0) & (py < h_in)
        cx = np.clip(px, 0, w_in - 1)
        cy = np.clip(py, 0, h_in - 1)
        vals = arr[cy, cx]
        if arr.ndim == 3:
            return np.where(valid[..., None], vals, 0.0)
        return np.where(valid, vals, 0.0)

    out = (
        (1.0 - ax) * (1.0 - ay) * _sample(x0, y0)
        + ax * (1.0 - ay) * _sample(x1, y0)
        + (1.0 - ax) * ay * _sample(x0, y1)
        + ax * ay * _sample(x1, y1)
    )
    return out.astype(np.float32)


if __name__ == "__main__":
    rgb_sample = np.array([[[204, 102, 51]]], dtype=np.uint8)
    hsv_sample = rgb_to_hsv_uint8(rgb_sample)
    print("hsv_pixel:", hsv_sample[0, 0].tolist())

    grid_5x5 = (np.arange(1, 26, dtype=np.float32).reshape(5, 5)) * 10.0
    m_shift = np.array([[1.0, 0.0, 0.75], [0.0, 1.0, -0.5]], dtype=np.float64)
    warped = warp_affine_bilinear(grid_5x5, m_shift, (5, 5))
    print("warped_shape:", warped.shape)
    print("warped_2_2:", round(float(warped[2, 2]), 2))
    print("warped_row2:", [round(float(v), 2) for v in warped[2]])
