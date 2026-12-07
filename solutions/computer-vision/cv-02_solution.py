"""Lời giải bài tập CV-02: Chuyển đổi RGB sang HSV (OpenCV uint8) và biến đổi Affine song tuyến tính."""

from __future__ import annotations

import cv2
import numpy as np
import torch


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


def compare_rgb_vs_hsv_orange_recall(
    scene_bgr: np.ndarray, gt_mask: np.ndarray
) -> dict[str, float]:
    """So sánh recall phân vùng màu cam trên RGB vs HSV dưới ánh sáng thay đổi."""
    arr = np.asarray(scene_bgr)
    gt = np.asarray(gt_mask) > 0
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("scene_bgr phải có shape (H, W, 3) kiểu uint8.")
    if gt.shape != arr.shape[:2] or int(gt.sum()) == 0:
        raise ValueError("gt_mask phải có shape (H, W) khớp ảnh và chứa ít nhất 1 pixel foreground.")
    scene_rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    rgb_mask = (scene_rgb[..., 0] > 180) & (scene_rgb[..., 1] < 140)
    scene_hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)
    hsv_mask = (
        (scene_hsv[..., 0] >= 5)
        & (scene_hsv[..., 0] <= 18)
        & (scene_hsv[..., 1] >= 120)
        & (scene_hsv[..., 2] >= 40)
    )
    total_gt = float(gt.sum())
    return {
        "rgb_recall": round(float(np.sum(rgb_mask & gt)) / total_gt, 4),
        "hsv_recall": round(float(np.sum(hsv_mask & gt)) / total_gt, 4),
    }


def fixed_bgr_affine_to_nchw(
    img_bgr: np.ndarray,
    angle_deg: float,
    target_wh: tuple[int, int],
) -> dict[str, object]:
    """Xoay, resize đúng chuẩn (W, H), đổi BGR2RGB và đóng gói tensor NCHW bằng permute."""
    arr = np.asarray(img_bgr)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("img_bgr phải có shape (H, W, 3) kiểu uint8.")
    w_out, h_out = target_wh
    if w_out <= 0 or h_out <= 0:
        raise ValueError("target_wh phải có chiều rộng và chiều cao dương.")
    h_in, w_in = arr.shape[:2]
    mat = cv2.getRotationMatrix2D((w_in / 2.0, h_in / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(arr, mat, (w_in, h_in), flags=cv2.INTER_LINEAR)
    resized = cv2.resize(rotated, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).contiguous()
    return {
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "mean": round(float(tensor.mean()), 4),
    }


if __name__ == "__main__":
    scene_rgb = np.zeros((32, 64, 3), dtype=np.uint8)
    scene_rgb[:, :] = [40, 140, 60]
    scene_rgb[6:26, 6:26] = [230, 115, 55]
    scene_rgb[6:26, 38:58] = [100, 50, 24]
    scene_bgr = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2BGR)
    gt = np.zeros((32, 64), dtype=bool)
    gt[6:26, 6:26] = True
    gt[6:26, 38:58] = True
    print("ex2:", compare_rgb_vs_hsv_orange_recall(scene_bgr, gt))

    sample_bgr = np.zeros((24, 32, 3), dtype=np.uint8)
    sample_bgr[4:20, 8:24] = [30, 90, 210]
    print("ex3:", fixed_bgr_affine_to_nchw(sample_bgr, angle_deg=15.0, target_wh=(16, 12)))
