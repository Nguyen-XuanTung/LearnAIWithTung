"""Lời giải bài tập CV-04: Tính gradient Sobel và Non-Maximum Suppression bằng NumPy."""

from __future__ import annotations

import numpy as np


def sobel_gradient_magnitude(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính độ lớn gradient Sobel và góc hướng (radian) trên ảnh xám 2D (H, W)."""
    img = np.asarray(gray)
    if img.ndim != 2 or img.shape[0] < 3 or img.shape[1] < 3:
        raise ValueError("gray phải là mảng 2D (H, W) với H >= 3 và W >= 3.")

    img_f = img.astype(np.float64)
    padded = np.pad(img_f, ((1, 1), (1, 1)), mode="reflect")

    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
    ky = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float64)

    h, w = img_f.shape
    gx = np.zeros((h, w), dtype=np.float64)
    gy = np.zeros((h, w), dtype=np.float64)
    for dr in range(3):
        for dc in range(3):
            patch = padded[dr : dr + h, dc : dc + w]
            gx += kx[dr, dc] * patch
            gy += ky[dr, dc] * patch

    mag = np.hypot(gx, gy)
    angle_rad = np.arctan2(gy, gx)
    return mag, angle_rad


def non_max_suppression(mag: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
    """Làm mảnh biên bằng Non-Maximum Suppression theo 4 hướng lượng tử hóa (0, 45, 90, 135 độ)."""
    m = np.asarray(mag, dtype=np.float64)
    ang = np.asarray(angle_rad, dtype=np.float64)
    if m.ndim != 2 or m.shape != ang.shape or m.shape[0] < 3 or m.shape[1] < 3:
        raise ValueError("mag và angle_rad phải là mảng 2D cùng kích thước với H >= 3, W >= 3.")
    if np.any(m < 0.0):
        raise ValueError("Độ lớn gradient mag không được âm.")

    h, w = m.shape
    suppressed = np.zeros((h, w), dtype=np.float64)
    deg = np.degrees(ang) % 180.0

    for r in range(1, h - 1):
        for c in range(1, w - 1):
            a = deg[r, c]
            if (0.0 <= a < 22.5) or (157.5 <= a < 180.0):
                q, p = m[r, c + 1], m[r, c - 1]
            elif 22.5 <= a < 67.5:
                q, p = m[r + 1, c + 1], m[r - 1, c - 1]
            elif 67.5 <= a < 112.5:
                q, p = m[r + 1, c], m[r - 1, c]
            else:
                q, p = m[r + 1, c - 1], m[r - 1, c + 1]

            if m[r, c] >= q and m[r, c] >= p:
                suppressed[r, c] = m[r, c]
    return suppressed


if __name__ == "__main__":
    patch = np.array(
        [
            [20, 20, 120, 120, 20],
            [20, 20, 120, 120, 20],
            [20, 60, 120, 80, 20],
            [20, 120, 120, 20, 20],
            [20, 120, 60, 20, 20],
        ],
        dtype=np.uint8,
    )
    mag, ang = sobel_gradient_magnitude(patch)
    nms = non_max_suppression(mag, ang)
    print("mag_center:", round(float(mag[2, 2]), 3))
    print("mag_2_1:", round(float(mag[2, 1]), 3))
    print("mag_2_3:", round(float(mag[2, 3]), 3))
    print("nms_2_1:", round(float(nms[2, 1]), 3))
    print("nms_2_2:", round(float(nms[2, 2]), 3))
    print("nms_nonzero:", int(np.sum(nms > 0.0)))
