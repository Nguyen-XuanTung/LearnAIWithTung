"""Lời giải bài tập CV-04: Tính gradient Sobel và Non-Maximum Suppression bằng NumPy."""

from __future__ import annotations

import collections

import cv2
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


def hysteresis_connect_edges(
    nms: np.ndarray,
    low_thresh: float,
    high_thresh: float,
) -> np.ndarray:
    """Lọc hai ngưỡng Canny và nối biên yếu kề biên mạnh qua 8 lân cận (BFS)."""
    arr = np.asarray(nms, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0 or np.any(arr < 0.0):
        raise ValueError("nms phải là mảng 2D không rỗng có giá trị >= 0.")
    if not (0.0 < low_thresh < high_thresh):
        raise ValueError("Phải thỏa 0 < low_thresh < high_thresh.")
    h, w = arr.shape
    strong = arr >= high_thresh
    weak = (arr >= low_thresh) & (~strong)
    edges = np.zeros((h, w), dtype=np.uint8)
    edges[strong] = 255
    queue: collections.deque[tuple[int, int]] = collections.deque(zip(*np.where(strong)))
    while queue:
        r, c = queue.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and weak[nr, nc] and edges[nr, nc] == 0:
                    edges[nr, nc] = 255
                    queue.append((nr, nc))
    return edges


def fixed_rgb_sobel_edges(img_rgb: np.ndarray) -> dict[str, object]:
    """Chuyển đúng RGB2GRAY và tính Sobel với CV_64F để giữ trọn biên âm và dương."""
    arr = np.asarray(img_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("img_rgb phải có shape (H, W, 3) kiểu uint8.")
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return {
        "gray_center": int(gray[8, 8]),
        "gx_min": round(float(gx.min()), 1),
        "gx_max": round(float(gx.max()), 1),
        "neg_count": int((gx < 0).sum()),
        "max_mag": round(float(mag.max()), 2),
    }


if __name__ == "__main__":
    nms_5x5 = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 60.0],
            [0.0, 120.0, 50.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 55.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [70.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    edges_hyst = hysteresis_connect_edges(nms_5x5, low_thresh=40.0, high_thresh=100.0)
    print(
        "ex2_count:",
        int((edges_hyst == 255).sum()),
        "pos_2_3:",
        int(edges_hyst[2, 3]),
        "pos_0_4:",
        int(edges_hyst[0, 4]),
        "pos_4_0:",
        int(edges_hyst[4, 0]),
    )

    img_rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    img_rgb[:, :] = [20, 40, 180]
    img_rgb[4:12, 4:12] = [220, 30, 30]
    print("ex3:", fixed_rgb_sobel_edges(img_rgb))
