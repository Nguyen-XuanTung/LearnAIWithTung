"""XLA-40: Roberts, Prewitt và Sobel (giáo trình mục 6.1.1, tr.179-183).

Vùng 3 x 3 đánh số z1..z9 theo hàng như Hình 6.2. Quy ước tr.52: x là cột, y là hàng,
nên Gx là hiệu theo cột (cột 3 trừ cột 1), Gy là hiệu theo hàng (hàng 3 trừ hàng 1).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "public" / "images" / "xla" / "fig"

PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float)  # (6.15)
PREWITT_Y = PREWITT_X.T  # (6.16)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)  # (6.19)
SOBEL_Y = SOBEL_X.T  # (6.20)


# === SNIPPET: hand | Ba toán tử trên cùng một vùng 3 x 3 ===
Z = np.array([[10, 10, 60], [10, 60, 110], [60, 110, 110]], dtype=float)
z1, z2, z3, z4, z5, z6, z7, z8, z9 = Z.ravel()
rx, ry = z9 - z5, z8 - z6  # (6.9), (6.10)
px, py = (Z * PREWITT_X).sum(), (Z * PREWITT_Y).sum()
sx, sy = (Z * SOBEL_X).sum(), (Z * SOBEL_Y).sum()
for name, gx, gy in [("Roberts", rx, ry), ("Prewitt", px, py), ("Sobel", sx, sy)]:
    print(f"{name:8s} Gx = {gx:5g}, Gy = {gy:5g}, độ lớn {np.hypot(gx, gy):6.2f}")


# === SNIPPET: flat | Vùng phẳng cho 0 ===
flat = np.full((3, 3), 120.0)
print("tổng hệ số Sobel x:", int(SOBEL_X.sum()), "| trên vùng phẳng 120:", (flat * SOBEL_X).sum())


# === SNIPPET: scale | Cùng một bậc thang, ba mức độ lớn khác nhau ===
step = np.tile(np.repeat([40.0, 200.0], 4), (5, 1))
for name, kx in [("Prewitt", PREWITT_X), ("Sobel", SOBEL_X)]:
    print(f"{name}: Gx trên hàng giữa =", ndimage.correlate(step, kx, mode="nearest")[2].astype(int).tolist())
print("Roberts: Gx trên hàng giữa =", (step[3, 1:] - step[2, :-1]).astype(int).tolist())


# === SNIPPET: noise | Nhạy với nhiễu đến đâu ===
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"), dtype=float)
noisy = np.asarray(Image.open(FIG / "c6-noisy.png").convert("L"), dtype=float)
sky = (slice(5, 45), slice(5, 60))
R1 = np.array([[0, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
R2 = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
for name, (kx, ky) in {"Roberts": (R1, R2), "Prewitt": (PREWITT_X, PREWITT_Y), "Sobel": (SOBEL_X, SOBEL_Y)}.items():
    m = np.hypot(ndimage.correlate(noisy, kx, mode="nearest"), ndimage.correlate(noisy, ky, mode="nearest"))
    edge = m >= 0.25 * m.max()
    print(f"{name:8s} ngưỡng 25% độ lớn lớn nhất: {edge[sky].mean() * 100:4.1f}% vùng trời thành cạnh giả")


# === SNIPPET: opencv | cv2.Sobel ===
ours = ndimage.correlate(cam, SOBEL_X, mode="reflect")
cv = cv2.Sobel(cam, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
print("cv2.Sobel(ảnh, CV_64F, 1, 0) giống cửa sổ Sx (6.19):", np.allclose(ours, cv))


# === SNIPPET: exercise | Câu 1 của phần tự kiểm tra ===
Q = np.array([[20, 20, 20], [20, 20, 200], [20, 200, 200]], dtype=float)
q = Q.ravel()
for name, gx, gy in [
    ("Roberts", q[8] - q[4], q[7] - q[5]),
    ("Prewitt", (Q * PREWITT_X).sum(), (Q * PREWITT_Y).sum()),
    ("Sobel", (Q * SOBEL_X).sum(), (Q * SOBEL_Y).sum()),
]:
    print(f"{name:8s} Gx = {gx:5g}, Gy = {gy:5g}, độ lớn {np.hypot(gx, gy):6.2f}")
