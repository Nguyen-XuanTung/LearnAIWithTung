"""XLA-39: Cạnh và gradient (giáo trình mục 6.1.1, tr.177-181).

Quy ước như tr.52: x là cột (tăng sang phải), y là hàng (tăng xuống dưới).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]


# === SNIPPET: profile | Đạo hàm bậc một và bậc hai trên một hàng ===
f = np.array([20, 20, 20, 60, 140, 180, 180, 180])
d1 = f[1:] - f[:-1]  # (6.1): f(x+1) - f(x)
d2 = f[2:] + f[:-2] - 2 * f[1:-1]  # (6.3): f(x+1) + f(x-1) - 2f(x), x = 1..6
print("hàng:          ", f.tolist())
print("bậc một (6.1): ", d1.tolist())
print("bậc hai (6.3): ", d2.tolist())


# === SNIPPET: point | Gradient tại tâm một vùng 3 x 3 ===
Z = np.array([[10, 10, 60], [10, 60, 110], [60, 110, 110]], dtype=float)
gx = Z[1, 2] - Z[1, 1]  # (6.4): f(x+1, y) - f(x, y), điểm bên phải trừ tâm
gy = Z[2, 1] - Z[1, 1]  # (6.5): f(x, y+1) - f(x, y), điểm bên dưới trừ tâm
print(f"Gx = {gx:g}, Gy = {gy:g}")
print(f"độ lớn (6.7): {np.hypot(gx, gy):.2f}")
print(f"xấp xỉ |Gx| + |Gy| (6.21): {abs(gx) + abs(gy):g}")
print(f"hướng: atan2(Gy, Gx) = {np.degrees(np.arctan2(gy, gx)):.1f} độ")


# === SNIPPET: photo | Gradient ở một điểm trên mép đầu người chụp ===
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"), dtype=float)
y, x = 34, 110
gx = (cam[y, x + 1] - cam[y, x - 1]) / 2
gy = (cam[y + 1, x] - cam[y - 1, x]) / 2
print(f"điểm (x={x}, y={y}): trái {cam[y, x - 1]:g}, phải {cam[y, x + 1]:g}, trên {cam[y - 1, x]:g}, dưới {cam[y + 1, x]:g}")
print(f"Gx = {gx:g}, Gy = {gy:g}, độ lớn {np.hypot(gx, gy):.1f}, hướng {np.degrees(np.arctan2(gy, gx)):.1f} độ")


# === SNIPPET: threshold | Ngưỡng hóa độ lớn gradient ===
dx = ndimage.correlate(cam, [[0, 0, 0], [0, -1, 1], [0, 0, 0]], mode="nearest")
dy = ndimage.correlate(cam, [[0, 0, 0], [0, -1, 0], [0, 1, 0]], mode="nearest")
mag = np.hypot(dx, dy)
print(f"độ lớn gradient lớn nhất: {mag.max():.1f}")
for T in (20, 40, 80):
    print(f"ngưỡng {T}: {np.mean(mag >= T) * 100:.1f}% điểm ảnh là điểm cạnh")


# === SNIPPET: rotate | |Gx| + |Gy| phụ thuộc hướng cạnh ===
for deg in (0, 30, 45):
    a = np.radians(deg)
    gx, gy = 100 * np.cos(a), 100 * np.sin(a)
    print(f"cạnh có gradient dài 100, nghiêng {deg:2d} độ: |Gx| + |Gy| = {abs(gx) + abs(gy):.1f}")
