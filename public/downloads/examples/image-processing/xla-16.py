"""XLA-16: Ánh sáng và mắt người (giáo trình mục 2.1, tr.25-38).

Các con số về mắt lấy từ sách; mọi phép tính ở đây là số học trên các con số đó, cộng với các ảnh thử
tự tạo: hai ô vuông cùng mức xám, các dải Mach, mẫu sổ dọc hình sin và biểu đồ tần số theo độ tương phản.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

# === SNIPPET: squares | Hai ô vuông, một mức xám ===
left = np.full((120, 120), 40)        # nền tối
right = np.full((120, 120), 215)      # nền sáng
left[30:90, 30:90] = 128              # ô giữa
right[30:90, 30:90] = 128
pair = np.hstack([left, right])
print("ô giữa trái :", np.unique(left[30:90, 30:90]))
print("ô giữa phải:", np.unique(right[30:90, 30:90]))
print("nền trái", left[0, 0], "| nền phải", right[0, 0])


# === SNIPPET: retina | Ảnh trên võng mạc: hai tam giác đồng dạng ===
def retina_mm(height_m: float, distance_m: float, f_mm: float = 17.0) -> float:
    """Chiều cao ảnh trên võng mạc: h / f = H / D."""
    return f_mm * height_m / distance_m


for H, D in [(1.6, 8.0), (1.6, 3.0), (0.2, 8.0)]:
    print(f"vật {H} m ở {D} m: ảnh {retina_mm(H, D):.2f} mm")
print(f"hố võng mạc 1.5 mm phủ vật cao {1.5 * 8.0 / 17.0:.2f} m ở 8 m")


# === SNIPPET: weber | Tỉ lệ Weber: bước sáng nhỏ nhất thấy được ===
w = 0.02                                  # giả định, không phải số của sách
for I in (10, 50, 200):
    print(f"nền I = {I:3d}: cần thêm ΔI = {w * I:.1f}")
for w in (0.02, 0.05):
    n = math.log(256) / math.log(1 + w)   # (1 + w)^n = 256
    print(f"w = {w}: từ 1 tới 256 có {n:.0f} bậc phân biệt")


# === SNIPPET: mach | Dải Mach: số liệu phẳng, mắt thấy mép ===
steps = np.repeat(np.arange(40, 251, 30), 32)          # 8 dải, mỗi dải rộng 32 điểm
bands = np.tile(steps, (60, 1)).astype(float)
lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
sharp = bands - 0.5 * ndimage.correlate(bands, lap, mode="nearest")
print("số liệu quanh mép 70|100:", bands[30, 60:68].astype(int))
print("sau khi trừ nửa Laplace :", sharp[30, 60:68].astype(int))


# === SNIPPET: contrast | Độ tương phản của mẫu sổ dọc hình sin ===
x = np.arange(0, 400)                                  # điểm theo chiều ngang
for C in (1.0, 0.5):
    L = 100 * (1 + C * np.sin(2 * np.pi * x / 100))    # trung bình 100, chu kỳ 100 điểm
    Lmax, Lmin = L.max(), L.min()
    print(f"C = {C}: Lmax {Lmax:.0f}, Lmin {Lmin:.0f}, trung bình {L.mean():.0f}")
    print(f"  (Lmax - Lmin)/(Lmax + Lmin) = {(Lmax - Lmin) / (Lmax + Lmin):.2f}")
    print(f"  (Lmin - Lmax)/(Lmin + Lmax) = {(Lmin - Lmax) / (Lmin + Lmax):.2f}")


# === SNIPPET: cpd | Chu kỳ trên độ ===
def mm_per_degree(distance_mm: float) -> float:
    """Độ dài trên màn hình ứng với góc nhìn 1 độ."""
    return 2 * distance_mm * math.tan(math.radians(0.5))


for d in (300, 500):
    s = mm_per_degree(d)
    pixel = s / 80 / 2                                 # 80 chu kỳ/độ, mỗi chu kỳ 2 điểm ảnh
    print(f"ở {d / 10:.0f} cm: 1 độ = {s:.2f} mm")
    print(f"  sọc chu kỳ 1 mm: {s / 1.0:.1f} chu kỳ/độ")
    print(f"  80 chu kỳ/độ: điểm ảnh {pixel:.4f} mm,")
    print(f"  tức {25.4 / pixel:.0f} điểm mỗi inch")


# === SNIPPET: chart | Biểu đồ tần số theo độ tương phản ===
W, Hc = 512, 256
fx = 0.005 * (0.25 / 0.005) ** (np.arange(W) / (W - 1))  # tần số tăng dần sang phải, chu kỳ/điểm
phase = 2 * np.pi * np.cumsum(fx)
Cy = 0.003 ** (1 - np.arange(Hc) / (Hc - 1))            # độ tương phản 0,003 ở đỉnh, 1 ở đáy
chart = 128 + 127 * Cy[:, None] * np.sin(phase)[None, :]
print(f"tần số: {fx[0]:.3f} tới {fx[-1]:.3f} chu kỳ/điểm")
print(f"tương phản: đỉnh {Cy[0]:.3f}, đáy {Cy[-1]:.3f}")
flat_rows = int((127 * Cy < 0.5).sum())               # biên độ dưới nửa mức xám
print(f"{flat_rows} hàng trên cùng thành phẳng")
print("  khi làm tròn về số nguyên 0..255")
