"""XLA-35: Mô hình màu HSI (giáo trình mục 5.2.3, tr.156-161).

RGB sang HSI theo (5.2)-(5.4), HSI về RGB theo từng cung 120 độ, ý nghĩa hình học của I, S, H,
và một ứng dụng: chọn vùng theo độ màu. Mọi giá trị màu chuẩn hóa về [0, 1], H tính bằng độ.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
astro = np.asarray(Image.open(ROOT / "public/images/xla/samples/astronaut.png").convert("RGB")).astype(float) / 255


def fmt(v, d: int = 4) -> str:
    return "(" + ", ".join(f"{float(x):.{d}f}" for x in v) + ")"


# === SNIPPET: hsi | RGB sang HSI theo (5.2)-(5.4) ===
def rgb_to_hsi(rgb: np.ndarray) -> np.ndarray:
    """Nhận mảng (..., 3), trả về (..., 3) gồm H (độ), S, I.
    Quy ước: H = 0 khi màu xám (mẫu số của theta bằng 0), S = 0 khi màu đen."""
    rgb = np.asarray(rgb, dtype=float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    total = r + g + b
    i = total / 3
    s = np.where(total > 0, 1 - 3 * np.min(rgb, axis=-1) / np.where(total > 0, total, 1), 0.0)
    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b))
    cos = np.clip(num / np.where(den > 0, den, 1), -1, 1)
    theta = np.degrees(np.arccos(cos))
    h = np.where(den > 0, np.where(b <= g, theta, 360 - theta), 0.0)
    return np.stack([h, s, i], axis=-1)


orange = np.array([0.8, 0.4, 0.2])
print("cam", fmt(orange, 1))
print("  H, S, I =", fmt(rgb_to_hsi(orange)))
print("H chuẩn hóa về [0, 1]:", round(float(rgb_to_hsi(orange)[0]) / 360, 4))

# === SNIPPET: geometry | Ý nghĩa hình học của I, S và H ===
c = np.full(3, orange.mean())  # chân đường vuông góc hạ từ điểm màu xuống trục xám
print("tâm", fmt(c))
gray = np.full(3, orange.min())  # phần xám: mức chung của cả ba kênh
pure = orange - gray  # phần màu thuần: kênh nhỏ nhất bằng 0
print("phần xám  ", fmt(gray, 1))
print("phần thuần", fmt(pure, 1))
print("S = thuần / tổng =", round(float(pure.sum() / orange.sum()), 4))
red_dir = np.array([2, -1, -1]) / math.sqrt(6)  # hướng đỏ trong mặt cắt vuông góc trục xám
v = orange - c
print("góc với hướng đỏ:", round(math.degrees(math.acos(v @ red_dir / np.linalg.norm(v))), 2), "độ")


# === SNIPPET: inverse | HSI về RGB, xoay vai trò kênh theo cung ===
def hsi_to_rgb(h: float, s: float, i: float) -> np.ndarray:
    def sector(hh: float) -> tuple[float, float, float]:
        low = i * (1 - s)  # (5.5): kênh nhỏ nhất
        high = i * (1 + s * math.cos(math.radians(hh)) / math.cos(math.radians(60 - hh)))  # (5.6)
        return low, high, 3 * i - (low + high)  # (5.7)

    if h < 120:
        b, r, g = sector(h)
    elif h < 240:
        r, g, b = sector(h - 120)  # cung hai: R nhỏ nhất, G dùng công thức có cos
    else:
        g, b, r = sector(h - 240)  # cung ba: G nhỏ nhất, B dùng công thức có cos
    return np.array([r, g, b])


print("cam quay về:", fmt(hsi_to_rgb(*rgb_to_hsi(orange))))
for rgb in ([0.2, 0.7, 0.4], [0.3, 0.2, 0.9]):
    h, s, i = rgb_to_hsi(np.array(rgb))
    print(f"{fmt(rgb, 1)}: H = {h:.2f}")
    print(f"  về lại {fmt(hsi_to_rgb(h, s, i))}")
h, s, i = rgb_to_hsi(np.array([0.2, 0.7, 0.4]))
hh = h - 120  # (5.8), rồi dùng nguyên (5.5)-(5.7) như cung đầu
b_lit = i * (1 - s)
r_lit = i * (1 + s * math.cos(math.radians(hh)) / math.cos(math.radians(60 - hh)))
print("theo chữ của sách:", fmt([r_lit, 3 * i - r_lit - b_lit, b_lit], 2))

# === SNIPPET: image | Ba kênh H, S, I của một ảnh ===
hsi_img = rgb_to_hsi(astro)
for name, (r0, c0) in {"bộ đồ cam": (260, 60), "sọc đỏ": (120, 40), "nền xám": (60, 280)}.items():
    hv, sv, iv = hsi_img[r0, c0]
    print(f"{name}: H {hv:5.1f}, S {sv:.3f}, I {iv:.3f}")
bg = hsi_img[100:140, 280:310]  # một mảng nền xám 40 x 30
print(f"nền: S trung bình {bg[..., 1].mean():.3f}")
print(f"nền: H từ {bg[..., 0].min():.0f} đến {bg[..., 0].max():.0f} độ")

# === SNIPPET: segment | Chọn vùng theo độ màu ===
H, S, I = hsi_img[..., 0], hsi_img[..., 1], hsi_img[..., 2]
by_hue = (H >= 5) & (H <= 30) & (S >= 0.4)
by_red = astro[..., 0] >= 0.7  # thử chọn bằng ngưỡng trên kênh R
both = by_hue & by_red
print(f"theo H, S: {by_hue.mean() * 100:.1f}% ảnh")
print(f"theo R >= 0,7: {by_red.mean() * 100:.1f}% ảnh")
print(f"R >= 0,7 nhưng S < 0,2: {(by_red & (S < 0.2)).mean() * 100:.1f}% ảnh")
lit, shade = (I >= 0.5) & by_hue, (I < 0.5) & by_hue
print(f"vùng theo H: sáng {lit.sum()}, tối {shade.sum()}")

# === SNIPPET: exercise | Bài tự kiểm tra ===
print("câu 1:", fmt(rgb_to_hsi(np.array([0.3, 0.6, 0.9]))))
print("câu 2:", fmt(hsi_to_rgb(200, 0.5, 0.4)))
print("câu 3:", fmt(rgb_to_hsi(np.array([0.5, 0.5, 0.5]))))
print("câu 3:", fmt(rgb_to_hsi(np.zeros(3))))
print("câu 4:", fmt(rgb_to_hsi(np.array([0.6, 0.3, 0.3]))))
print("câu 4:", fmt(rgb_to_hsi(np.array([0.3, 0.0, 0.0]))))
