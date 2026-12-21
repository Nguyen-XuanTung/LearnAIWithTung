"""XLA-36: Xử lý ảnh màu: đổi cường độ, bù màu, tách ngưỡng màu, làm mịn (giáo trình mục 5.3.1-5.3.4, tr.163-170).

Giá trị màu chuẩn hóa về [0, 1], H tính bằng độ. Cửa sổ trượt chép biên từ điểm gần nhất (tr.62).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "public/images/xla/samples"
astro = np.asarray(Image.open(SAMPLES / "astronaut.png").convert("RGB")).astype(float) / 255
cat = np.asarray(Image.open(SAMPLES / "chelsea.png").convert("RGB")).astype(float) / 255


def fmt(v, d: int = 3) -> str:
    return "(" + ", ".join(f"{round(float(x), d) + 0.0:.{d}f}" for x in v) + ")"


def rgb_to_hsi(rgb: np.ndarray) -> np.ndarray:
    """(5.2)-(5.4) cho cả ảnh; H = 0 khi màu xám, S = 0 khi màu đen."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    total = r + g + b
    s = np.where(total > 0, 1 - 3 * rgb.min(-1) / np.where(total > 0, total, 1), 0.0)
    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b))
    theta = np.degrees(np.arccos(np.clip(num / np.where(den > 0, den, 1), -1, 1)))
    h = np.where(den > 0, np.where(b <= g, theta, 360 - theta), 0.0)
    return np.stack([h, s, total / 3], axis=-1)


def hsi_to_rgb(hsi: np.ndarray) -> np.ndarray:
    """(5.5)-(5.8), (5.12), xoay vai trò kênh theo cung 120 độ."""
    h, s, i = hsi[..., 0] % 360, hsi[..., 1], hsi[..., 2]
    out = np.zeros(hsi.shape)
    for k, (lo, hi, rest) in enumerate(((2, 0, 1), (0, 1, 2), (1, 2, 0))):
        m = (h >= 120 * k) & (h < 120 * (k + 1))
        hh = np.radians(h[m] - 120 * k)
        low = i[m] * (1 - s[m])
        high = i[m] * (1 + s[m] * np.cos(hh) / np.cos(np.radians(60) - hh))
        out[m, lo], out[m, hi], out[m, rest] = low, high, 3 * i[m] - low - high
    return out


# === SNIPPET: intensity | Giảm cường độ g = k f trong ba mô hình ===
k = 0.6
dark_rgb = k * astro  # (5.25) tr.165: nhân cả ba kênh
hsi = rgb_to_hsi(astro)
dark_hsi = hsi_to_rgb(np.stack([hsi[..., 0], hsi[..., 1], k * hsi[..., 2]], axis=-1))  # (5.24) tr.165: chỉ nhân I
cmy = 1 - astro
dark_cmy = 1 - (k * cmy + (1 - k))  # (5.26) tr.166 cho ba thành phần C, M, Y
print(f"k = {k}: RGB và HSI trùng nhau: {np.abs(dark_rgb - dark_hsi).max() < 1e-9}")
print(f"  RGB và CMY trùng nhau: {np.abs(dark_rgb - dark_cmy).max() < 1e-9}")


def cmy_to_cmyk(c: np.ndarray) -> np.ndarray:
    kk = c.min(-1, keepdims=True)
    rest = np.where(kk < 1, (c - kk) / np.where(kk < 1, 1 - kk, 1), 0.0)
    return np.concatenate([rest, kk], axis=-1)


def cmyk_to_rgb(c4: np.ndarray) -> np.ndarray:
    return 1 - (c4[..., :3] * (1 - c4[..., 3:]) + c4[..., 3:])


orange = np.array([0.8, 0.4, 0.2])
c4 = cmy_to_cmyk(1 - orange)
only_k = c4.copy()
only_k[3] = k * c4[3] + (1 - k)
all_four = k * c4 + (1 - k)
print("cam, CMYK", fmt(c4, 2))
print("  chỉ đổi K:   ", fmt(cmyk_to_rgb(only_k)))
print("  đổi cả bốn:  ", fmt(cmyk_to_rgb(all_four)))
print("  đúng là k*RGB", fmt(k * orange))
print(f"  đổi cả bốn = {cmyk_to_rgb(all_four)[0] / orange[0]:.2f} x RGB, tức k^2")

# === SNIPPET: complement | Bù màu ===
comp = 1 - orange
print("cam", fmt(orange, 1), "-> bù", fmt(comp, 1))
print("HSI của cam:", fmt(rgb_to_hsi(orange), 3))
print("HSI của bù: ", fmt(rgb_to_hsi(comp), 3))
for c in (np.array([0.9, 0.5, 0.3]), np.array([0.3, 0.1, 0.0])):
    print(f"{fmt(c, 1)}: S {rgb_to_hsi(c)[1]:.3f}, bù có S {rgb_to_hsi(1 - c)[1]:.3f}")
cat_comp = 1 - cat

# === SNIPPET: slicing | Tách ngưỡng màu theo hình hộp và hình cầu ===
a = astro[250:270, 50:70].reshape(-1, 3).mean(0)  # màu đặc trưng: trung bình một mảng 20 x 20 trên bộ đồ
print("màu đặc trưng a =", fmt(a))


def slice_box(img: np.ndarray, a: np.ndarray, w: float) -> tuple[np.ndarray, np.ndarray]:
    """(5.23) tr.168: ra ngoài hình hộp cạnh W nếu MỘT thành phần lệch quá W/2."""
    outside = np.any(np.abs(img - a) > w / 2, axis=-1)
    return np.where(outside[..., None], 0.5, img), ~outside


def slice_sphere(img: np.ndarray, a: np.ndarray, r0: float) -> tuple[np.ndarray, np.ndarray]:
    """(5.24) tr.168: ra ngoài hình cầu bán kính R0."""
    outside = ((img - a) ** 2).sum(-1) > r0**2
    return np.where(outside[..., None], 0.5, img), ~outside


slices = {}
for name, fn, size in (("cầu R0 = 0,15", slice_sphere, 0.15), ("cầu R0 = 0,25", slice_sphere, 0.25),
                       ("hộp W = 0,30", slice_box, 0.30), ("hộp W = 0,50", slice_box, 0.50)):
    out, kept = fn(astro, a, size)
    slices[name] = out
    print(f"{name}: giữ {kept.mean() * 100:.1f}% ảnh")
removed = np.all(np.abs(astro - a) > 0.25, axis=-1)  # đọc theo chữ: chỉ loại khi MỌI thành phần lệch quá W/2
print(f"hộp W = 0,50 đọc 'với mọi j': loại {removed.sum()} điểm")

# === SNIPPET: smoothing | Làm mịn ảnh màu 5 x 5 ===
smooth_rgb = np.stack([ndimage.uniform_filter(astro[..., c], 5, mode="nearest") for c in range(3)], -1)  # (5.26) tr.169
vec_mean = astro[100:105, 200:205].reshape(-1, 3).mean(0)
print("tại (102, 202):")
print("  trung bình vectơ ", fmt(vec_mean))
print("  làm mịn từng kênh", fmt(smooth_rgb[102, 202]))
hsi_s = rgb_to_hsi(astro)
hsi_s[..., 2] = ndimage.uniform_filter(hsi_s[..., 2], 5, mode="nearest")
smooth_i = hsi_to_rgb(hsi_s)
over = (smooth_i > 1).any(-1).mean() * 100
smooth_i = np.clip(smooth_i, 0, 1)
diff = np.abs(smooth_rgb - smooth_i) * 255
print("RGB so với chỉ làm mịn I:")
print(f"  lệch trung bình {diff.mean():.2f} mức")
print(f"  lệch lớn nhất {diff.max():.0f} mức")
print(f"  {np.mean(diff.max(-1) > 10) * 100:.1f}% điểm lệch quá 10 mức")
print(f"  {over:.2f}% điểm vượt 1, phải kẹp lại")

# === SNIPPET: exercise | Bài tự kiểm tra ===
c = np.array([0.6, 0.3, 0.9])
print("câu 1: RGB", fmt(0.5 * c))
print("  CMY", fmt(0.5 * (1 - c) + 0.5))
print("  HSI trước", fmt(rgb_to_hsi(c)))
print("  HSI sau  ", fmt(rgb_to_hsi(0.5 * c)))
c2 = np.array([0.9, 0.6, 0.2])
print("câu 2: bù", fmt(1 - c2))
print(f"  H {rgb_to_hsi(c2)[0]:.1f} -> {rgb_to_hsi(1 - c2)[0]:.1f}")
a3 = np.array([0.8, 0.2, 0.1])
for p in (np.array([0.7, 0.3, 0.2]), np.array([0.95, 0.35, 0.1])):
    d = np.sqrt(((p - a3) ** 2).sum())
    print(f"câu 3: {fmt(p, 2)}")
    print(f"  khoảng cách {d:.3f}")
    print(f"  lệch lớn nhất {np.abs(p - a3).max():.2f}")
patch = np.array([[[1, 0, 0], [1, 0, 0], [0, 0, 1]],
                  [[1, 0, 0], [1, 1, 1], [0, 0, 1]],
                  [[1, 0, 0], [0, 0, 1], [0, 0, 1]]], dtype=float)
print("câu 4:", fmt(patch.reshape(-1, 3).mean(0)))
