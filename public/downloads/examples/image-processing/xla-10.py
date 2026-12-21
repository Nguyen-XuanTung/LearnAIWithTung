"""XLA-10: Mô hình YCbCr và chuyển đổi giữa các mô hình màu (giáo trình mục 5.2.4, tr.161-162).

YCbCr theo (5.13)-(5.18) với hệ số BT.601; vì sao lưu được Cb, Cr ở độ phân giải thấp;
phép đổi nào tuyến tính, phép đổi nào không. Giá trị màu chuẩn hóa về [0, 1].
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
astro = np.asarray(Image.open(ROOT / "public/images/xla/samples/astronaut.png").convert("RGB")).astype(float) / 255


def fmt(v, d: int = 4) -> str:
    return "(" + ", ".join(f"{round(float(x), d) + 0.0:.{d}f}" for x in v) + ")"  # + 0.0 bỏ dấu của -0


# === SNIPPET: diff | Độ sáng Y và các hiệu màu (5.13)-(5.14) ===
KR, KB = 0.299, 0.114  # BT.601
KG = 1 - KR - KB
orange = np.array([0.8, 0.4, 0.2])
r, g, b = orange
y = KR * r + KG * g + KB * b
cb, cr, cg = b - y, r - y, g - y
print(f"cam: Y = {y:.4f}")
print(f"Cb = {cb:.4f}, Cr = {cr:.4f}, Cg = {cg:.4f}")
print(f"Cb + Cr + Cg = {cb + cr + cg:.4f}")
print(f"kr*Cr + kg*Cg + kb*Cb = {KR * cr + KG * cg + KB * cb + 0.0:.4f}")


# === SNIPPET: ycbcr | RGB và YCbCr theo (5.15)-(5.16) ===
def rgb_to_ycbcr(rgb: np.ndarray, kr: float = KR, kb: float = KB) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=float)
    y = kr * rgb[..., 0] + (1 - kr - kb) * rgb[..., 1] + kb * rgb[..., 2]
    cb = 0.5 / (1 - kb) * (rgb[..., 2] - y)
    cr = 0.5 / (1 - kr) * (rgb[..., 0] - y)
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(ycc: np.ndarray, kr: float = KR, kb: float = KB) -> np.ndarray:
    ycc = np.asarray(ycc, dtype=float)
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    kg = 1 - kr - kb
    r = y + (1 - kr) / 0.5 * cr
    g = y - 2 * kb * (1 - kb) / kg * cb - 2 * kr * (1 - kr) / kg * cr
    b = y + (1 - kb) / 0.5 * cb
    return np.stack([r, g, b], axis=-1)


print("cam -> Y, Cb, Cr:")
print("  ", fmt(rgb_to_ycbcr(orange)))
print("về lại RGB:", fmt(ycbcr_to_rgb(rgb_to_ycbcr(orange))))
print(f"(5.17): Y = {KR}R + {KG:.3f}G + {KB}B")
print(f"  Cb = {0.5 / (1 - KB):.3f}(B - Y), Cr = {0.5 / (1 - KR):.3f}(R - Y)")
print(f"(5.18): R = Y + {(1 - KR) / 0.5:.3f}Cr, B = Y + {(1 - KB) / 0.5:.3f}Cb")
print(f"  G = Y - {2 * KB * (1 - KB) / KG:.3f}Cb - {2 * KR * (1 - KR) / KG:.3f}Cr")
for name, rgb in {"lam": (0, 0, 1), "đỏ": (1, 0, 0), "vàng": (1, 1, 0)}.items():
    print(f"{name:5s} -> {fmt(rgb_to_ycbcr(np.array(rgb, dtype=float)))}")

# === SNIPPET: book | Dùng hệ số 0,244 như (5.18) in trong sách ===
yy, cbb, crr = rgb_to_ycbcr(orange)
g_book = yy - 0.244 * cbb - 0.714 * crr
print(f"G theo 0,344: {ycbcr_to_rgb(rgb_to_ycbcr(orange))[1]:.4f}")
print(f"G theo 0,244: {g_book:.4f} (lệch {(g_book - g) * 255:.1f} mức)")
img_ycc = rgb_to_ycbcr(astro)
g_img = img_ycc[..., 0] - 0.244 * img_ycc[..., 1] - 0.714 * img_ycc[..., 2]
print(f"cả ảnh: G lệch tối đa {np.abs(g_img - astro[..., 1]).max() * 255:.1f} mức")


# === SNIPPET: subsample | Lưu hai kênh màu ở độ phân giải thấp ===
def shrink_grow(ch: np.ndarray, k: int) -> np.ndarray:
    """Lấy trung bình từng khối k x k (lưu 1/k^2 số giá trị), rồi phóng về cỡ cũ bằng cách lặp lại."""
    h, w = ch.shape
    small = ch.reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    return np.kron(small, np.ones((k, k)))


def rmse255(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((np.clip(a, 0, 1) - b) ** 2).mean()) * 255)


results = {}
for k in (2, 4):
    ycc = img_ycc.copy()
    ycc[..., 1], ycc[..., 2] = shrink_grow(ycc[..., 1], k), shrink_grow(ycc[..., 2], k)
    rgb_sub = astro.copy()
    rgb_sub[..., 0], rgb_sub[..., 2] = shrink_grow(rgb_sub[..., 0], k), shrink_grow(rgb_sub[..., 2], k)
    results[k] = (ycbcr_to_rgb(ycc), rgb_sub)
    kept = (1 + 2 / k**2) / 3
    print(f"khối {k}x{k}: giữ {kept * 100:.1f}% số giá trị")
    print(f"  bớt Cb, Cr: RMSE {rmse255(results[k][0], astro):.2f}")
    print(f"  bớt R, B:   RMSE {rmse255(results[k][1], astro):.2f}")

# === SNIPPET: linear | Phép đổi nào tuyến tính ===
p, q = np.array([0.9, 0.2, 0.1]), np.array([0.2, 0.3, 0.9])
mid_rgb = (p + q) / 2
print("YCbCr của màu trung bình:")
print("  ", fmt(rgb_to_ycbcr(mid_rgb)))
print("trung bình hai YCbCr:")
print("  ", fmt((rgb_to_ycbcr(p) + rgb_to_ycbcr(q)) / 2))


def hsi(rgb: np.ndarray) -> np.ndarray:
    r_, g_, b_ = rgb
    num = 0.5 * ((r_ - g_) + (r_ - b_))
    den = math.sqrt((r_ - g_) ** 2 + (r_ - b_) * (g_ - b_))
    th = math.degrees(math.acos(max(-1.0, min(1.0, num / den))))
    return np.array([th if b_ <= g_ else 360 - th, 1 - 3 * min(rgb) / sum(rgb), sum(rgb) / 3])


print("HSI của hai màu:", fmt(hsi(p), 2))
print("  và", fmt(hsi(q), 2))
print("HSI của màu trung bình:")
print("  ", fmt(hsi(mid_rgb), 2))
print("trung bình hai HSI:")
print("  ", fmt((hsi(p) + hsi(q)) / 2, 2))
u8 = np.round(astro * 255)
back = np.round(np.clip(ycbcr_to_rgb(np.round(rgb_to_ycbcr(u8 / 255) * 255) / 255), 0, 1) * 255)
print(f"8 bit đi rồi về: {np.mean(np.any(back != u8, axis=-1)) * 100:.1f}% điểm đổi")
print(f"  lệch tối đa {np.abs(back - u8).max():.0f} mức")

# === SNIPPET: exercise | Bài tự kiểm tra ===
print("câu 1:", fmt(rgb_to_ycbcr(np.array([0.0, 0.0, 1.0]))))
print("câu 2:", fmt(rgb_to_ycbcr(np.array([0.5, 0.5, 0.5]))))
print("câu 3:", fmt(ycbcr_to_rgb(np.array([0.5, 0.1, -0.1]))))
print("câu 4:", fmt(rgb_to_ycbcr(np.array([0.2, 0.5, 0.6]), kr=0.2126, kb=0.0722)))
