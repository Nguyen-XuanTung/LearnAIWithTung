"""XLA-10: Ảnh màu và các hệ màu (giáo trình tr.151-175).

CMY (5.1), HSI (5.2)-(5.12), YCbCr (5.13)-(5.18); bài tập 5.2, 5.3, 5.4, 5.5.
Mọi giá trị màu chuẩn hóa về [0, 1].
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

KR, KB = 0.299, 0.114  # BT.601
KG = 1 - KR - KB


# === SNIPPET: cmy_hsi | RGB sang CMY và HSI theo (5.1)-(5.4) ===
def rgb_to_cmy(r: float, g: float, b: float) -> tuple[float, float, float]:
    return 1 - r, 1 - g, 1 - b


def rgb_to_hsi(r: float, g: float, b: float) -> tuple[float, float, float]:
    """H tính bằng độ. Với màu xám (R = G = B), H không xác định, quy ước bằng 0; với màu đen, S quy ước bằng 0."""
    i = (r + g + b) / 3
    s = 0.0 if r + g + b == 0 else 1 - 3 * min(r, g, b) / (r + g + b)
    num = 0.5 * ((r - g) + (r - b))
    den = math.sqrt((r - g) ** 2 + (r - b) * (g - b))
    if den == 0:
        return 0.0, s, i
    theta = math.degrees(math.acos(max(-1.0, min(1.0, num / den))))
    h = theta if b <= g else 360 - theta
    return h, s, i


# === SNIPPET: hsi_rgb | HSI sang RGB theo từng cung 120 độ ===
def hsi_to_rgb(h: float, s: float, i: float) -> tuple[float, float, float]:
    """Mỗi cung xoay vai trò của R, G, B: cung đầu tính B trước, cung hai tính R trước, cung ba tính G trước."""
    def sector(hh: float) -> tuple[float, float, float]:
        low = i * (1 - s)
        high = i * (1 + s * math.cos(math.radians(hh)) / math.cos(math.radians(60 - hh)))
        return low, high, 3 * i - (low + high)

    if h < 120:
        b, r, g = sector(h)
    elif h < 240:
        r, g, b = sector(h - 120)
    else:
        g, b, r = sector(h - 240)
    return r, g, b


# === SNIPPET: ycbcr | YCbCr theo BT.601, (5.15)-(5.18) ===
def rgb_to_ycbcr(r: float, g: float, b: float) -> tuple[float, float, float]:
    y = KR * r + KG * g + KB * b
    return y, 0.5 / (1 - KB) * (b - y), 0.5 / (1 - KR) * (r - y)


def ycbcr_to_rgb(y: float, cb: float, cr: float) -> tuple[float, float, float]:
    r = y + (1 - KR) / 0.5 * cr
    g = y - 2 * KB * (1 - KB) / KG * cb - 2 * KR * (1 - KR) / KG * cr
    b = y + (1 - KB) / 0.5 * cb
    return r, g, b


COLORS = {
    "Black": (0, 0, 0),
    "White": (1, 1, 1),
    "Red": (1, 0, 0),
    "Green": (0, 1, 0),
    "Blue": (0, 0, 1),
    "Yellow": (1, 1, 0),
    "Cyan": (0, 1, 1),
    "Magenta": (1, 0, 1),
}


def main() -> None:
    print("=== 1. Bài 5.4: tám màu cơ bản ===")
    print("  Màu       CMY          H(độ)    S      I")
    for name, (r, g, b) in COLORS.items():
        c, m, y = rgb_to_cmy(r, g, b)
        h, s, i = rgb_to_hsi(r, g, b)
        print(f"  {name:8s} ({c:.0f},{m:.0f},{y:.0f})   {h:6.1f}  {s:5.3f}  {i:5.3f}")

    print("=== 2. Tính tay một màu cam (R, G, B) = (0.8, 0.4, 0.2) ===")
    h, s, i = rgb_to_hsi(0.8, 0.4, 0.2)
    print(f"  H = {h:.2f} độ, S = {s:.4f}, I = {i:.4f}")
    back = hsi_to_rgb(h, s, i)
    print("  HSI -> RGB:", tuple(round(v, 4) for v in back))
    y, cb, cr = rgb_to_ycbcr(0.8, 0.4, 0.2)
    print(f"  Y = {y:.4f}, Cb = {cb:.4f}, Cr = {cr:.4f}")
    print("  YCbCr -> RGB:", tuple(round(v, 4) for v in ycbcr_to_rgb(y, cb, cr)))

    print("=== 3. Kiểm tra HSI -> RGB ở cả ba cung ===")
    for rgb in [(0.2, 0.7, 0.4), (0.3, 0.2, 0.9), (0.9, 0.1, 0.6)]:
        h, s, i = rgb_to_hsi(*rgb)
        print(f"  {rgb} -> H = {h:6.2f} -> {tuple(round(v, 4) for v in hsi_to_rgb(h, s, i))}")
    # Nếu cung 120-240 dùng nguyên (5.5)-(5.7) như cung đầu (B = I(1-S), ...), màu sẽ sai:
    h, s, i = rgb_to_hsi(0.2, 0.7, 0.4)
    hh = h - 120
    b_wrong = i * (1 - s)
    r_wrong = i * (1 + s * math.cos(math.radians(hh)) / math.cos(math.radians(60 - hh)))
    g_wrong = 3 * i - (r_wrong + b_wrong)
    print(f"  Dùng nguyên (5.5)-(5.7) cho cung 120-240: ({r_wrong:.4f}, {g_wrong:.4f}, {b_wrong:.4f})")

    print("=== 4. Hệ số của (5.17) và (5.18) ===")
    print(f"  Y = {KR:.3f}R + {KG:.3f}G + {KB:.3f}B, Cb = {0.5 / (1 - KB):.3f}(B - Y), Cr = {0.5 / (1 - KR):.3f}(R - Y)")
    print(f"  R = Y + {(1 - KR) / 0.5:.3f}Cr, G = Y - {2 * KB * (1 - KB) / KG:.3f}Cb - {2 * KR * (1 - KR) / KG:.3f}Cr, "
          f"B = Y + {(1 - KB) / 0.5:.3f}Cb")
    m = np.array([[KR, KG, KB], [-KR * 0.5 / (1 - KB), -KG * 0.5 / (1 - KB), 0.5], [0.5, -KG * 0.5 / (1 - KR), -KB * 0.5 / (1 - KR)]])
    print("  Bài 5.3, ma trận RGB -> YCbCr:")
    print(np.round(m, 4))
    r, g, b = 0.8, 0.4, 0.2
    y = KR * r + KG * g + KB * b
    cb, cr, cg = b - y, r - y, g - y  # hiệu màu chưa nhân hệ số, như (5.14)
    print(f"  Màu cam (5.14): Cb + Cr + Cg = {cb + cr + cg:.4f}; kr*Cr + kg*Cg + kb*Cb = {KR * cr + KG * cg + KB * cb + 0.0:.4f}")

    print("=== 5. Bài 5.2: cột giữa ảnh ===")
    print("  (R, G, B) = (0.5, 1.0, 0.5) ->", tuple(round(v, 3) for v in rgb_to_hsi(0.5, 1.0, 0.5)))

    print("=== 6. Bài 5.5: làm mờ H hoặc S bằng cửa sổ trung bình 20 x 20 ===")
    n = 40
    img = np.zeros((2 * n, 2 * n, 3))
    img[:n, :n] = (0, 1, 0)
    img[:n, n:] = (1, 0, 0)
    img[n:, :n] = (0, 0, 1)
    img[n:, n:] = (0, 1, 0)
    hsi = np.array([[rgb_to_hsi(*img[r, c]) for c in range(2 * n)] for r in range(2 * n)])
    h_blur = ndimage.uniform_filter(hsi[..., 0] / 360, size=20, mode="nearest") * 360
    s_blur = ndimage.uniform_filter(hsi[..., 1], size=20, mode="nearest")
    for label, (r, c) in [("Biên Green|Red ở hàng 10", (10, n)), ("Biên Blue|Green ở hàng 70", (70, n)), ("Biên Green/Blue ở cột 10", (n, 10))]:
        rgb = hsi_to_rgb(h_blur[r, c], hsi[r, c, 1], hsi[r, c, 2])
        print(f"  {label}: H = {h_blur[r, c]:.1f} -> RGB {tuple(round(float(v), 3) for v in rgb)}")
    print(f"  Làm mờ S: S nhỏ nhất {s_blur.min():.3f}, lớn nhất {s_blur.max():.3f}")


if __name__ == "__main__":
    main()
