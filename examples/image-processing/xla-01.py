"""XLA-01: Bài tập chương 2 (giáo trình Lê Thanh Hà, BT 2.1-2.10, tr.56-57).

Các bài tương tự dùng số liệu riêng. Các con số về mắt (17 mm, hố võng mạc 1,5 mm, 80 chu kỳ/độ) lấy từ
mục 2.1 của sách; kích thước màn hình ở bài 2.10 là giả định và được ghi rõ.
"""

from __future__ import annotations

import math

import numpy as np


def deg_mm(distance_mm: float) -> float:
    """Độ dài ứng với góc nhìn 1 độ ở khoảng cách cho trước."""
    return 2 * distance_mm * math.tan(math.radians(0.5))


# === SNIPPET: fovea | BT 2.2: hố võng mạc phủ được bao nhiêu ===
for d_mm in (400, 2000):
    print(f"ở {d_mm / 10:.0f} cm: hố võng mạc phủ {1.5 * d_mm / 17:.1f} mm")
print(f"tỉ số que/nón: {75 / 7:.1f} tới {150 / 6:.1f} lần")


# === SNIPPET: detail | BT 2.8: cùng chi tiết, xa gần khác nhau ===
period = 0.2                                       # sọc chu kỳ 0,2 mm, như nét chữ in rất nhỏ
for d_mm in (300, 1000):
    cpd = deg_mm(d_mm) / period
    print(f"ở {d_mm / 10:.0f} cm: {cpd:.1f} chu kỳ/độ,",
          "thấy được" if cpd < 80 else "vượt 80")


# === SNIPPET: quantizer | Bộ lượng tử tuyến tính theo (2.5) và (2.6) ===
def linear_quantizer(x: np.ndarray, levels: int, m: float = 255.0) -> np.ndarray:
    """Đưa x trong [0, M] về mức khôi phục r_k = Mk/L - M/(2L); x = M thuộc khoảng cuối."""
    x = np.asarray(x, dtype=float)
    k = np.minimum(np.floor(x * levels / m).astype(int) + 1, levels)
    return m * k / levels - m / (2 * levels)


def gaps(bits: int) -> list[int]:
    """Các khoảng cách giữa hai mức kề nhau, sau khi làm tròn mức về số nguyên."""
    r = np.floor(linear_quantizer(np.arange(256), 2**bits) + 0.5)
    return sorted({int(g) for g in np.diff(np.unique(r))})


# === SNIPPET: contour | BT 2.9: bao nhiêu bit thì có viền giả ===
yy, xx = np.mgrid[0:400, 0:400]
x_cm, y_cm = (xx - 200) / 100, (yy - 200) / 100   # 400 x 400 điểm phủ 4 x 4 cm, tâm ở giữa
surface = 255 * np.exp(-(x_cm**2 + y_cm**2))       # f(x, y) = K e^(-r^2), K = 255
contours = {}
for bits in (4, 5, 6, 7):
    contours[bits] = np.floor(linear_quantizer(surface, 2**bits) + 0.5)
    print(f"k = {bits}: {2**bits:3d} mức, cách {gaps(bits)}")


# === SNIPPET: tv | BT 2.10: giữ nguyên góc nhìn của một điểm ảnh ===
tv_w = 55 * 2.54 * 16 / math.hypot(16, 9)          # TV 55 inch 16:9 (giả định), bề ngang theo cm
phone_w = 14.0                                     # điện thoại xoay ngang rộng 14 cm (giả định)
tv_ppd = 1920 / math.degrees(2 * math.atan(tv_w / 2 / 500))
phone_deg = math.degrees(2 * math.atan(phone_w / 2 / 30))
print(f"TV rộng {tv_w:.1f} cm, ở 5 m: {tv_ppd:.0f} điểm/độ")
print(f"điện thoại ở 30 cm: góc nhìn {phone_deg:.1f}°")
print(f"  cùng mật độ cần {tv_ppd * phone_deg:.0f} điểm ngang")
print(f"  mắt tối đa 160 điểm/độ: {160 * phone_deg:.0f} điểm")
print(f"  phim 1920 điểm: {1920 / phone_deg:.0f} điểm/độ")
w_cross = 2 * 30 * math.tan(math.radians(1920 / tv_ppd / 2))
print(f"hẹp hơn {w_cross:.1f} cm thì 1920 điểm là thừa")


# === SNIPPET: storage | Dung lượng ảnh: M x N x k x c bit ===
def storage_bytes(rows: int, cols: int, bits: int, channels: int = 1) -> int:
    return rows * cols * bits * channels // 8


print(storage_bytes(1024, 768, 8), "byte;", storage_bytes(1024, 768, 4), "byte với 16 mức")


# === SNIPPET: review | Lượng tử một giá trị và tần số giả ===
def alias_frequency(f: float, step: float = 1.0) -> float:
    """Tần số thấp nhất cho cùng dãy mẫu khi lấy mẫu cos(2*pi*f*x) với bước T."""
    fs = 1.0 / step
    return abs(f - fs * round(f / fs))


print(f"x = 200, L = 8: r = {float(linear_quantizer(200, 8)):.4f}")
print(f"f = 0.7, T = 1: trông như {alias_frequency(0.7):.1f}")
print(f"T phải nhỏ hơn {1 / (2 * 0.7):.3f}")
