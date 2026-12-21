"""XLA-38: Bài tập chương 5 (giáo trình tr.173-175), bài tương tự với số liệu riêng.

Giá trị màu chuẩn hóa về [0, 1], H tính bằng độ. Những đại lượng ghi "giả định" do bài tự chọn để
minh họa, không phải số đo của thiết bị nào. Cửa sổ trượt chép biên từ điểm gần nhất (tr.62).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "public/images/xla/samples"
astro = np.asarray(Image.open(SAMPLES / "astronaut.png").convert("RGB")).astype(float) / 255


def fmt(v, d: int = 2) -> str:
    return "(" + ", ".join(f"{round(float(x), d) + 0.0:.{d}f}" for x in v) + ")"


def rgb_to_hsi(rgb: np.ndarray) -> np.ndarray:
    """(5.2)-(5.4) cho cả ảnh; H = 0 khi màu xám, S = 0 khi màu đen."""
    rgb = np.asarray(rgb, dtype=float)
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


# === SNIPPET: bt51 | Bài 5.1: camera đen trắng và kính lọc màu ===
PRODUCTS = {"cam": (0.85, 0.45, 0.15), "lục": (0.30, 0.70, 0.25), "tím": (0.70, 0.35, 0.95)}
# Giả định: không kính lọc, camera đo Y = 0,299 R + 0,587 G + 0,114 B;
# kính lọc lý tưởng chỉ cho một kênh màu đi qua.
FILTERS = {"không lọc": (0.299, 0.587, 0.114), "lọc đỏ": (1, 0, 0),
           "lọc lục": (0, 1, 0), "lọc lam": (0, 0, 1)}
for fname, w in FILTERS.items():
    levels = [float(np.dot(w, c)) for c in PRODUCTS.values()]
    gap = min(abs(a - b) for a, b in combinations(levels, 2))
    print(f"{fname}: " + " ".join(f"{v:.2f}" for v in levels))
    print(f"  cách nhau ít nhất {gap:.3f}")
two = [np.array(c)[[0, 2]] for c in PRODUCTS.values()]  # chụp hai lần: lọc đỏ rồi lọc lam
print(f"đỏ + lam: cách nhau ít nhất {min(np.linalg.norm(a - b) for a, b in combinations(two, 2)):.3f}")

# === SNIPPET: bt52 | Bài 5.2: màu của cột chính giữa ===
N2 = 101                                  # 101 cột: cột chính giữa là cột 50
cols = np.arange(N2)
strip = np.stack([cols / (N2 - 1),             # R tăng đều từ 0 lên 1
                  1 - cols / (N2 - 1),         # G giảm đều từ 1 về 0
                  1 - np.abs(cols - 50) / 50],  # B tăng lên 1 ở giữa rồi giảm
                 axis=-1)
for c in (0, 50, 100):
    print(f"cột {c}: RGB {fmt(strip[c])}")
h50, s50, i50 = rgb_to_hsi(strip[50])
print(f"cột 50: H {h50:.1f}, S {s50:.3f}, I {i50:.3f}")

# === SNIPPET: bt53 | Bài 5.3: YCbCr BT.709 dạng ma trận ===
KR, KB = 0.2126, 0.0722
KG = 1 - KR - KB
A = np.array([[KR, KG, KB],
              [-0.5 * KR / (1 - KB), -0.5 * KG / (1 - KB), 0.5],
              [0.5, -0.5 * KG / (1 - KR), -0.5 * KB / (1 - KR)]])
A_inv = np.array([[1, 0, 2 * (1 - KR)],
                  [1, -2 * KB * (1 - KB) / KG, -2 * KR * (1 - KR) / KG],
                  [1, 2 * (1 - KB), 0]])
for name, row in zip(("Y ", "Cb", "Cr"), A):
    print(name, " ".join(f"{v + 0.0:8.4f}" for v in row))
for name, row in zip(("R", "G", "B"), A_inv):
    print(name, " ".join(f"{v + 0.0:8.4f}" for v in row))
print("A nhân A_inv ra I:", np.allclose(A @ A_inv, np.eye(3)))

# === SNIPPET: bt54 | Bài 5.4: tám màu sang CMY và HSI ===
EIGHT = {"xám": (0.5, 0.5, 0.5), "cam": (1, 0.5, 0), "hồng": (1, 0.5, 0.5),
         "tím": (0.5, 0, 1), "ô liu": (0.5, 0.5, 0), "lam lục": (0, 0.5, 0.5),
         "lam thẫm": (0, 0, 0.5), "nâu": (0.6, 0.3, 0.1)}
for name, c in EIGHT.items():
    h, s, i = rgb_to_hsi(np.array(c))
    hue = "không xác định" if s == 0 else f"{h:.1f}"
    print(f"{name}: CMY {fmt(1 - np.array(c), 1)}")
    print(f"  H {hue}, S {s:.3f}, I {i:.3f}")

# === SNIPPET: bt55 | Bài 5.5: làm mờ H, rồi làm mờ S ===
RED, MAGENTA, YELLOW = (1, 0, 0), (1, 0, 1), (1, 1, 0)
squares = np.zeros((80, 80, 3))
squares[:40, :40], squares[:40, 40:] = RED, MAGENTA
squares[40:, :40], squares[40:, 40:] = YELLOW, RED
hsi5 = rgb_to_hsi(squares)
WIN = 15


def blur_channel(hsi: np.ndarray, k: int) -> np.ndarray:
    out = hsi.copy()
    out[..., k] = ndimage.uniform_filter(hsi[..., k], WIN, mode="nearest")
    return np.clip(hsi_to_rgb(out), 0, 1)


blur_h, blur_s = blur_channel(hsi5, 0), blur_channel(hsi5, 1)
print("S của bốn ô:", sorted({round(float(v), 3) for v in hsi5[..., 1].ravel()}))
print(f"làm mờ S: lệch lớn nhất {np.abs(blur_s - squares).max():.3f}")
mean_h = ndimage.uniform_filter(hsi5[..., 0], WIN, mode="nearest")
for r, c, where in ((20, 40, "đỏ|đỏ tươi"), (40, 20, "đỏ|vàng"), (40, 40, "tâm")):
    print(f"{where} ({r}, {c}): H {mean_h[r, c]:.1f}")
    print(f"  RGB {fmt(blur_h[r, c])}")
ang = np.radians(hsi5[..., 0])
cs = [ndimage.uniform_filter(f(ang), WIN, mode="nearest") for f in (np.cos, np.sin)]
circ_h = np.degrees(np.arctan2(cs[1], cs[0])) % 360   # trung bình theo vòng tròn
print(f"vòng tròn tại (20, 40): H {circ_h[20, 40]:.1f}")

# === SNIPPET: bt56 | Bài 5.6: chuyển xám giữ nhiều thông tin nhất ===


def entropy(gray01: np.ndarray) -> float:
    """Độ đo thông tin của ảnh xám 8 bit: -sum p log2 p trên lược đồ xám."""
    levels = np.floor(np.clip(gray01, 0, 1) * 255 + 0.5).astype(int)
    p = np.bincount(levels.ravel(), minlength=256) / levels.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0


Y601 = np.array([0.299, 0.587, 0.114])
# Biểu đồ cột sáu màu, chọn sao cho cả sáu có cùng độ sáng Y = 0,5.
RB = [(0.95, 0.25), (0.20, 0.30), (0.30, 0.95), (0.80, 0.90), (0.70, 0.05), (0.50, 0.50)]
BARS = np.array([(r, (0.5 - Y601[0] * r - Y601[2] * b) / Y601[1], b) for r, b in RB])
chart6 = np.repeat(np.repeat(BARS[None], 60, axis=0), 40, axis=1)   # 60 x 240, mỗi cột rộng 40


def bar_levels(w) -> np.ndarray:
    return np.floor(BARS @ np.asarray(w) * 255 + 0.5)


WEIGHTS = {"Y BT.601": tuple(Y601), "trung bình": (1 / 3, 1 / 3, 1 / 3), "chỉ R": (1, 0, 0)}
for name, w in WEIGHTS.items():
    lv = np.sort(bar_levels(w))
    print(f"{name}: {entropy(chart6 @ np.array(w)):.3f} bit")
    print(f"  mức xám gần nhau nhất cách {np.diff(lv).min():.0f}")
grid = [(a, b, 1 - a - b) for a in np.arange(0, 1.001, 0.05) for b in np.arange(0, 1.001 - a, 0.05)]
best = max(grid, key=lambda w: (round(entropy(chart6 @ np.array(w)), 6), np.diff(np.sort(bar_levels(w))).min()))
print("tốt nhất trên lưới 0,05:")
print(f"  trọng số {fmt(best)}")
print(f"  mức xám gần nhau nhất cách {np.diff(np.sort(bar_levels(best))).min():.0f}")
print("ảnh phi hành gia:")
for name, w in (("Y BT.601", Y601), ("trung bình", (1 / 3, 1 / 3, 1 / 3)), ("chỉ G", (0, 1, 0))):
    print(f"  {name}: {entropy(astro @ np.array(w)):.3f} bit")

# === SNIPPET: bt57 | Bài 5.7: tọa độ L*a*b* ===
M57 = np.array([[0.588, 0.179, 0.183], [0.29, 0.606, 0.105], [0, 0.068, 1.021]])  # ma trận của sách, tr.175
WHITE = M57 @ np.ones(3)  # sách không cho điểm trắng: lấy ảnh của (1, 1, 1)


def xyz_to_lab(xyz: np.ndarray, white: np.ndarray) -> np.ndarray:
    """Công thức CIE L*a*b* như tài liệu OpenCV ghi (đổi màu RGB sang L*a*b*)."""
    t = np.asarray(xyz, dtype=float) / white
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)
    ty = t[..., 1]
    L = np.where(ty > 0.008856, 116 * np.cbrt(ty) - 16, 903.3 * ty)
    return np.stack([L, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


print("điểm trắng:", fmt(WHITE, 3))
for name, c in (("đỏ", RED), ("đỏ tươi", MAGENTA), ("vàng", YELLOW)):
    xyz = M57 @ np.array(c, dtype=float)
    print(f"{name}: XYZ {fmt(xyz, 3)}")
    print(f"  L*a*b* {fmt(xyz_to_lab(xyz, WHITE), 1)}")
M_CV = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169],
                 [0.019334, 0.119193, 0.950227]])   # ma trận OpenCV dùng
test = np.random.default_rng(57).uniform(0, 1, (500, 1, 3)).astype(np.float32)
ref = cv2.cvtColor(test, cv2.COLOR_LRGB2Lab)[:, 0]
mine = xyz_to_lab(test[:, 0].astype(float) @ M_CV.T, M_CV.sum(1))
print("công thức khớp OpenCV:", bool(np.abs(ref - mine).max() < 1e-3))

# === SNIPPET: bt58 | Bài 5.8: hiệu chỉnh trước khi in ===
P_TRUE = np.array([[0.97, 0.03, 0.00],   # giả định: máy in làm ảnh ngả vàng,
                   [0.02, 0.96, 0.02],   # kênh lam chỉ còn khoảng 80%
                   [0.06, 0.08, 0.80]])
rng = np.random.default_rng(58)


def printer(sent: np.ndarray) -> np.ndarray:
    """Màu đo được trên tờ in (đo bằng máy quét), có sai số đo nhỏ."""
    return np.clip(sent @ P_TRUE.T + rng.normal(0, 0.005, sent.shape), 0, 1)


chart = np.array([(r, g, b) for r in (0, 0.5, 1) for g in (0, 0.5, 1) for b in (0, 0.5, 1)])
measured = printer(chart)                              # in bảng 27 ô màu rồi đo
P_hat = np.linalg.lstsq(chart, measured, rcond=None)[0].T
for row in P_hat:
    print("P^ " + " ".join(f"{v + 0.0:6.3f}" for v in row))
white = printer(np.ones((1, 3)))[0]
print(f"ô trắng in ra: {fmt(white)}")
print(f"  ngả vàng (R + G)/2 - B = {(white[0] + white[1]) / 2 - white[2]:.3f}")
err = lambda got, want: np.linalg.norm(got - want, axis=1).mean()
corrected = np.linalg.solve(P_hat, chart.T).T          # màu cần gửi để in ra đúng bảng
over = (corrected > 1).any(1) | (corrected < 0).any(1)
print(f"chỉnh rồi kẹp: {over.sum()}/27 ô vượt dải")
print(f"  lỗi {err(printer(chart), chart):.3f} -> {err(printer(np.clip(corrected, 0, 1)), chart):.3f}")


def shrink(s: float) -> np.ndarray:
    """Thu dải màu mục tiêu về quanh xám 0,5 với hệ số s."""
    return 0.5 + s * (chart - 0.5)


s = next(s for s in np.arange(1, 0, -0.01)
         if (np.abs(np.linalg.solve(P_hat, shrink(s).T) - 0.5) <= 0.5).all())
target = shrink(s)
printed = printer(np.linalg.solve(P_hat, target.T).T)
print(f"thu dải mục tiêu: s = {s:.2f}")
print(f"  lỗi so với mục tiêu mới {err(printed, target):.3f}")
w2 = printed[-1]                                       # ô cuối của bảng là ô trắng
print(f"  ô trắng in ra {fmt(w2)}")
print(f"  ngả vàng {(w2[0] + w2[1]) / 2 - w2[2]:.3f}")

# === SNIPPET: bt59 | Bài 5.9: tách người khỏi nền xanh ===
H9, W9 = 120, 160
yy, xx = np.mgrid[0:H9, 0:W9]
light = (0.6 + 0.5 * xx / (W9 - 1))[..., None]          # đèn chiếu lệch: trái tối, phải sáng
screen = np.clip(np.array([0.10, 0.25, 0.80]) * light, 0, 1)
person = np.zeros((H9, W9))
person[((yy - 38) / 18) ** 2 + ((xx - 80) / 14) ** 2 < 1] = 1    # đầu
person[(yy >= 56) & (xx >= 52) & (xx < 108)] = 1                 # thân
fg = np.zeros((H9, W9, 3))
fg[:] = (0.85, 0.85, 0.82)                                       # áo sáng màu
fg[yy < 56] = (0.90, 0.70, 0.55)                                 # da
fg[yy < 30] = (0.20, 0.15, 0.10)                                 # tóc
tie = (yy >= 58) & (np.abs(xx - 80) <= 3 + (yy - 58) // 15)
fg[tie] = (0.15, 0.30, 0.75)                                     # cà vạt xanh lam
alpha = ndimage.gaussian_filter(person, 1.0)                     # biên mềm như ảnh thật
frame = alpha[..., None] * fg + (1 - alpha[..., None]) * screen
frame = np.clip(frame + np.random.default_rng(59).normal(0, 0.01, frame.shape), 0, 1)
truth_bg = alpha < 0.5
hsi9 = rgb_to_hsi(frame)
rules = {"B > 0,5": frame[..., 2] > 0.5,
         "H, S": (np.abs(hsi9[..., 0] - 230) <= 25) & (hsi9[..., 1] >= 0.4)}
for name, bg in rules.items():
    print(f"luật {name}: sai {(bg != truth_bg).mean() * 100:.1f}% điểm")
    print(f"  nền bị giữ: {(~bg & truth_bg).sum() / truth_bg.sum() * 100:.1f}%")
    body = ~truth_bg & ~tie
    print(f"  người bị xóa: {(bg & body).sum() / body.sum() * 100:.1f}%")
    print(f"  cà vạt bị xóa: {(bg & tie & ~truth_bg).sum() / (tie & ~truth_bg).sum() * 100:.1f}%")
new_bg = np.stack([0.95 - 0.4 * yy / H9, 0.55 - 0.2 * yy / H9, 0.3 + 0.3 * yy / H9], -1)
keyed = np.where(rules["H, S"][..., None], new_bg, frame)
