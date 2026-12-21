"""XLA-28: Làm mượt trong miền tần số (giáo trình mục 4.1.1.4-4.1.1.6, tr.98-106).

Lọc thông thấp lý tưởng (4.5)-(4.6), chọn D0 theo năng lượng (4.7)-(4.8),
Butterworth (4.10), Gaussian (4.11)-(4.12). H viết với gốc tần số ở giữa, như sáu bước ở tr.81.
Ảnh thử c4-fs-chart.png do scripts/gen_xla_figures.py vẽ (hàm test_chart).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "public" / "images" / "xla"
chart = np.asarray(Image.open(IMG / "fig" / "c4-fs-chart.png").convert("L")).astype(float)
cam = np.asarray(Image.open(IMG / "camera.png").convert("L")).astype(float)
S = chart.shape[0]
yy, xx = np.mgrid[0:S, 0:S]


def lowpass(kind: str, D: np.ndarray, D0: float, n: int = 2) -> np.ndarray:
    if kind == "ideal":
        return (D <= D0).astype(float)  # (4.5)
    if kind == "butter":
        return 1 / (1 + (D / D0) ** (2 * n))  # (4.10)
    return np.exp(-(D**2) / (2 * D0**2))  # (4.12)


def freq_filter(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.ifftshift(H * np.fft.fftshift(np.fft.fft2(img)))).real


def spatial(H: np.ndarray) -> np.ndarray:
    """h(x, y): biến đổi ngược của H, chia cho giá trị ở tâm."""
    h = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(H)).real)
    return h / h.max()


# === SNIPPET: ideal | Bộ lọc lý tưởng (4.5)-(4.6) ===
D = np.sqrt((yy - S / 2) ** 2 + (xx - S / 2) ** 2)  # (4.6), tâm tại (M/2, N/2)
H = lowpass("ideal", D, 30)
print(f"ảnh {S} x {S}, D0 = 30: giữ {int(H.sum())} trong {S * S} hệ số ({H.mean():.2%})")
print("H tại tâm:", H[S // 2, S // 2], "| tại D = 30:", H[S // 2, S // 2 + 30], "| tại D = 31:", H[S // 2, S // 2 + 31])

# === SNIPPET: energy | Chọn D0 theo phần trăm năng lượng (4.7)-(4.8) ===
P = np.abs(np.fft.fftshift(np.fft.fft2(chart))) ** 2  # phổ năng lượng (A.19)
PT = P.sum()  # (4.7)
print(f"riêng thành phần một chiều F(0,0): {P[S // 2, S // 2] / PT:.2%}")
for r in (10, 30, 60):
    print(f"bán kính {r}: alpha = {100 * P[D <= r].sum() / PT:.2f}%")  # (4.8)

# === SNIPPET: ringing | Bóng mờ quanh cạnh ô vuông ===
sq = (slice(30, 120), slice(30, 120))  # ô vuông 200 trên nền 100, và một dải nền quanh nó
NAMES = {"ideal": "lý tưởng", "butter": "Butterworth n = 2", "gauss": "Gaussian"}
for kind in ("ideal", "butter", "gauss"):
    g = freq_filter(chart, lowpass(kind, D, 30))
    print(f"{NAMES[kind]}, D0 = 30: lớn nhất {g[sq].max():.1f} (gốc 200), nhỏ nhất {g[sq].min():.1f} (gốc 100)")

# === SNIPPET: dots | Chấm cách 8 điểm ứng với tần số 32 ===
print("tần số của lưới chấm:", S // 8)
for kind in ("ideal", "gauss"):
    h32 = float(lowpass(kind, np.array(32.0), 30))
    g = freq_filter(chart, lowpass(kind, D, 30))
    print(f"{NAMES[kind]}, D0 = 30: H(32) = {h32:.3f}, độ lệch chuẩn vùng chấm {g[150:222, 40:112].std():.1f}")
print(f"ảnh gốc: độ lệch chuẩn vùng chấm {chart[150:222, 40:112].std():.1f}")

# === SNIPPET: spatial | h(x, y) của bộ lọc lý tưởng ===
for D0 in (5, 10, 20, 40):
    h = spatial(lowpass("ideal", D, D0))
    row = h[S // 2, S // 2:]
    print(f"D0 = {D0:>2}: h âm lần đầu ở x = {int(np.argmax(row < 0)):>2}, nhỏ nhất {h.min():.3f} lần đỉnh")

# === SNIPPET: butterworth | Butterworth (4.10) theo bậc n ===
print("H tại D = D0:", float(lowpass("butter", np.array(10.0), 10)))
for n in (1, 2, 5, 20):
    h = spatial(lowpass("butter", D, 10, n))
    print(f"n = {n:>2}: h nhỏ nhất bằng {round(float(h.min()), 4) + 0.0} lần đỉnh")
g20 = freq_filter(chart, lowpass("butter", D, 30, 20))
gid = freq_filter(chart, lowpass("ideal", D, 30))
print(f"n = 20 so với lý tưởng, cùng D0 = 30: lệch trung bình {np.abs(g20 - gid).mean():.2f} mức xám")

# === SNIPPET: gauss | Gaussian (4.12) và lọc Gaussian trong miền điểm ảnh ===
print(f"H tại D = D0: {float(lowpass('gauss', np.array(20.0), 20)):.3f}, 1/sqrt(e) = {np.exp(-0.5):.3f}")
for D0 in (10, 20):
    sigma = S / (2 * np.pi * D0)
    a = freq_filter(cam, lowpass("gauss", D, D0))
    b = ndimage.gaussian_filter(cam, sigma, mode="wrap", truncate=8)
    print(f"D0 = {D0}: giống lọc Gaussian sigma = {sigma:.2f} trong miền điểm ảnh: {bool(np.abs(a - b).max() < 0.01)}")

# === SNIPPET: library | SciPy làm sẵn phép nhân với Gaussian ===
D0 = 20
sigma = S / (2 * np.pi * D0)
lib = np.fft.ifft2(ndimage.fourier_gaussian(np.fft.fft2(cam), sigma)).real
print("ndimage.fourier_gaussian khớp với (4.12):", bool(np.allclose(lib, freq_filter(cam, lowpass("gauss", D, D0)))))

# === SNIPPET: exercise | Bài tự kiểm tra ===
d = np.array(80.0)
for kind in ("ideal", "butter", "gauss"):
    print(f"D0 = 40, D = 80, {NAMES[kind]}: H = {float(lowpass(kind, d, 40)):.4f}")
print(f"ảnh 512 x 512, Gaussian D0 = 32: sigma trong miền điểm ảnh = {512 / (2 * np.pi * 32):.2f}")
for k in (3, 4):
    d = np.array(40.0 * k)
    print(f"D = {k} D0: Butterworth n = 2 cho {float(lowpass('butter', d, 40)):.4f}, Gaussian cho {float(lowpass('gauss', d, 40)):.4f}")
bars = (slice(45, 105), slice(140, 162))  # nhóm sọc rộng 2, chu kỳ 4
print(f"sọc chu kỳ 4, độ lệch chuẩn: gốc {chart[bars].std():.1f}", end="")
for kind in ("ideal", "gauss"):
    print(f", {NAMES[kind]} D0 = 60: {freq_filter(chart, lowpass(kind, D, 60))[bars].std():.1f}", end="")
print()
