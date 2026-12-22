"""XLA-08: Tách cạnh trong miền tần số (giáo trình mục 6.1.5, tr.188-193).

Thông cao bằng 1 trừ thông thấp (6.31): lý tưởng (6.32), Butterworth (6.33), Gaussian (6.34).
H viết với gốc tần số ở giữa, như sáu bước ở tr.81. Ảnh thử c4-fs-chart.png là ảnh của bài
Làm mượt trong miền tần số, do scripts/gen_xla_figures.py vẽ.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "public" / "images" / "xla"
chart = np.asarray(Image.open(IMG / "fig" / "c4-fs-chart.png").convert("L")).astype(float)
cam = np.asarray(Image.open(IMG / "camera.png").convert("L")).astype(float)
S = chart.shape[0]
yy, xx = np.mgrid[0:S, 0:S]
D = np.sqrt((yy - S / 2) ** 2 + (xx - S / 2) ** 2)  # khoảng cách tới tâm phổ
NAMES = {"ideal": "lý tưởng", "butter": "Butterworth", "gauss": "Gaussian"}


def lowpass(kind: str, d: np.ndarray, d0: float, n: int = 2) -> np.ndarray:
    if kind == "ideal":
        return (d <= d0).astype(float)
    if kind == "butter":
        return 1 / (1 + (d / d0) ** (2 * n))
    return np.exp(-(d**2) / (2 * d0**2))


# === SNIPPET: highpass | Ba bộ lọc thông cao (6.32)-(6.34) ===
def highpass(kind: str, d: np.ndarray, d0: float, n: int = 2) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    if kind == "ideal":
        return (d > d0).astype(float)                         # (6.32)
    if kind == "butter":
        safe = np.where(d > 0, d, 1.0)
        return np.where(d > 0, 1 / (1 + (d0 / safe) ** (2 * n)), 0.0)  # (6.33), H(0) = 0
    return 1 - np.exp(-(d**2) / (2 * d0**2))                  # (6.34)


print("D0 = 40, Butterworth bậc 2")
print("D    lý tưởng  Butterworth  Gaussian")
for d in (0, 20, 40, 80):
    print(f"{d:<4} " + "  ".join(f"{float(highpass(k, d, 40)):8.3f}" for k in NAMES))
same = all(np.allclose(highpass(k, D, 40), 1 - lowpass(k, D, 40)) for k in NAMES)
print("đúng bằng 1 trừ thông thấp (6.31):", same)


def ints(values) -> str:
    """Làm tròn về số nguyên để in; -0 in thành 0."""
    return " ".join(str(int(round(float(v)))) if round(float(v)) != 0 else "0" for v in values)


def freq_filter(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Sáu bước ở tr.81, viết gọn: biến đổi, dời tâm, nhân H, dời lại, biến đổi ngược."""
    return np.fft.ifft2(np.fft.ifftshift(H * np.fft.fftshift(np.fft.fft2(img)))).real


# === SNIPPET: zero_mean | Ảnh ra có trung bình bằng 0 ===
g = freq_filter(chart, highpass("gauss", D, 30))
print(f"ảnh vào: trung bình {chart.mean():.2f}")
# round rồi cộng 0.0 để -0.0 (trung bình cỡ -1e-15 do làm tròn) in ra là 0.00 trên mọi máy
print(f"ảnh ra:  trung bình {round(g.mean(), 2) + 0.0:.2f}")
print(f"  nhỏ nhất {g.min():.1f}, lớn nhất {g.max():.1f}")
print("hàng 75, cột 37 đến 43:")
print("  vào:", ints(chart[75, 37:44]))
print("  ra: ", ints(g[75, 37:44]))

# === SNIPPET: ringing | Gợn quanh cạnh, ba bộ lọc cùng D0 = 30 ===
inner = (slice(45, 105), slice(45, 105))  # trong ô vuông, cách mép ít nhất 5 điểm
for kind in NAMES:
    g = freq_filter(chart, highpass(kind, D, 30))
    print(f"{NAMES[kind]}: gợn trong ô vuông {np.abs(g[inner]).max():.1f}")
    print("  hàng 75, cột 28-39:")
    print("  " + ints(g[75, 28:40]))

# === SNIPPET: spatial | h(x, y) của bộ lọc thông cao ===
for kind in NAMES:
    h = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(highpass(kind, D, 10))).real)
    off = h.copy()
    off[S // 2, S // 2] = 0                                  # bỏ điểm ở tâm, phần xung
    print(f"{NAMES[kind]}: h tâm {h[S // 2, S // 2]:.4f}")
    print(f"  ngoài tâm: dương/âm = {off.max() / -off.min():.3f}")

# === SNIPPET: cutoff | Tăng D0: còn lại chi tiết càng nhỏ ===
REGIONS = {"cạnh ô vuông": (slice(50, 100), slice(38, 42)), "sọc mảnh": (slice(45, 105), slice(140, 175)),
           "sọc rộng": (slice(45, 105), slice(205, 245)), "lưới chấm": (slice(150, 222), slice(40, 112))}
print("Gaussian, trung bình |g| từng vùng")
print("D0   cạnh  sọc mảnh  sọc rộng  chấm")
for d0 in (10, 30, 60):
    g = np.abs(freq_filter(chart, highpass("gauss", D, d0)))
    print(f"{d0:<4}" + "".join(f"{g[r].mean():6.1f}" if k == "cạnh ô vuông" else f"{g[r].mean():9.1f}"
                               for k, r in REGIONS.items()))

# === SNIPPET: exercise | Lời giải phần tự kiểm tra ===
print("câu 1:", " ".join(f"{float(highpass('butter', d, 20, 1)):.2f}" for d in (10, 20, 40)))
print(f"câu 2: H(30) = {float(highpass('gauss', 30, 30)):.3f}")
print(f"  H = 0,9 tại D = {np.sqrt(2 * 30**2 * np.log(10)):.1f}")
f = np.array([1, 3, 5, 3], dtype=float)
F = np.fft.fft(f)
print("câu 3: F =", ints(F.real))
F[0] = 0                                                      # bỏ u = 0, giữ mọi u khác
print("  bỏ u = 0:", ints(np.fft.ifft(F).real))
