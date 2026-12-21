"""XLA-30: Mô hình suy giảm và các loại nhiễu (giáo trình mục 4.2.1-4.2.2, tr.113-123).

Mô hình g = h * f + eta (4.19), G = HF + N (4.20), các hàm mật độ nhiễu (4.21)-(4.34),
nhiễu tuần hoàn (tr.120-121) và ước lượng tham số nhiễu từ một vùng phẳng (4.35)-(4.36).
Ảnh thử hai mức xám là ảnh tự vẽ, cùng ý với Hình 4.29 của sách.
"""

from __future__ import annotations

from math import pi, sqrt
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
camera = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L")).astype(float)


def test_image(n: int = 256, dark: float = 70.0, light: float = 150.0) -> np.ndarray:
    """Ảnh hai mức: nền sáng, một hình tròn và một thân chữ nhật tối."""
    y, x = np.mgrid[0:n, 0:n]
    f = np.full((n, n), light)
    f[(x - n / 2) ** 2 + (y - 0.36 * n) ** 2 <= (0.22 * n) ** 2] = dark
    f[(np.abs(x - n / 2) <= 0.1 * n) & (y >= 0.36 * n) & (y <= 0.86 * n)] = dark
    return f


def add_noise(f: np.ndarray, eta: np.ndarray) -> np.ndarray:
    return np.clip(f + eta, 0, 255)


def impulse(f: np.ndarray, Pa: float, Pb: float, rng: np.random.Generator, a: float = 0, b: float = 255) -> np.ndarray:
    """(4.25): mỗi điểm thành a với xác suất Pa, thành b với xác suất Pb, còn lại giữ nguyên."""
    u = rng.random(f.shape)
    g = f.copy()
    g[u < Pa] = a
    g[(u >= Pa) & (u < Pa + Pb)] = b
    return g


# === SNIPPET: model | Mô hình (4.19)-(4.20) trên 6 điểm ===
f = np.array([0, 0, 9, 9, 9, 0], dtype=float)
h = np.array([1, 1, 0, 0, 0, 1]) / 3  # trung bình 3 điểm, h(0), h(1) và h(-1) ở cuối mảng
eta = np.array([1, 0, -1, 0, 2, -2], dtype=float)
hf = np.real(np.fft.ifft(np.fft.fft(h) * np.fft.fft(f)))  # tích chập vòng
g = hf + eta
print("h * f =", np.round(hf, 6).tolist())
print("g     =", np.round(g, 6).tolist())
G, H, F, N = (np.fft.fft(v) for v in (g, h, f, eta))
print("G = HF + N:", bool(np.allclose(G, H * F + N)))
print("H(u)  =", [round(float(v), 4) for v in H.real])

# === SNIPPET: pdf | Trung bình và phương sai: công thức và mẫu ===
rng = np.random.default_rng(30)
n = 200_000
models = {
    # tên: (mẫu, trung bình theo công thức, phương sai theo công thức)
    "Gaussian": (rng.normal(0, 12, n), 0.0, 144.0),  # z̄ = 0, σ = 12
    "Rayleigh": (rng.rayleigh(sqrt(800 / 2), n), 0 + sqrt(pi * 800 / 4), 800 * (4 - pi) / 4),  # a = 0, b = 800
    "Gamma": (rng.gamma(4, 1 / 0.2, n), 4 / 0.2, 4 / 0.2**2),  # a = 0,2, b = 4
    "lũy thừa": (rng.exponential(1 / 0.05, n), 1 / 0.05, 1 / 0.05**2),  # a = 0,05
    "uniform": (rng.uniform(-20, 20, n), 0.0, 40**2 / 12),  # a = -20, b = 20
}
print("công thức ≈ mẫu")
for name, (z, m, v) in models.items():
    print(f"{name}: TB {m:.2f} ≈ {z.mean():.2f}, PS {v:.2f} ≈ {z.var():.2f}")

# === SNIPPET: image | Cộng nhiễu vào ảnh hai mức ===
f2 = test_image()
dark = f2 == 70
rng = np.random.default_rng(4)
noisy = {
    "Gaussian": add_noise(f2, rng.normal(0, 12, f2.shape)),
    "Rayleigh": add_noise(f2, rng.rayleigh(sqrt(800 / 2), f2.shape)),
    "Gamma": add_noise(f2, rng.gamma(4, 1 / 0.2, f2.shape)),
    "lũy thừa": add_noise(f2, rng.exponential(1 / 0.05, f2.shape)),
    "uniform": add_noise(f2, rng.uniform(-20, 20, f2.shape)),
    "muối tiêu": impulse(f2, 0.05, 0.05, rng),
}
print(f"ảnh thử: nền 150 ({int((~dark).sum())} điểm), vật 70 ({int(dark.sum())} điểm)")
for name, g2 in noisy.items():
    print(f"{name}: nền TB {g2[~dark].mean():.2f}, σ {g2[~dark].std():.2f}; vật TB {g2[dark].mean():.2f}")

# === SNIPPET: impulse | Nhiễu muối tiêu đếm được ===
sp = noisy["muối tiêu"]
print("tỉ lệ điểm 0  :", round(float((sp == 0).mean()), 4))
print("tỉ lệ điểm 255:", round(float((sp == 255).mean()), 4))
print("điểm còn nguyên:", round(float((sp == f2).mean()), 4))

# === SNIPPET: periodic | Nhiễu tuần hoàn: hai sóng sin, bốn điểm sáng ===
M, N2 = camera.shape
y, x = np.mgrid[0:M, 0:N2]
waves = [(20, 20, 25.0), (8, -24, 20.0)]  # (u0, v0, biên độ)
pn = camera.copy()
for u0, v0, A in waves:
    pn += A * np.sin(2 * pi * (u0 * y / M + v0 * x / N2))
S = np.abs(np.fft.fft2(pn))
uu = np.fft.fftfreq(M, 1 / M).astype(int)[:, None]
vv = np.fft.fftfreq(N2, 1 / N2).astype(int)[None, :]
far = np.hypot(uu, vv) > 8  # bỏ vùng tần số thấp của chính ảnh
top = np.argsort(np.where(far, S, 0), axis=None)[::-1][:4]
peaks = sorted((int(uu[i // N2, 0]), int(vv[0, i % N2])) for i in top)
print("4 điểm lớn nhất ngoài bán kính 8:", peaks)
print("biên độ tại (20, 20):", round(float(S[20, 20])), " = 25 x 256 x 256 / 2 =", 25 * 256 * 256 // 2)

# === SNIPPET: estimate | Ước lượng tham số từ một vùng phẳng (4.35)-(4.36) ===


def stats(patch: np.ndarray) -> tuple[float, float, float]:
    z, count = np.unique(patch, return_counts=True)
    p = count / count.sum()  # lược đồ chuẩn hóa p(z_i)
    m = float((z * p).sum())  # (4.35)
    v = float(((z - m) ** 2 * p).sum())  # (4.36)
    skew = float(((z - m) ** 3 * p).sum() / v**1.5)
    return m, v, skew


S_box = (slice(8, 56), slice(8, 56))  # 48 x 48 điểm ở góc trên trái, toàn nền
for name in ("Gaussian", "Rayleigh"):
    m, v, sk = stats(noisy[name][S_box])
    print(f"{name}: z̄ = {m:.2f}, σ² = {v:.2f}, độ bất đối xứng {sk:.2f}")
m, v, _ = stats(noisy["Rayleigh"][S_box])
b = 4 * v / (4 - pi)  # từ (4.24)
a = m - sqrt(pi * b / 4)  # từ (4.23)
print(f"Rayleigh ước lượng: a = {a:.1f} (đúng: 150), b = {b:.0f} (đúng: 800)")

# === SNIPPET: exercise | Bài tự kiểm tra ===
z = np.array([52, 48, 50, 55, 45, 50, 47, 53, 50, 50], dtype=float)
print("câu 1: z̄ =", z.mean(), " σ² =", z.var())
m, v = 30.0, 100.0
b = 4 * v / (4 - pi)
print(f"câu 2: b = {b:.2f}, a = {m - sqrt(pi * b / 4):.2f}")
for N9 in (8, 9):
    Hu = (1 + 2 * np.cos(2 * pi * np.arange(N9) / N9)) / 3
    print(f"câu 3: N = {N9}, u có H(u) = 0:", [u for u in range(N9) if abs(Hu[u]) < 1e-12])
