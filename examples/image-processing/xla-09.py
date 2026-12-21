"""XLA-09: Hàm suy giảm, lọc ngược và lọc Wiener (giáo trình mục 4.2.4, tr.140-147).

Mô hình tuyến tính, bất biến vị trí (4.56)-(4.62), ước lượng hàm suy giảm (4.63)-(4.66),
lọc ngược (4.67)-(4.68), lọc Wiener (4.69)-(4.71) và lọc bình phương tối thiểu có ràng buộc (4.72)-(4.76).
Nhiễu được sinh bằng cùng bộ sinh số ngẫu nhiên với mô phỏng trên web, nên số liệu trùng nhau.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
img = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L"), dtype=float)
M, N = img.shape


def mulberry32(seed: int):
    """Bản Python của bộ sinh số mulberry32 dùng trong src/sims/math/image.ts."""
    state = seed & 0xFFFFFFFF

    def imul(a: int, b: int) -> int:
        return (a * b) & 0xFFFFFFFF

    def rnd() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rnd


def gaussian_noise(shape: tuple[int, int], sigma: float, seed: int = 23) -> np.ndarray:
    rnd = mulberry32(seed)
    out = np.empty(shape[0] * shape[1])
    for i in range(out.size):
        u1 = max(rnd(), 1e-12)
        u2 = rnd()
        out[i] = sigma * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    return out.reshape(shape)


def distance(m: int, n: int) -> np.ndarray:
    """D(u, v) tới tâm phổ, đặt theo thứ tự của fft2 (tâm ở góc), nên không cần dời tâm."""
    uu = np.minimum(np.arange(m), m - np.arange(m))[:, None]
    vv = np.minimum(np.arange(n), n - np.arange(n))[None, :]
    return np.hypot(uu, vv)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


D = distance(M, N)
noise2 = gaussian_noise((M, N), 2.0)


# === SNIPPET: linear | Tuyến tính và bất biến vị trí, thử trên một dãy 8 điểm ===
def blur1d(f: np.ndarray) -> np.ndarray:
    """g[i] = 0,25 f[i-1] + 0,5 f[i] + 0,25 f[i+1], quấn vòng ở hai đầu."""
    return 0.25 * np.roll(f, 1) + 0.5 * f + 0.25 * np.roll(f, -1)


f1 = np.array([0, 0, 8, 0, 0, 0, 0, 0], dtype=float)
f2 = np.array([0, 4, 4, 4, 0, 0, 0, 0], dtype=float)
print("H[f1] =", blur1d(f1).tolist())
print("H[f2] =", blur1d(f2).tolist())
print("H[2 f1 + 3 f2] = 2 H[f1] + 3 H[f2]:", bool(np.allclose(blur1d(2 * f1 + 3 * f2), 2 * blur1d(f1) + 3 * blur1d(f2))))
print("dời f1 đi 3 rồi làm nhòe = làm nhòe rồi dời 3:", bool(np.allclose(blur1d(np.roll(f1, 3)), np.roll(blur1d(f1), 3))))
sat = lambda f: np.minimum(blur1d(f), 5)  # cảm biến bão hòa ở mức 5
print("bão hòa: H[2 f1] =", sat(2 * f1).tolist(), "| 2 H[f1] =", (2 * sat(f1)).tolist())


# === SNIPPET: model | Mô hình nhiễu động khí quyển (4.66) ===
def turbulence(d: np.ndarray, k: float) -> np.ndarray:
    return np.exp(-k * (d**2) ** (5 / 6))


def degrade(f: np.ndarray, h: np.ndarray, noise: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(f) * h).real + noise


for k in (0.001, 0.0025):
    vals = ", ".join(f"{v:.4f}" for v in turbulence(np.array([20.0, 50, 100]), k))
    g0 = degrade(img, turbulence(D, k), np.zeros_like(img))
    print(f"k = {k}: H tại D = 20, 50, 100 là {vals}; RMSE ảnh nhòe {rmse(g0, img):.2f}")
h = turbulence(D, 0.0025)
print(f"k = 0.0025: {100 * np.mean(h < 0.01):.2f}% số tần số có H < 0,01")
k_gauss = -math.log(turbulence(np.array([50.0]), 0.0025)[0]) / 50**2
print(f"Gaussian e^(-c D²) cùng giá trị tại D = 50 (c = {k_gauss:.6f}): H tại D = 20, 100 là "
      f"{math.exp(-k_gauss * 400):.4f}, {math.exp(-k_gauss * 10000):.4f}")


# === SNIPPET: impulse | Ước lượng H bằng thực nghiệm (4.65): chụp một xung sáng ===
dot = np.zeros((M, N))
dot[M // 2, N // 2] = 1.0
psf = degrade(dot, h, np.zeros_like(img))  # ảnh của xung cường độ 1, chính là h(x, y)
A = 255 / psf.max()  # xung sáng nhất mà ảnh chụp chưa bị bão hòa
sign = (-1.0) ** np.add.outer(np.arange(M), np.arange(N))  # bù việc xung nằm ở tâm thay vì ở góc
print(f"đỉnh của h = {psf.max():.5f}, nên xung sáng nhất có A = {A:.0f}")
for sigma, shots in ((0.0, 1), (2.0, 1), (2.0, 100)):
    g = A * psf + gaussian_noise((M, N), sigma / math.sqrt(shots), seed=41)
    H_est = (np.fft.fft2(g) * sign).real / A
    err = np.abs(H_est - h)
    print(f"σ = {sigma:g}, {shots} lần chụp: sai số trung bình {err.mean():.4f}, "
          f"{100 * np.mean(err > h):.1f}% số tần số có sai số lớn hơn chính H")


# === SNIPPET: one_freq | Lọc ngược tại một tần số: G = H F + N ===
big_f, big_n = 100.0, 2.0
for hv in (1.0, 0.5, 0.1, 0.01):
    gv = hv * big_f + big_n
    print(f"H = {hv:<4}: G = {gv:6.2f}, lọc ngược cho {gv / hv:7.2f} (sai {gv / hv - big_f:6.2f})")


# === SNIPPET: inverse | Lọc ngược (4.67) trên ảnh ===
def inverse_filter(g: np.ndarray, h: np.ndarray, radius: float | None = None) -> np.ndarray:
    ratio = np.fft.fft2(g) / h
    if radius is not None:
        ratio[D > radius] = 0  # chỉ chia ở các tần số gần tâm
    return np.fft.ifft2(ratio).real


g_clean = degrade(img, h, np.zeros_like(img))
g_noisy = degrade(img, h, noise2)
print(f"không nhiễu: ảnh nhòe RMSE {rmse(g_clean, img):.2f}, lọc ngược RMSE {rmse(inverse_filter(g_clean, h), img):.2f}")
print(f"nhiễu σ = 2: ảnh nhòe RMSE {rmse(g_noisy, img):.2f}, lọc ngược RMSE {rmse(inverse_filter(g_noisy, h), img):.2f}")
for r in (40, 60, 70, 80, 100):
    print(f"  chỉ chia trong bán kính {r}: RMSE {rmse(inverse_filter(g_noisy, h, r), img):.2f}")


# === SNIPPET: gain | Hệ số nhân của Wiener (4.71) so với 1/H, K = 0,01 ===
for hv in (1.0, 0.5, 0.1, 0.01):
    print(f"H = {hv:<4}: 1/H = {1 / hv:6.1f}, Wiener H/(H² + K) = {hv / (hv * hv + 0.01):5.2f}")


# === SNIPPET: wiener | Lọc Wiener với hằng số K (4.71) trên ảnh ===
def wiener(g: np.ndarray, h: np.ndarray, k: float | np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(g) * np.conj(h) / (np.abs(h) ** 2 + k)).real


for name, g in (("không nhiễu", g_clean), ("nhiễu σ = 2", g_noisy)):
    errs = ", ".join(f"K = {k:g}: {rmse(wiener(g, h, k), img):.2f}" for k in (1e-4, 1e-3, 1e-2, 1e-1))
    print(f"{name}: {errs}")


# === SNIPPET: full_wiener | Wiener đầy đủ (4.70) khi biết cả S_η và S_f ===
S_eta = np.abs(np.fft.fft2(noise2)) ** 2
S_f = np.abs(np.fft.fft2(img)) ** 2
best_k = min((10.0**e for e in np.arange(-5, 0.01, 0.25)), key=lambda k: rmse(wiener(g_noisy, h, k), img))
print(f"K hằng tốt nhất (thử 10^-5 đến 1, bước 10^0,25): K = {best_k:.4g}, RMSE {rmse(wiener(g_noisy, h, best_k), img):.2f}")
print(f"(4.70) với S_η/S_f thật ở từng tần số: RMSE {rmse(wiener(g_noisy, h, S_eta / S_f), img):.2f}")


# === SNIPPET: cls | Bình phương tối thiểu có ràng buộc (4.75)-(4.76) ===
p = np.zeros((M, N))
p[0, 0] = 4
p[0, 1] = p[1, 0] = p[0, -1] = p[-1, 0] = -1  # mặt nạ Laplace (4.76) bù 0 cho đủ M x N
P = np.fft.fft2(p)


def cls(g: np.ndarray, h: np.ndarray, gamma: float) -> np.ndarray:
    return np.fft.ifft2(np.conj(h) / (np.abs(h) ** 2 + gamma * np.abs(P) ** 2) * np.fft.fft2(g)).real


target = M * N * (2.0**2 + 0.0**2)  # ||η||² = MN(σ² + m²): chỉ cần độ lệch chuẩn và trung bình của nhiễu
lo, hi = -8.0, 2.0  # tìm log10 γ bằng chia đôi: phần dư ||g - H f̂||² tăng theo γ
for _ in range(60):
    mid = (lo + hi) / 2
    resid = float(np.sum((g_noisy - degrade(cls(g_noisy, h, 10**mid), h, np.zeros_like(img))) ** 2))
    lo, hi = (mid, hi) if resid < target else (lo, mid)
gamma = 10**lo
print(f"||η||² = {target:.0f} (thực tế {np.sum(noise2**2):.0f}); γ thỏa (4.74): {gamma:.3g}, RMSE {rmse(cls(g_noisy, h, gamma), img):.2f}")
for gm in (0.0, 1e-4, 1e-3, 1e-2):
    print(f"  γ = {gm:g}: RMSE {rmse(cls(g_noisy, h, gm), img):.2f}")
side = 512 * 512
print(f"ảnh 512 x 512: vectơ {side} phần tử, ma trận H có {side * side:.3g} phần tử, {side * side * 8 / 1e9:.0f} GB nếu mỗi số 8 byte")


# === SNIPPET: exercise | Bài tự kiểm tra ===
g1 = 0.2 * 50 + 3
print(f"bài 1: G = {g1:g}, lọc ngược {g1 / 0.2:g}, Wiener K = 0,04: {g1 * 0.2 / (0.04 + 0.04):g}")
Hs = np.linspace(0.001, 1, 100000)
print(f"bài 2: H/(H² + 0,04) lớn nhất bằng {np.max(Hs / (Hs**2 + 0.04)):.4f} tại H = {Hs[np.argmax(Hs / (Hs**2 + 0.04))]:.3f}")
print(f"bài 3: H = 120/500 = {120 / 500:g}")
fa = np.array([0, 0, 6, 6, 6, 0, 0, 0], dtype=float)
print("bài 4: H[fa] =", blur1d(fa).tolist())
