"""XLA-09: Ước lượng hàm suy giảm và lọc Wiener (giáo trình tr.113-114, tr.140-147).

Mô hình G = H F + N (4.62), hàm suy giảm nhiễu động khí quyển (4.66),
lọc ngược (4.67)-(4.68) và lọc Wiener dạng xấp xỉ với hằng số K (4.71).
Nhiễu được sinh bằng cùng bộ sinh số ngẫu nhiên với mô phỏng trên web, nên số liệu trùng nhau.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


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
    uu = np.minimum(np.arange(m), m - np.arange(m))[:, None]
    vv = np.minimum(np.arange(n), n - np.arange(n))[None, :]
    return np.hypot(uu, vv)


# === SNIPPET: degrade | Mô hình suy giảm: nhiễu động khí quyển (4.66) cộng nhiễu Gaussian ===
def turbulence(d: np.ndarray, k: float) -> np.ndarray:
    return np.exp(-k * (d**2) ** (5 / 6))


def degrade(f: np.ndarray, h: np.ndarray, noise: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(f) * h).real + noise


# === SNIPPET: restore | Lọc ngược (4.67) và lọc Wiener với hằng số K (4.71) ===
def inverse_filter(g: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(g) / h).real


def wiener(g: np.ndarray, h: np.ndarray, k: float) -> np.ndarray:
    big_h2 = np.abs(h) ** 2
    return np.fft.ifft2(np.fft.fft2(g) * np.conj(h) / (big_h2 + k)).real


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main() -> None:
    print("=== 1. Một tần số: G = H F + N ===")
    big_f, big_n = 100.0, 2.0
    for h in (1.0, 0.5, 0.1, 0.01):
        g = h * big_f + big_n
        inv = g / h
        print(f"  H = {h:<4}: lọc ngược cho {inv:8.2f} (sai {inv - big_f:7.2f})", end="")
        for k in (0.01,):
            w = g * h / (h * h + k)
            print(f" | Wiener K = {k}: {w:7.2f}")

    print("=== 2. Hệ số nhân của Wiener so với 1/H, K = 0.01 ===")
    for h in (1.0, 0.5, 0.1, 0.01):
        print(f"  H = {h:<4}: 1/H = {1 / h:6.1f}, Wiener = {h / (h * h + 0.01):6.2f}")

    g1 = 0.2 * 50 + 3
    print(f"  Bài 1: G = {g1:g}, lọc ngược {g1 / 0.2:g}, Wiener K = 0.04: {g1 * 0.2 / (0.04 + 0.04):g}")

    img = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L"), dtype=float)
    m, n = img.shape
    h = turbulence(distance(m, n), 0.0025)
    print("=== 3. Nhiễu động k = 0.0025 trên ảnh camera ===")
    print(f"  H tại D = 0, 20, 50, 100: {', '.join(f'{v:.4g}' for v in turbulence(np.array([0.0, 20, 50, 100]), 0.0025))}")
    print(f"  Tỷ lệ tần số có H < 0,01: {100 * np.mean(h < 0.01):.2f}%")
    for sigma in (0.0, 2.0):
        g = degrade(img, h, gaussian_noise((m, n), sigma))
        print(f"  Nhiễu sigma = {sigma}: ảnh suy giảm RMSE {rmse(g, img):.2f}")
        print(f"    Lọc ngược: RMSE {rmse(inverse_filter(g, h), img):.2f}")
        for k in (1e-4, 1e-3, 1e-2, 1e-1):
            print(f"    Wiener K = {k:g}: RMSE {rmse(wiener(g, h, k), img):.2f}")


if __name__ == "__main__":
    main()
