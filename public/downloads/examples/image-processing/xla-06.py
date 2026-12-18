"""XLA-06: Biến đổi Fourier rời rạc (giáo trình tr.80-85, Phụ lục A tr.237-243).

Quy ước giống (A.10)-(A.11) và (A.15)-(A.16): biến đổi xuôi không chia, biến đổi ngược chia cho M
(hoặc MN), trùng với numpy.fft.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def fmt_c(z: complex) -> str:
    re, im = round(z.real, 4) + 0.0, round(z.imag, 4) + 0.0
    if im == 0:
        return f"{re:g}"
    if re == 0:
        return f"{im:g}j"
    return f"{re:g}{im:+g}j"


# === SNIPPET: dft1d | DFT một chiều tính đúng theo (A.10), so với numpy.fft ===
def dft(f: np.ndarray) -> np.ndarray:
    m = len(f)
    x = np.arange(m)
    return np.array([np.sum(f * np.exp(-2j * np.pi * u * x / m)) for u in range(m)])


def idft(big_f: np.ndarray) -> np.ndarray:
    m = len(big_f)
    u = np.arange(m)
    return np.array([np.sum(big_f * np.exp(2j * np.pi * u * x / m)) for x in range(m)]) / m


# === SNIPPET: neighbours | Bài 3.10: trung bình 4 hàng xóm và hàm H(u, v) tương ứng ===
def four_neighbour_mean(f: np.ndarray) -> np.ndarray:
    """Biên vòng (ảnh coi như lặp tuần hoàn), đúng giả thiết của DFT."""
    return (np.roll(f, 1, 0) + np.roll(f, -1, 0) + np.roll(f, 1, 1) + np.roll(f, -1, 1)) / 4


def four_neighbour_h(m: int, n: int) -> np.ndarray:
    u = np.arange(m)[:, None]
    v = np.arange(n)[None, :]
    return (np.cos(2 * np.pi * u / m) + np.cos(2 * np.pi * v / n)) / 2


def main() -> None:
    print("=== 1. DFT của f = [1, 3, 5, 3] ===")
    f = np.array([1, 3, 5, 3], dtype=float)
    big_f = dft(f)
    print("F(u) =", ", ".join(fmt_c(z) for z in big_f))
    print("numpy.fft khớp:", np.allclose(big_f, np.fft.fft(f)))
    print("Biến đổi ngược:", np.round(idft(big_f).real, 6).tolist())
    print("|F(u)| =", np.round(np.abs(big_f), 4).tolist())

    print("=== 2. DFT của f = [2, 3, 4, 4] ===")
    g = np.array([2, 3, 4, 4], dtype=float)
    big_g = dft(g)
    print("F(u) =", ", ".join(fmt_c(z) for z in big_g))
    print("|F(u)| =", np.round(np.abs(big_g), 4).tolist())
    print("Pha (độ) =", np.round(np.degrees(np.angle(big_g)), 2).tolist())

    print("=== 3. Dịch f đi một mẫu chỉ đổi pha ===")
    shifted = np.roll(g, 1)
    print("f dịch =", shifted.tolist())
    print("|F| không đổi:", np.allclose(np.abs(np.fft.fft(shifted)), np.abs(big_g)))
    print("Pha mới (độ) =", np.round(np.degrees(np.angle(np.fft.fft(shifted))), 2).tolist())

    print("=== 4. Ảnh 2D: F(0, 0) và đối xứng liên hợp ===")
    img = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L"), dtype=float)
    spec = np.fft.fft2(img)
    print(f"F(0,0) = {spec[0, 0].real:.0f}, tổng điểm ảnh = {img.sum():.0f}, trung bình = {img.mean():.2f}")
    m, n = img.shape
    sym = all(np.isclose(spec[u, v], np.conj(spec[(-u) % m, (-v) % n])) for u, v in [(3, 5), (10, 200), (100, 7)])
    print("F(u, v) = F*(-u, -v):", sym)
    energy = np.abs(spec) ** 2
    uu = np.minimum(np.arange(m), m - np.arange(m))[:, None]
    vv = np.minimum(np.arange(n), n - np.arange(n))[None, :]
    print(f"  Riêng F(0,0) chiếm {100 * energy[0, 0] / energy.sum():.2f}% năng lượng")
    for r in (5, 20, 50):
        share = energy[np.hypot(uu, vv) <= r].sum() / energy.sum()
        print(f"  Năng lượng trong bán kính {r:2d} quanh gốc: {100 * share:.2f}%")

    print("=== 5. Nhân với (-1)^(x+y) dời gốc phổ về giữa ===")
    x = np.arange(m)[:, None]
    y = np.arange(n)[None, :]
    centred = np.fft.fft2(img * (-1.0) ** (x + y))
    print("Khớp với fftshift:", np.allclose(centred, np.fft.fftshift(spec)))

    print("=== 6. Bài 3.6, 3.7, 3.9 trên ma trận 4 x 4 ===")
    a = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], dtype=float)
    fa = np.fft.fft2(a)
    print("H = 3: ảnh nhân 3:", np.allclose(np.fft.ifft2(3 * fa).real, 3 * a))
    conj_back = np.fft.ifft2(np.conj(fa)).real
    print("Liên hợp phức rồi biến đổi ngược:")
    print(np.round(conj_back).astype(int))
    uu4 = np.arange(4)[:, None]
    vv4 = np.arange(4)[None, :]
    phase = np.exp(-2j * np.pi * (uu4 * 1 + vv4 * 2) / 4)
    print("Nhân với e^{-i2pi(u*1 + v*2)/4}:")
    print(np.round(np.fft.ifft2(fa * phase).real).astype(int))

    print("=== 7. Bài 3.10 ===")
    h = four_neighbour_h(m, n)
    via_freq = np.fft.ifft2(np.fft.fft2(img) * h).real
    print("Lọc trong miền tần số khớp miền không gian:", np.allclose(via_freq, four_neighbour_mean(img)))
    print(f"H(0, 0) = {h[0, 0]:.1f}, H(M/2, N/2) = {h[m // 2, n // 2]:.1f}")

    print("=== 8. Số phép tính: DFT trực tiếp M^2, FFT M log2 M ===")
    for size in (256, 1024):
        print(f"  M = {size}: {size**2} so với {int(size * np.log2(size))}")


if __name__ == "__main__":
    main()
