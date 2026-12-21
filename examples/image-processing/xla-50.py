"""XLA-50: Đọc thêm, biến đổi Fourier (giáo trình phụ lục A.1, tr.233-245).

Quy ước theo (A.10)-(A.11) và (A.15)-(A.16): biến đổi xuôi không chia, biến đổi ngược chia cho M
(hoặc MN), giống numpy.fft.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def dft(f) -> np.ndarray:
    """(A.10) tính thẳng theo định nghĩa, M^2 phép nhân."""
    f = np.asarray(f, dtype=float)
    M = len(f)
    x = np.arange(M)
    return np.array([np.sum(f * np.exp(-2j * np.pi * u * x / M)) for u in range(M)])


def fmt(z: complex) -> str:
    re, im = round(z.real, 4) + 0.0, round(z.imag, 4) + 0.0
    if im == 0:
        return f"{re:g}"
    return f"{re:g}{im:+g}i"


# === SNIPPET: box | Biến đổi Fourier liên tục của hàm box (A.3)-(A.4) ===
x = (np.arange(200_000) + 0.5) / 200_000 - 0.5  # 200 000 điểm giữa các ô nhỏ trên [-1/2, 1/2]
for u in [0, 0.5, 1, 1.5, 2, 2.5]:
    numeric = np.mean(np.exp(-2j * np.pi * u * x)).real  # độ dài khoảng bằng 1
    exact = 1.0 if u == 0 else np.sin(np.pi * u) / (np.pi * u)
    print(f"u = {u}: tích phân số {numeric:+.4f}, sin(πu)/(πu) = {exact:+.4f}")


# === SNIPPET: hand | DFT bốn mẫu tính tay theo (A.10) ===
f = [1, 3, 5, 3]
F = dft(f)
print("F(u) =", ", ".join(fmt(z) for z in F))
print("numpy.fft khớp:", bool(np.allclose(F, np.fft.fft(f))))
back = [float(np.sum(F * np.exp(2j * np.pi * np.arange(4) * xx / 4)).real / 4) for xx in range(4)]
print("biến đổi ngược (A.11):", [round(v, 6) + 0.0 for v in back])
print("3 - 2 cos(2πx/4):", [round(float(3 - 2 * np.cos(2 * np.pi * xx / 4)), 6) + 0.0 for xx in range(4)])


# === SNIPPET: polar | Biên độ, pha và dịch chuyển ===
g = [2, 3, 4, 4]
G = dft(g)
print("F(u) =", ", ".join(fmt(z) for z in G))
print("|F(u)| =", [round(float(v), 4) for v in np.abs(G)])
print("pha (độ) =", [round(float(v), 2) + 0.0 for v in np.degrees(np.angle(G))])
Gs = dft(np.roll(g, 1))  # [4, 2, 3, 4], dời sang phải một mẫu
print("dời một mẫu, |F| không đổi:", bool(np.allclose(np.abs(Gs), np.abs(G))))
print("pha mới (độ) =", [round(float(v), 2) + 0.0 for v in np.degrees(np.angle(Gs))])
print("đúng (A.27): nhân e^{-i2πu/4}:", bool(np.allclose(Gs, G * np.exp(-2j * np.pi * np.arange(4) / 4))))


# === SNIPPET: two_d | Hai chiều trên ảnh camera ===
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L")).astype(float)
F2 = np.fft.fft2(cam)
M, N = cam.shape
print(f"F(0,0) = {F2[0, 0].real:.0f}, tổng điểm ảnh = {cam.sum():.0f}, trung bình = {F2[0, 0].real / (M * N):.2f}")
u, v = 5, 17
print("F(u, v) bằng liên hợp của F(-u, -v):", bool(np.isclose(F2[u, v], np.conj(F2[-u, -v]))))
print("tách được: biến đổi từng hàng rồi từng cột:", bool(np.allclose(np.fft.fft(np.fft.fft(cam, axis=1), axis=0), F2)))


# === SNIPPET: center | Nhân (-1)^(x+y) để dời gốc phổ về giữa (A.20) ===
yy, xx = np.mgrid[0:M, 0:N]
Fc = np.fft.fft2(cam * (-1.0) ** (xx + yy))
print("khớp với fftshift:", bool(np.allclose(Fc, np.fft.fftshift(F2))))
print("F(0,0) giờ nằm ở", tuple(int(i) for i in np.unravel_index(np.argmax(np.abs(Fc)), Fc.shape)))


# === SNIPPET: linear | Phân phối với phép cộng, không với phép nhân (A.31)-(A.35) ===
rng = np.random.default_rng(3)
a, b = rng.random(8), rng.random(8)
print("F{2a + 3b} = 2F{a} + 3F{b}:", bool(np.allclose(np.fft.fft(2 * a + 3 * b), 2 * np.fft.fft(a) + 3 * np.fft.fft(b))))
print("F{a b} = F{a} F{b}:", bool(np.allclose(np.fft.fft(a * b), np.fft.fft(a) * np.fft.fft(b))))


# === SNIPPET: stripes | Sọc, co giãn và xoay (A.34), (A.36) ===
def peaks(img: np.ndarray) -> list[tuple[int, int]]:
    """Các điểm sáng của phổ, tính từ tâm, theo (hàng, cột)."""
    S = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean())))
    rows, cs = np.nonzero(S > 0.5 * S.max())
    return sorted((int(r) - img.shape[0] // 2, int(c) - img.shape[1] // 2) for r, c in zip(rows, cs))


n = 64
cols = np.arange(n)
for period in (16, 8):
    s = np.tile(np.cos(2 * np.pi * cols / period), (n, 1))  # sọc đứng, mỗi chu kỳ dài `period` điểm
    print(f"sọc đứng chu kỳ {period}: hai đỉnh phổ ở {peaks(s)}")
print(f"sọc chu kỳ 8 xoay 90°: hai đỉnh phổ ở {peaks(np.tile(np.cos(2 * np.pi * cols / 8), (n, 1)).T)}")


# === SNIPPET: periodic | Ảnh bị coi là tuần hoàn (A.37)-(A.38) ===
def dft_at(f, u: float) -> complex:
    f = np.asarray(f, dtype=float)
    return complex(np.sum(f * np.exp(-2j * np.pi * u * np.arange(len(f)) / len(f))))


k = [1, 3, 5, 3, 0, 2]  # M = 6
print("F(1) =", fmt(dft_at(k, 1)), "| F(1 + 6) =", fmt(dft_at(k, 7)), "| F(1 - 6) =", fmt(dft_at(k, -5)))
print(f"mép trên và mép dưới ảnh camera lệch nhau trung bình {np.abs(cam[0] - cam[-1]).mean():.1f} mức xám")
S = np.abs(np.fft.fftshift(np.fft.fft2(cam - cam.mean()))) ** 2
hann = np.outer(np.hanning(M), np.hanning(N))
Sw = np.abs(np.fft.fftshift(np.fft.fft2((cam - cam.mean()) * hann))) ** 2
cross = np.zeros_like(S, dtype=bool)
cross[M // 2, :] = True
cross[:, N // 2] = True
print(f"năng lượng nằm trên hai trục của phổ: {S[cross].sum() / S.sum():.1%}; nhân cửa sổ Hann trước: {Sw[cross].sum() / Sw.sum():.1%}")


# === SNIPPET: fft_split | Ý tưởng FFT: tách mẫu chẵn và mẫu lẻ (A.45)-(A.48) ===
h = np.array([1, 3, 5, 3, 0, 2, 4, 6], dtype=float)
K = len(h) // 2
E, O = np.fft.fft(h[0::2]), np.fft.fft(h[1::2])  # hai DFT dài K
W = np.exp(-2j * np.pi * np.arange(K) / (2 * K))
first, second = E + W * O, E - W * O  # F(u) và F(u + K), u = 0..K-1
print("ghép hai nửa bằng DFT dài 8:", bool(np.allclose(np.concatenate([first, second]), np.fft.fft(h))))


# === SNIPPET: fft_count | Số phép tính: M^2 và M log2 M ===
def counts(n: int) -> tuple[int, int]:
    """Đệ quy ở tr.244-245: m(n) = 2m(n-1) + 2^(n-1), a(n) = 2a(n-1) + 2^n."""
    m = a = 0
    for k in range(1, n + 1):
        m, a = 2 * m + 2 ** (k - 1), 2 * a + 2**k
    return m, a


for n in (2, 10, 13, 15):
    M_ = 2**n
    m, a = counts(n)
    print(f"M = {M_}: nhân {m} = M log2(M)/2 là {m == M_ * n // 2}, cộng {a}; lợi thế M/log2 M = {M_ / n:.0f} lần")


# === SNIPPET: exercise | Bài tự kiểm tra ===
q = [4, 2, 0, 2]
Q = dft(q)
print("F(u) =", ", ".join(fmt(z) for z in Q))
print("2 + 2 cos(2πx/4):", [round(float(2 + 2 * np.cos(2 * np.pi * xx / 4)), 6) + 0.0 for xx in range(4)])
Qs = dft(np.roll(q, 1))
print("dời một mẫu:", ", ".join(fmt(z) for z in Qs))
print("M = 4096: tính thẳng", 4096**2, "phép nhân, FFT", 4096 * 12 // 2)
