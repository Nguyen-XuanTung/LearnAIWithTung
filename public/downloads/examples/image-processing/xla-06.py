"""XLA-06: Biến đổi ảnh trong miền tần số (giáo trình mục 3.5, tr.80-85).

Sáu bước ở tr.81, ví dụ (3.31) ở tr.82, lọc thông thấp và thông cao ở tr.83-84,
định lý tích chập (3.32)-(3.36) ở tr.84-85. Chỉ số theo NumPy: u theo hàng, v theo cột.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L")).astype(float)
M, N = cam.shape
yy, xx = np.mgrid[0:M, 0:N]
sign = (-1.0) ** (xx + yy)


def six_steps(f: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, float]:
    """Sáu bước ở tr.81. H được viết với gốc tần số ở giữa, tại (M/2, N/2)."""
    F = np.fft.fft2(f * sign)  # bước 1 và 2
    G = H * F  # bước 3, công thức (3.30)
    g = np.fft.ifft2(G)  # bước 4
    return g.real * sign, float(np.abs(g.imag).max())  # bước 5 và 6


def centred_distance() -> np.ndarray:
    return np.sqrt((yy - M // 2) ** 2 + (xx - N // 2) ** 2)


# === SNIPPET: energy | Năng lượng của ảnh dồn ở tần số thấp ===
P = np.abs(np.fft.fftshift(np.fft.fft2(cam))) ** 2
D = centred_distance()
print(f"riêng F(0,0) chiếm {P[M // 2, N // 2] / P.sum():.2%} năng lượng")
for r in (5, 20, 50):
    print(f"trong bán kính {r} quanh tâm: {P[D <= r].sum() / P.sum():.2%}")


# === SNIPPET: steps | Sáu bước, kiểm tra với H = 1 ===
g, imag = six_steps(cam, np.ones((M, N)))
print("H = 1 trả lại đúng ảnh gốc:", bool(np.allclose(g, cam)))
print("phần ảo sau bước 4 chỉ là sai số làm tròn (nhỏ hơn 1e-9):", imag < 1e-9)
F_shift = np.fft.fftshift(np.fft.fft2(cam))
print("bước 1 và 2 cho cùng kết quả với fftshift:", bool(np.allclose(np.fft.fft2(cam * sign), F_shift)))


# === SNIPPET: zero_mean | Ví dụ (3.31): đưa giá trị trung bình về 0 ===
print(f"F(0,0)/MN = {np.fft.fft2(cam)[0, 0].real / (M * N):.4f}, trung bình ảnh = {cam.mean():.4f}")
H0 = np.ones((M, N))
H0[M // 2, N // 2] = 0
g0, _ = six_steps(cam, H0)
print(f"sau lọc: trung bình bằng 0 ({abs(g0.mean()) < 1e-9}), nhỏ nhất {g0.min():.2f}, lớn nhất {g0.max():.2f}")
print("bằng ảnh gốc trừ trung bình:", bool(np.allclose(g0, cam - cam.mean())))
print(f"{(g0 < 0).mean():.1%} số điểm âm, hiện lên màu đen nếu cắt về 0..255")


# === SNIPPET: lowhigh | Lọc thông thấp và thông cao Gaussian ===
D0 = 20
H_lp = np.exp(-(D**2) / (2 * D0**2))
H_hp = 1 - H_lp
lp, _ = six_steps(cam, H_lp)
hp, _ = six_steps(cam, H_hp)
print(f"D0 = {D0}: thông thấp giữ {np.sum(H_lp**2 * P) / P.sum():.2%} năng lượng")
print(f"trung bình: ảnh gốc {cam.mean():.2f}, thông thấp {lp.mean():.2f}, thông cao bằng 0 ({abs(hp.mean()) < 1e-9})")
print("thông thấp + thông cao = ảnh gốc:", bool(np.allclose(lp + hp, cam)))


# === SNIPPET: conv_theorem | Định lý tích chập (3.33) với cửa sổ trung bình 3 x 3 ===
k = np.ones((3, 3)) / 9
h = np.zeros((M, N))
h[:3, :3] = k
h = np.roll(h, (-1, -1), axis=(0, 1))  # đặt tâm cửa sổ ở gốc (0, 0)
via_fft = np.fft.ifft2(np.fft.fft2(cam) * np.fft.fft2(h)).real
print("bằng tích chập vòng (mode='wrap'):", bool(np.allclose(via_fft, ndimage.convolve(cam, k, mode="wrap"))))
direct = ndimage.convolve(cam, k, mode="constant", cval=0)
print("bằng tích chập thường ở phần trong ảnh:", bool(np.allclose(via_fft[1:-1, 1:-1], direct[1:-1, 1:-1])))
print(f"ở hàng đầu, lệch tới {np.abs(via_fft[0] - direct[0]).max():.1f} mức xám")


# === SNIPPET: wrap | Cửa sổ to, quên đệm thì mép bị trộn với mép đối diện ===
n = 21
ker = np.zeros((M, N))
ker[:n, :n] = 1 / n**2
ker = np.roll(ker, (-(n // 2), -(n // 2)), axis=(0, 1))
nopad = np.fft.ifft2(np.fft.fft2(cam) * np.fft.fft2(ker)).real
def fft_blur_padded(mode: str) -> np.ndarray:
    """Đệm thêm n điểm mỗi phía (bằng 0 hoặc lặp lại mép), lọc qua FFT rồi cắt lại."""
    Pd = np.pad(cam, n, mode=mode)
    kp = np.zeros_like(Pd)
    kp[:n, :n] = 1 / n**2
    kp = np.roll(kp, (-(n // 2), -(n // 2)), axis=(0, 1))
    return np.fft.ifft2(np.fft.fft2(Pd) * np.fft.fft2(kp)).real[n:-n, n:-n]


zero, edge = fft_blur_padded("constant"), fft_blur_padded("edge")
box = np.ones((n, n)) / n**2
print("đệm 0 rồi FFT bằng tích chập chèn 0:", bool(np.allclose(zero, ndimage.convolve(cam, box, mode="constant", cval=0))))
print("đệm lặp mép rồi FFT bằng tích chập lặp mép:", bool(np.allclose(edge, ndimage.convolve(cam, box, mode="nearest"))))
print(f"năm hàng trên cùng (bầu trời), trung bình: ảnh gốc {cam[:5].mean():.1f}")
print(f"  không đệm {nopad[:5].mean():.1f}, đệm 0 {zero[:5].mean():.1f}, đệm lặp mép {edge[:5].mean():.1f}")
print(f"năm hàng dưới cùng của ảnh gốc (thảm cỏ): {cam[-5:].mean():.1f}")


# === SNIPPET: cost | Khi nào lọc qua FFT rẻ hơn ===
side = 512
fft2_mul = side * side // 2 * int(np.log2(side * side))  # (MN/2) log2(MN) phép nhân cho một FFT hai chiều
for w in (3, 15, 31):
    direct_mul = side * side * w * w
    print(f"ảnh {side} x {side}, cửa sổ {w} x {w}: trượt cửa sổ {direct_mul:,} phép nhân, qua FFT khoảng {3 * fft2_mul + side * side:,}")


# === SNIPPET: exercise | Bài tự kiểm tra ===
f = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], dtype=float)
F = np.fft.fft2(f)
print("H = 0.5, hàng đầu của ảnh kết quả:", (np.fft.ifft2(0.5 * F).real.round(6) + 0.0).tolist()[0])
flip = np.fft.ifft2(np.conj(F)).real.round(6)
print("liên hợp phức của F cho f(-x, -y):", bool(np.array_equal(flip, f[(-np.arange(4)) % 4][:, (-np.arange(4)) % 4])))
print(flip.astype(int).tolist())
a, b = 1, 2
U, V = np.mgrid[0:4, 0:4]
moved = np.fft.ifft2(F * np.exp(-2j * np.pi * (U * a + V * b) / 4)).real.round(6)
print("nhân e^{-i2π(ua + vb)/4} với (a, b) = (1, 2) dời ảnh vòng:", bool(np.array_equal(moved, np.roll(f, (a, b), axis=(0, 1)))))
lr = np.zeros((8, 8))
lr[0, 1] = lr[0, -1] = 0.5  # trung bình hai điểm trái và phải
Hlr = np.fft.fft2(lr)
print("H(u, v) của trung bình trái phải bằng cos(2πv/8):", bool(np.allclose(Hlr, np.cos(2 * np.pi * np.mgrid[0:8, 0:8][1] / 8))))
