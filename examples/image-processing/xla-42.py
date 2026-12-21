"""XLA-42: Bài tập chương 6 (giáo trình tr.199-200), mỗi bài một bài tương tự với số liệu riêng.

Quy ước như các bài chương 6: x là cột (tăng sang phải), y là hàng (tăng xuống dưới), biên lặp lại
(tr.62). Đạo hàm theo (6.4), (6.5): hiệu tiến f(x + 1) - f(x). Cửa sổ Prewitt (6.15), (6.16),
Sobel (6.19), (6.20), Laplace L4 (6.28) và L8 (6.30) như trong các bài Roberts, Prewitt và Sobel,
Toán tử la bàn và Laplace.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "public" / "images" / "xla"

PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float)  # (6.15)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)  # (6.19)
L4 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=float)  # (6.28)
L8 = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=float)  # (6.30)


def corr(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return ndimage.correlate(img.astype(float), k, mode="nearest")


def show(rows: np.ndarray, indent: str = "  ") -> None:
    for row in rows:
        print(indent + " ".join(f"{int(v):3d}" for v in row))


# === SNIPPET: bt61 | Bài 6.1: Laplace từ hai đạo hàm bậc hai ===
d2x = np.zeros((3, 3))
d2x[1] = [1, -2, 1]                                  # (6.3) theo x
lap = d2x + d2x.T                                    # cộng thêm (6.3) theo y
print("d2/dx2 + d2/dy2 cho cửa sổ:")
show(lap)
print("bằng -L4 (6.28):", bool(np.array_equal(lap, -L4)))
I = np.array([[1, 1, 1, 5], [1, 1, 5, 5], [1, 5, 5, 5], [5, 5, 5, 6]], dtype=float)
print("L4 * I, biên lặp lại:")
show(corr(I, L4))
print("L8 * I, biên lặp lại:")
show(corr(I, L8))


# === SNIPPET: bt62 | Bài 6.2: Prewitt và Sobel với cạnh nghiêng ===
def step_window(theta: float) -> np.ndarray:
    """Cạnh bậc thang qua tâm: 1 phía sáng, 0 phía tối, 0,5 nếu tâm điểm nằm đúng trên cạnh."""
    t = np.radians(theta)
    ys, xs = np.mgrid[-1:2, -1:2]
    s = np.round(xs * np.cos(t) + ys * np.sin(t), 9)
    return np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))


print("th: hướng gradient thật (độ)")
print("aP, aS: hướng Prewitt, Sobel tính ra")
print("th     aP     aS   |P|   |S|")
for theta in (0, 15, 30, 45, 60, 75, 90):
    w = step_window(theta)
    px, py = (w * PREWITT_X).sum(), (w * PREWITT_X.T).sum()
    sx, sy = (w * SOBEL_X).sum(), (w * SOBEL_X.T).sum()
    ap, as_ = np.degrees(np.arctan2(py, px)), np.degrees(np.arctan2(sy, sx))
    print(f"{theta:<3}{ap:6.1f} {as_:6.1f} {np.hypot(px, py):6.2f}{np.hypot(sx, sy):6.2f}")
for theta in (0, 15, 45):
    print(f"cửa sổ {theta} độ:", " | ".join(" ".join(f"{v:g}" for v in row) for row in step_window(theta)))
same = all(np.array_equal(step_window(1), step_window(t)) for t in range(2, 45))
print("1..44 độ chung một cửa sổ:", same)


# === SNIPPET: bt63 | Bài 6.3: hàm lọc của hiệu tiến ===
M = 8
f = np.array([2, 2, 2, 6, 6, 6, 6, 2], dtype=float)
g = np.roll(f, -1) - f                               # f(x + 1) - f(x), x + 1 quay vòng
h = np.zeros(M)
h[0], h[-1] = -1, 1                                  # g = h tích chập vòng với f
H = np.fft.fft(h)
u = np.arange(M)
print("g =", " ".join(f"{int(v)}" for v in g))
print("G = H F:", bool(np.allclose(np.fft.fft(g), H * np.fft.fft(f))))
print("H(u) = e^(j2 pi u/8) - 1:", bool(np.allclose(H, np.exp(2j * np.pi * u / M) - 1)))
print("u   |H(u)|  2|sin(pi u/8)|")
for k in range(5):
    print(f"{k}   {abs(H[k]):.3f}   {2 * abs(np.sin(np.pi * k / M)):.3f}")


# === SNIPPET: bt64 | Bài 6.4: lọc thông cao nhiều lần ===
def highpass(kind: str, d: np.ndarray, d0: float, n: int = 2) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    if kind == "ideal":
        return (d > d0).astype(float)
    if kind == "butter":
        safe = np.where(d > 0, d, 1.0)
        return np.where(d > 0, 1 / (1 + (d0 / safe) ** (2 * n)), 0.0)
    return 1 - np.exp(-(d**2) / (2 * d0**2))


def half_point(kind: str, d0: float, k: int) -> float:
    """Khoảng cách D tại đó H(D)^k = 0,5."""
    target = 0.5 ** (1 / k)
    if kind == "butter":
        return d0 / (1 / target - 1) ** 0.25
    return d0 * np.sqrt(-2 * np.log(1 - target))


print("D0 = 40, D tại đó H^k = 0,5")
print("k   Butterworth  Gaussian")
for k in (1, 2, 4, 8):
    print(f"{k}   {half_point('butter', 40, k):11.1f}  {half_point('gauss', 40, k):8.1f}")
chart = np.asarray(Image.open(IMG / "fig" / "c4-fs-chart.png").convert("L")).astype(float)
S = chart.shape[0]
yy, xx = np.mgrid[0:S, 0:S]
D = np.hypot(yy - S / 2, xx - S / 2)


def apply(img: np.ndarray, H: np.ndarray, k: int) -> np.ndarray:
    return np.fft.ifft2(np.fft.ifftshift(H**k * np.fft.fftshift(np.fft.fft2(img)))).real


ideal1, ideal2 = apply(chart, highpass("ideal", D, 30), 1), apply(chart, highpass("ideal", D, 30), 2)
print(f"lý tưởng: 2 lần khác 1 lần {np.abs(ideal2 - ideal1).max():.6f}")
wide, thin = (slice(45, 105), slice(205, 245)), (slice(45, 105), slice(140, 175))
print("Gaussian D0 = 30, trung bình |g|")
print("k   sọc rộng  sọc mảnh")
for k in (1, 2, 4, 8):
    out = np.abs(apply(chart, highpass("gauss", D, 30), k))
    print(f"{k}   {out[wide].mean():8.1f}  {out[thin].mean():8.1f}")
h60 = float(highpass("gauss", 60, 30))
print(f"H(60) = {h60:.3f}, H(60)^8 = {h60 ** 8:.3f}")


# === SNIPPET: bt65 | Bài 6.5: ảnh lai ===
def gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")).astype(float)


astro = gray(IMG / "samples" / "astronaut.png")[22:122, 88:188]    # khuôn mặt, 100 x 100
cat = gray(IMG / "samples" / "chelsea.png")[0:239, 60:299]           # mặt mèo, 239 x 239
N = 256
low_src = np.asarray(Image.fromarray(astro.astype(np.uint8)).resize((N, N), Image.BICUBIC)).astype(float)
high_src = np.asarray(Image.fromarray(cat.astype(np.uint8)).resize((N, N), Image.BICUBIC)).astype(float)
Dh = np.hypot(*(np.mgrid[0:N, 0:N] - N / 2))
low = apply(low_src, 1 - highpass("gauss", Dh, 8), 1)               # thông thấp Gaussian, D0 = 8
high = apply(high_src, highpass("gauss", Dh, 24), 1)                # thông cao Gaussian, D0 = 24
hybrid = np.clip(low + high, 0, 255)


def shrink(img: np.ndarray, k: int) -> np.ndarray:
    """Thu nhỏ k lần bằng trung bình từng khối k x k, như nhìn từ xa."""
    n = img.shape[0] // k
    return img[: n * k, : n * k].reshape(n, k, n, k).mean(axis=(1, 3))


print("độ lệch chuẩn của hai phần")
print("thu nhỏ  người   mèo")
for k in (1, 4, 8):
    print(f"{k} lần   {shrink(low, k).std():6.1f}  {shrink(high, k).std():5.1f}")


# === SNIPPET: bt66 | Bài 6.6: gradient của hình chữ nhật ===
R = np.zeros((8, 10))
R[2:6, 2:8] = 1                                      # hình chữ nhật cao 4, rộng 6, ở chính giữa
Gx = np.zeros_like(R)
Gy = np.zeros_like(R)
Gx[:, :-1] = R[:, 1:] - R[:, :-1]                    # (6.4), cột cuối: biên lặp lại cho 0
Gy[:-1, :] = R[1:, :] - R[:-1, :]                    # (6.5)
SIGN = {1: "+", -1: "-", 0: "."}
for name, G in (("Gx", Gx), ("Gy", Gy)):
    print(f"{name} (+ là 1, - là -1, . là 0):")
    for row in G.astype(int):
        print("  " + " ".join(SIGN[v] for v in row))
mask = (Gx != 0) | (Gy != 0)
ang = np.degrees(np.arctan2(Gy[mask], Gx[mask]))
mag = np.hypot(Gx[mask], Gy[mask])
print("hướng   số điểm  độ lớn")
for a in sorted(set(np.round(ang).astype(int).tolist())):
    sel = np.round(ang).astype(int) == a
    print(f"{a:5d}   {sel.sum():7d}  {mag[sel][0]:.3f}")
print("tổng:", int(mask.sum()), "điểm có gradient khác 0")
