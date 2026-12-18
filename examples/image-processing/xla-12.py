"""XLA-12: Phân vùng ảnh bằng ngưỡng (giáo trình tr.194-198).

Ngưỡng A chia mức xám thành nhóm tối (0..A) và nhóm sáng (A+1..255) như (6.35)-(6.36).
Độ lệch nội nhóm (6.42) được tính cho mọi A, chọn A nhỏ nhất làm ngưỡng.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]


def within_variance(hist: np.ndarray) -> np.ndarray:
    """sigma_w^2(A) theo (6.35)-(6.42) cho mọi A; nan khi một nhóm rỗng."""
    levels = np.arange(len(hist))
    p = hist / hist.sum()                                    # (6.37)
    out = np.full(len(hist), np.nan)
    for a in range(len(hist) - 1):
        po, pb = p[: a + 1].sum(), p[a + 1:].sum()          # (6.35), (6.36)
        if po == 0 or pb == 0:
            continue
        mo = (levels[: a + 1] * p[: a + 1]).sum() / po       # (6.38)
        mb = (levels[a + 1:] * p[a + 1:]).sum() / pb         # (6.40)
        vo = (((levels[: a + 1] - mo) ** 2) * p[: a + 1]).sum() / po   # (6.39), tổng từ 0 đến A
        vb = (((levels[a + 1:] - mb) ** 2) * p[a + 1:]).sum() / pb     # (6.41)
        out[a] = vo * po + vb * pb                           # (6.42)
    return out


def between_variance(hist: np.ndarray) -> np.ndarray:
    """P_o P_b (mu_o - mu_b)^2: phần còn lại của phương sai toàn ảnh."""
    levels = np.arange(len(hist))
    p = hist / hist.sum()
    out = np.full(len(hist), np.nan)
    for a in range(len(hist) - 1):
        po, pb = p[: a + 1].sum(), p[a + 1:].sum()
        if po == 0 or pb == 0:
            continue
        mo = (levels[: a + 1] * p[: a + 1]).sum() / po
        mb = (levels[a + 1:] * p[a + 1:]).sum() / pb
        out[a] = po * pb * (mo - mb) ** 2
    return out


# === SNIPPET: hand | Tính tay trên lược đồ 8 mức ===
hist = np.array([3, 7, 5, 1, 2, 6, 8, 4])
print("=== 1. Ảnh 6 x 6, mức xám 0..7 ===")
print("H(i):", hist.tolist(), " N =", int(hist.sum()))
w = within_variance(hist)
b = between_variance(hist)
total = float(((np.arange(8) - (np.arange(8) * hist).sum() / hist.sum()) ** 2 * hist).sum() / hist.sum())
for a in range(7):
    po = hist[: a + 1].sum() / hist.sum()
    print(f"A = {a}: P_o = {po:.4f}  sigma_w^2 = {w[a]:.4f}  sigma_B^2 = {b[a]:.4f}  tổng = {w[a] + b[a]:.4f}")
print(f"phương sai toàn ảnh = {total:.4f}")
print("A tốt nhất =", int(np.nanargmin(w)))


# === SNIPPET: disk | Ảnh thử: đĩa sáng trên nền tối, thêm nhiễu ===
def gaussian_noise(shape: tuple[int, int], sigma: float, seed: int = 23) -> np.ndarray:
    """Cùng bộ sinh số (mulberry32 và Box-Muller) với hình tương tác."""
    state = seed
    out = np.empty(shape[0] * shape[1])

    def rnd() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    for i in range(out.size):
        u1 = max(rnd(), 1e-12)
        out[i] = sigma * np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * rnd())
    return out.reshape(shape)


def to_byte(x: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(x + 0.5), 0, 255)


r, c = np.mgrid[0:256, 0:256]
truth = (r - 128) ** 2 + (c - 128) ** 2 <= 70 ** 2
clean = np.where(truth, 160.0, 90.0)
print("\n=== 2. Đĩa 160 trên nền 90, đĩa chiếm", f"{100 * truth.mean():.2f}% ảnh ===")


def report(label: str, img: np.ndarray) -> None:
    h = np.bincount(img.astype(int).ravel(), minlength=256)
    a = int(np.nanargmin(within_variance(h)))
    err = ((img > a) != truth).mean()
    print(f"{label}: A tốt nhất = {a}, phân sai {100 * err:.2f}% điểm ảnh")


for sigma in (10, 25, 40):
    noisy = to_byte(clean + gaussian_noise(clean.shape, sigma))
    report(f"nhiễu sigma = {sigma}", noisy)
    smooth = to_byte(ndimage.correlate(noisy, np.ones((5, 5)) / 25, mode="nearest"))
    report(f"  làm mượt trung bình 5 x 5 rồi mới tách", smooth)


# === SNIPPET: coins | Ảnh đồng xu ===
coins = np.asarray(Image.open(ROOT / "public/images/xla/coins.png").convert("L"))
h = np.bincount(coins.ravel(), minlength=256)
w = within_variance(h)
a = int(np.nanargmin(w))
print("\n=== 3. Ảnh đồng xu 320 x 252 ===")
print("A tốt nhất =", a, f" sigma_w^2 = {w[a]:.2f}", f" điểm sáng hơn A: {100 * (coins > a).mean():.2f}%")
for t in (80, 106, 140):
    labels, n = ndimage.label(coins > t)
    print(f"A = {t}: {n} vùng sáng liên thông 4 phía")


# === SNIPPET: check | Kiểm tra đáp án các bài tự làm ===
print("\n=== 4. Đáp án bài tự làm ===")
h1 = np.array([4, 6, 2, 0, 1, 3, 6, 2])
w1 = within_variance(h1)
print("Bài 1: sigma_w^2 =", [round(float(v), 4) for v in w1[:7]])
print("Bài 1: A tốt nhất =", int(np.nanargmin(w1)))
noise40 = gaussian_noise(clean.shape, 40)
inside = ~ndimage.binary_dilation(truth, iterations=3) & (r > 4) & (r < 251) & (c > 4) & (c < 251)
smoothed_noise = ndimage.correlate(noise40, np.ones((5, 5)) / 25, mode="nearest")
print(f"Bài 3: độ lệch chuẩn của nhiễu trên nền: trước {noise40[inside].std():.2f}, sau trung bình 5 x 5 {smoothed_noise[inside].std():.2f}")
