"""XLA-12: Phân vùng ảnh bằng ngưỡng (giáo trình mục 6.2, tr.194-198).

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
print("w = sigma_w^2, B = sigma_B^2")
print("A  P_o     w       B       w + B")
for a in range(7):
    po = hist[: a + 1].sum() / hist.sum()
    print(f"{a}  {po:.4f}  {w[a]:.4f}  {b[a]:.4f}  {w[a] + b[a]:.4f}")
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


def best_threshold(img: np.ndarray) -> int:
    return int(np.nanargmin(within_variance(np.bincount(img.astype(int).ravel(), minlength=256))))


def error(img: np.ndarray, a: int) -> float:
    """Tỷ lệ điểm bị xếp sai so với hình đĩa thật (sáng hơn A là đĩa)."""
    return float(((img > a) != truth).mean())


r, c = np.mgrid[0:256, 0:256]
truth = (r - 128) ** 2 + (c - 128) ** 2 <= 70 ** 2
clean = np.where(truth, 160.0, 90.0)
noisy = {s: to_byte(clean + gaussian_noise(clean.shape, s)) for s in (10, 25, 40)}
smooth = {s: to_byte(ndimage.correlate(img, np.ones((5, 5)) / 25, mode="nearest")) for s, img in noisy.items()}
print("\n=== 2. Đĩa 160 trên nền 90 ===")
print(f"đĩa chiếm {100 * truth.mean():.2f}% ảnh")
print("A: theo sigma_w^2; A*: ít sai nhất")
print("sigma  A" + " " * 7 + "sai  A*" + " " * 6 + "sai")
for s, img in noisy.items():
    a = best_threshold(img)
    errs = [error(img, k) for k in range(256)]
    k = int(np.argmin(errs))
    print(f"{s:<5}  {a}  {100 * error(img, a):5.2f}%  {k}  {100 * errs[k]:5.2f}%")
print("làm mượt 5 x 5 rồi mới tách:")
print("sigma  A" + " " * 7 + "sai")
for s, img in smooth.items():
    a = best_threshold(img)
    print(f"{s:<5}  {a}  {100 * error(img, a):5.2f}%")


# === SNIPPET: three | Ba ngưỡng trên cùng một đĩa nhiễu ===
img = noisy[25]
print("\n=== Nhiễu sigma = 25, ba ngưỡng ===")
print("sót: điểm đĩa bị xếp vào nền")
print("thừa: điểm nền bị xếp vào đĩa")
for a in (100, best_threshold(img), 135):
    obj = img > a
    miss, extra = int((truth & ~obj).sum()), int((~truth & obj).sum())
    print(f"A = {a}: sót {miss}, thừa {extra}")
lo, hi = img[~truth], img[truth]
print(f"nền: {lo.min():.0f} đến {lo.max():.0f}")
print(f"đĩa: {hi.min():.0f} đến {hi.max():.0f}")


def parts(img: np.ndarray, a: int) -> tuple[float, float]:
    """P_o sigma_o^2 và P_b sigma_b^2, hai số hạng của (6.42)."""
    p = np.bincount(img.astype(int).ravel(), minlength=256) / img.size
    levels = np.arange(256)
    out = []
    for sl in (slice(0, a + 1), slice(a + 1, 256)):
        pk, lk = p[sl], levels[sl]
        mean = (lk * pk).sum() / pk.sum()
        out.append(float(((lk - mean) ** 2 * pk).sum()))
    return out[0], out[1]


print("hai số hạng của sigma_w^2:")
for a in (best_threshold(img), 135):
    dark, bright = parts(img, a)
    print(f"  A = {a}: tối {dark:.1f}, sáng {bright:.1f}")


# === SNIPPET: coins | Ảnh đồng xu ===
coins = np.asarray(Image.open(ROOT / "public/images/xla/coins.png").convert("L"))
h = np.bincount(coins.ravel(), minlength=256)
w = within_variance(h)
a = int(np.nanargmin(w))
print("\n=== 3. Ảnh đồng xu 320 x 252 ===")
print("A tốt nhất =", a)
print(f"sigma_w^2 = {w[a]:.2f}")
print(f"điểm sáng hơn A: {100 * (coins > a).mean():.2f}%")
print("số vùng sáng liên thông 4 phía:")
for t in (80, 106, 140):
    labels, n = ndimage.label(coins > t)
    print(f"  A = {t}: {n} vùng")


# === SNIPPET: check | Kiểm tra đáp án các bài tự làm ===
print("\n=== 4. Đáp án bài tự làm ===")
h1 = np.array([4, 6, 2, 0, 1, 3, 6, 2])
w1 = within_variance(h1)
print("Bài 1: sigma_w^2 theo A")
print("  " + " ".join(f"{float(v):.4f}" for v in w1[:4]))
print("  " + " ".join(f"{float(v):.4f}" for v in w1[4:7]))
print("Bài 1: A tốt nhất =", int(np.nanargmin(w1)))
noise40 = gaussian_noise(clean.shape, 40)
inside = ~ndimage.binary_dilation(truth, iterations=3) & (r > 4) & (r < 251) & (c > 4) & (c < 251)
smoothed_noise = ndimage.correlate(noise40, np.ones((5, 5)) / 25, mode="nearest")
print("Bài 3: độ lệch chuẩn nhiễu trên nền")
print(f"  trước: {noise40[inside].std():.2f}")
print(f"  sau trung bình 5 x 5: {smoothed_noise[inside].std():.2f}")
