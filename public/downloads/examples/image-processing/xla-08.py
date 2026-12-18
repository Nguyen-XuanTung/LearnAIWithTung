"""XLA-08: Lọc trong miền tần số (giáo trình tr.98-107, tr.137-139, tr.188-193).

Thông thấp lý tưởng (4.5), Butterworth (4.10), Gaussian (4.12); thông cao (6.31)-(6.34);
chặn dải lý tưởng (4.48). D(u, v) đo từ tâm phổ như (4.6).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def distance(m: int, n: int) -> np.ndarray:
    """D(u, v) theo (4.6), viết cho phổ chưa dời tâm: u và M - u là cùng một tần số."""
    uu = np.minimum(np.arange(m), m - np.arange(m))[:, None]
    vv = np.minimum(np.arange(n), n - np.arange(n))[None, :]
    return np.hypot(uu, vv)


# === SNIPPET: lowpass | Ba bộ lọc thông thấp và bộ lọc thông cao tương ứng ===
def ideal_lp(d: np.ndarray, d0: float) -> np.ndarray:
    return (d <= d0).astype(float)


def butterworth_lp(d: np.ndarray, d0: float, n: int) -> np.ndarray:
    return 1.0 / (1.0 + (d / d0) ** (2 * n))


def gaussian_lp(d: np.ndarray, d0: float) -> np.ndarray:
    return np.exp(-(d**2) / (2 * d0**2))


def highpass(h_lp: np.ndarray) -> np.ndarray:
    return 1.0 - h_lp


# === SNIPPET: apply | Lọc ảnh: biến đổi Fourier, nhân với H, biến đổi ngược ===
def apply_filter(img: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(img) * h).real


def ideal_bandreject(d: np.ndarray, d0: float, w: float) -> np.ndarray:
    return np.where((d >= d0 - w / 2) & (d <= d0 + w / 2), 0.0, 1.0)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main() -> None:
    print("=== 1. Giá trị H tại một số khoảng cách, D0 = 30 ===")
    d = np.array([0.0, 15, 30, 60, 90])
    print("  D           :", " ".join(f"{v:6.0f}" for v in d))
    print("  Lý tưởng    :", " ".join(f"{v:6.3f}" for v in ideal_lp(d, 30)))
    for n in (1, 2, 5):
        print(f"  Butterworth {n}:", " ".join(f"{v:6.3f}" for v in butterworth_lp(d, 30, n)))
    print("  Gaussian    :", " ".join(f"{v:6.3f}" for v in gaussian_lp(d, 30)))

    print("=== 2. Ví dụ một chiều: f = [1, 3, 5, 3], Butterworth D0 = 1, n = 1 ===")
    f = np.array([1, 3, 5, 3], dtype=float)
    big_f = np.fft.fft(f)
    du = np.minimum(np.arange(4), 4 - np.arange(4)).astype(float)
    h1 = butterworth_lp(du, 1.0, 1)
    print("  F =", np.round(big_f.real, 4).tolist(), " H =", np.round(h1, 4).tolist())
    print("  g =", np.round(np.fft.ifft(big_f * h1).real, 4).tolist())

    img = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L"), dtype=float)
    m, n = img.shape
    dd = distance(m, n)
    power = np.abs(np.fft.fft2(img)) ** 2

    print("=== 3. Tỷ lệ năng lượng alpha (4.8) giữ lại trong bán kính D0 ===")
    for d0 in (10, 30, 60, 100):
        print(f"  D0 = {d0:3d}: alpha = {100 * power[dd <= d0].sum() / power.sum():.2f}%")

    print("=== 4. Thông thấp trên ảnh camera, D0 = 30 ===")
    for name, h in [
        ("Lý tưởng", ideal_lp(dd, 30)),
        ("Butterworth n=2", butterworth_lp(dd, 30, 2)),
        ("Gaussian", gaussian_lp(dd, 30)),
    ]:
        out = apply_filter(img, h)
        print(f"  {name:16s}: RMSE so với ảnh gốc {rmse(out, img):.2f}")

    print("=== 5. Bóng mờ: lọc ảnh bậc thang 0 | 200, D0 = 20 ===")
    step = np.zeros((256, 256))
    step[:, 64:192] = 200.0
    for name, h in [
        ("Lý tưởng", ideal_lp(dd, 20)),
        ("Butterworth n=2", butterworth_lp(dd, 20, 2)),
        ("Butterworth n=5", butterworth_lp(dd, 20, 5)),
        ("Gaussian", gaussian_lp(dd, 20)),
    ]:
        row = apply_filter(step, h)[128]
        print(f"  {name:16s}: lớn nhất {row.max():6.2f}, nhỏ nhất {row.min():6.2f}")

    print("=== 6. Thông cao Gaussian D0 = 30 ===")
    hp = apply_filter(img, highpass(gaussian_lp(dd, 30)))
    print(f"  Trung bình ảnh ra {round(hp.mean(), 4) + 0.0:.4f}, khoảng [{hp.min():.1f}, {hp.max():.1f}]")

    print("=== 7. Nhiễu tuần hoàn và lọc chặn dải ===")
    x = np.arange(m)[:, None]
    y = np.arange(n)[None, :]
    noise = 40 * np.cos(2 * np.pi * (36 * x + 48 * y) / 256)
    noisy = img + noise
    print(f"  Tần số nhiễu (36, 48), bán kính {np.hypot(36, 48):.0f}")
    print(f"  RMSE ảnh nhiễu: {rmse(noisy, img):.2f}")
    cleaned = apply_filter(noisy, ideal_bandreject(dd, 60, 6))
    print(f"  Chặn dải D0 = 60, W = 6: RMSE {rmse(cleaned, img):.2f}")
    print(f"  Thông thấp Gaussian D0 = 30: RMSE {rmse(apply_filter(noisy, gaussian_lp(dd, 30)), img):.2f}")


if __name__ == "__main__":
    main()
