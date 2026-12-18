"""XLA-02: Biến đổi điểm ảnh (giáo trình tr.65-67 và tr.107-110).

Ảnh âm tính (3.12), luật số mũ (3.13), phóng đại tương phản (4.13), tách ngưỡng (4.14)-(4.15).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
L = 256  # số mức xám, giá trị lớn nhất là L - 1 = 255

A = np.array([[10, 60, 120], [30, 200, 250], [90, 140, 180]], dtype=float)


def to_uint8(x: np.ndarray) -> np.ndarray:
    """Làm tròn nửa lên rồi kẹp vào [0, 255]."""
    return np.clip(np.floor(np.asarray(x) + 0.5), 0, L - 1).astype(int)


# === SNIPPET: negative_gamma | Ảnh âm tính và luật số mũ ===
def negative(f: np.ndarray) -> np.ndarray:
    return (L - 1) - f


def power_law(f: np.ndarray, gamma: float) -> np.ndarray:
    """s = c * f^gamma với c = (L-1)^(1-gamma), để 0 -> 0 và 255 -> 255."""
    c = (L - 1) ** (1 - gamma)
    return c * np.asarray(f, dtype=float) ** gamma


# === SNIPPET: stretch | Phóng đại tương phản theo (4.13) và tách ngưỡng ===
def stretch(f: np.ndarray, r1: float, s1: float, r2: float, s2: float) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    low = s1 * f / r1 if r1 > 0 else np.zeros_like(f)
    mid = (f - r1) / (r2 - r1) * (s2 - s1) + s1 if r2 > r1 else np.full_like(f, s2)
    high = (f - r2) / (L - r2) * (L - s2) + s2
    return np.where(f <= r1, low, np.where(f <= r2, mid, high))


def threshold(f: np.ndarray, t: float) -> np.ndarray:
    return np.where(np.asarray(f) > t, L - 1, 0)


def slice_levels(f: np.ndarray, a: float, b: float, keep: bool) -> np.ndarray:
    inside = (f > a) & (f < b)
    return np.where(inside, L - 1, f if keep else 0)


def main() -> None:
    print("=== 1. Ảnh âm tính ===")
    print(negative(A).astype(int))

    print("=== 2. Luật số mũ, c = 255^(1 - gamma) ===")
    f = np.array([0, 32, 64, 128, 192, 255], dtype=float)
    for g in (0.4, 1.0, 2.5):
        print(f"  gamma = {g}:", " ".join(f"{v:7.2f}" for v in power_law(f, g)))
    print("  Ma trận A với gamma = 0.4:")
    print(to_uint8(power_law(A, 0.4)))
    print(f"  CRT gamma 2.5 sau khi bù 0.4: 64 -> {power_law(power_law(64, 0.4), 2.5):.2f}")

    print("=== 3. Phóng đại tương phản (4.13), L = 256 ===")
    vals = np.array([80, 100, 120, 140, 160], dtype=float)
    print("  (80, 0), (160, 255):", to_uint8(stretch(vals, 80, 0, 160, 255)).tolist())
    vals2 = np.array([50, 120, 200, 255], dtype=float)
    out2 = stretch(vals2, 100, 30, 150, 220)
    print("  (100, 30), (150, 220):", " ".join(f"{v:.2f}" for v in out2), "->", to_uint8(out2).tolist())
    print(f"  (r2, s2) = (150, 230), f = 255: {stretch(np.array([255.0]), 100, 26, 150, 230)[0]:.2f}")

    print("  Bài 2, (50, 0), (150, 255):", " ".join(f"{v:.2f}" for v in stretch(np.array([75.0, 150.0]), 50, 0, 150, 255)))

    print("=== 4. Tách ngưỡng và cắt lát mức xám ===")
    print("  Ngưỡng T = 128:")
    print(threshold(A, 128))
    print("  Bài 4, ngưỡng T = 100:")
    print(threshold(A, 100))
    print("  Cắt lát A = 100, B = 210, giữ nền:")
    print(slice_levels(A, 100, 210, keep=True).astype(int))

    print("=== 5. Trên ảnh camera.png ===")
    img = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L"), dtype=float)
    dark = np.floor(img * 0.3 + 0.5)
    print(f"  Ảnh tối (x 0,3): trung bình {dark.mean():.1f}, khoảng [{dark.min():.0f}, {dark.max():.0f}]")
    for g in (0.4, 0.6):
        out = to_uint8(power_law(dark, g))
        print(f"  gamma = {g}: trung bình {out.mean():.1f}")
    low = np.floor(96 + img * 0.25 + 0.5)
    lo, hi = low.min(), low.max()
    st = to_uint8(stretch(low, lo, 0, hi, 255))
    print(f"  Tương phản thấp: khoảng [{lo:.0f}, {hi:.0f}] -> sau khi phóng đại [{st.min()}, {st.max()}]")


if __name__ == "__main__":
    main()
