"""XLA-01: Ảnh số, lấy mẫu và lượng tử hóa (giáo trình Lê Thanh Hà, tr.41-55).

Mọi con số trong bài xla-01 được in ra từ file này.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


# === SNIPPET: quantizer | Bộ lượng tử tuyến tính theo (2.5) và (2.6) ===
def linear_quantizer(x: np.ndarray, levels: int, m: float = 255.0) -> np.ndarray:
    """Đưa giá trị x trong [0, M] về một trong L mức khôi phục r_k.

    Giá trị chuyển t_k = M(k-1)/L, giá trị khôi phục r_k = Mk/L - M/(2L).
    x nằm trong [t_k, t_{k+1}) thì nhận r_k; riêng x = M thuộc khoảng cuối.
    """
    x = np.asarray(x, dtype=float)
    k = np.minimum(np.floor(x * levels / m).astype(int) + 1, levels)
    return m * k / levels - m / (2 * levels)


def show_levels(levels: int, m: float = 255.0) -> None:
    t = [m * (k - 1) / levels for k in range(1, levels + 2)]
    r = [m * k / levels - m / (2 * levels) for k in range(1, levels + 1)]
    print(f"L = {levels}, M = {m:g}")
    print("  t_k:", ", ".join(f"{v:.3f}" for v in t))
    print("  r_k:", ", ".join(f"{v:.3f}" for v in r))


# === SNIPPET: storage | Dung lượng ảnh: M x N x k x c bit ===
def storage_bits(rows: int, cols: int, bits: int, channels: int) -> int:
    return rows * cols * bits * channels


# === SNIPPET: aliasing | Lấy mẫu một sóng cos và tần số giả ===
def alias_frequency(f: float, step: float = 1.0) -> float:
    """Tần số thấp nhất cho cùng dãy mẫu khi lấy mẫu cos(2*pi*f*x) với bước T."""
    fs = 1.0 / step
    return abs(f - fs * round(f / fs))


def main() -> None:
    print("=== 1. Bộ lượng tử tuyến tính ===")
    show_levels(8)
    samples = np.array([0, 30, 100, 128, 200, 255])
    q = linear_quantizer(samples, 8)
    for x, v in zip(samples, q):
        print(f"  x = {x:3d} -> {v:.3f} (làm tròn {int(np.floor(v + 0.5))})")
    worst = np.max(np.abs(np.arange(256) - linear_quantizer(np.arange(256), 8)))
    print(f"Sai số lớn nhất với L = 8 trên các mức 0..255: {worst:.3f}")
    for levels in (256, 32, 16, 8, 4, 2):
        print(f"  L = {levels:3d}: bước {255 / levels:.3f}")

    print("=== 2. Ảnh camera.png sau lượng tử hóa ===")
    img = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L"), dtype=float)
    print(f"Kích thước {img.shape[0]} x {img.shape[1]}, số mức đang dùng {len(np.unique(img))}")
    for levels in (32, 8, 2):
        out = np.floor(linear_quantizer(img, levels) + 0.5)
        rmse = np.sqrt(np.mean((out - img) ** 2))
        print(f"  L = {levels:2d}: còn {len(np.unique(out))} mức, RMSE = {rmse:.2f}")

    print("=== 3. Dung lượng lưu trữ ===")
    cases = [
        ("Ảnh nhị phân 512 x 512", 512, 512, 1, 1),
        ("Ảnh xám 512 x 512", 512, 512, 8, 1),
        ("Ảnh màu 1920 x 1080", 1080, 1920, 8, 3),
    ]
    for name, rows, cols, bits, ch in cases:
        b = storage_bits(rows, cols, bits, ch)
        print(f"  {name}: {b} bit = {b // 8} byte")

    frame = storage_bits(1080, 1920, 8, 3) // 8
    print(f"  30 khung hình Full HD mỗi giây: {frame * 30} byte")
    b1 = storage_bits(768, 1024, 8, 1)
    print(f"  Bài 1: {b1} bit = {b1 // 8} byte, 16 mức: {storage_bits(768, 1024, 4, 1) // 8} byte")

    print("=== 4. Lấy mẫu với bước T = 1 ===")
    n = np.arange(8)
    for f in (0.2, 0.8, 1.2):
        print(f"  f = {f}: mẫu =", " ".join(f"{v:+.3f}" for v in np.cos(2 * np.pi * f * n)))
    for f in (0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2):
        print(f"  f = {f}: trông như tần số {alias_frequency(f):.1f}")

    print(f"  Bài 4: f = 0.7 trông như {alias_frequency(0.7):.1f}, cần T < {1 / (2 * 0.7):.3f}")

    print("=== 5. Bài 2.9: số bit gây viền giả ===")
    for k in range(4, 9):
        step = 255 / (2**k - 1)
        print(f"  k = {k}: chênh lệch giữa hai mức kề nhau {step:.2f}")


if __name__ == "__main__":
    main()
