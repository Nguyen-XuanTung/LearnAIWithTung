"""XLA-22: Ảnh âm tính và luật số mũ (giáo trình mục 3.2, tr.65-67).

Ảnh 8 bit: giá trị 0..255. Ảnh âm tính s = 255 - f (3.12, hiểu L là giá trị tối đa 255).
Luật số mũ s = c f^gamma (3.13) với c = 255^(1 - gamma), tức s = 255 (f / 255)^gamma.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "public" / "images" / "xla" / "samples"


def to_u8(x: np.ndarray) -> np.ndarray:
    """Làm tròn nửa lên (giá trị không âm) rồi kẹp vào 0..255."""
    return np.clip(np.floor(np.asarray(x, dtype=float) + 0.5), 0, 255).astype(np.uint8)


def power(f: np.ndarray, gamma: float) -> np.ndarray:
    return 255.0 * (np.asarray(f, dtype=float) / 255.0) ** gamma


def gray(name: str) -> np.ndarray:
    return np.asarray(Image.open(SAMPLES / f"{name}.png").convert("L"))


# === SNIPPET: negative | Ảnh âm tính trên một ma trận nhỏ ===
B = np.array([[12, 80, 200], [45, 255, 0], [130, 64, 220]], dtype=np.uint8)
print("ảnh B:")
print(B)
print("255 - B:")
print(255 - B)


# === SNIPPET: overflow | Viết L = 256 với ảnh uint8 ===
try:
    print(256 - B)
except OverflowError as e:
    print("OverflowError:", e)
print(f"tính bằng số nguyên thường: 256 - 12 = {256 - int(B[0, 0])}, 256 - 0 = {256 - int(B[1, 2])}, ngoài thang 0..255")


# === SNIPPET: histogram | Lược đồ xám bị lật ===
rocket = gray("rocket")
neg = 255 - rocket
print(f"ảnh tên lửa: trung bình {rocket.mean():.1f}, {np.mean(rocket < 64) * 100:.0f}% điểm tối hơn 64")
print(f"ảnh âm tính: trung bình {neg.mean():.1f}, {np.mean(neg > 191) * 100:.0f}% điểm sáng hơn 191")
h, hn = np.bincount(rocket.ravel(), minlength=256), np.bincount(neg.ravel(), minlength=256)
print("lược đồ của ảnh âm tính là lược đồ cũ đọc ngược:", bool(np.array_equal(hn, h[::-1])))


# === SNIPPET: hand | Tính tay một mức xám ===
f, g = 64, 0.4
r = f / 255
print(f"f / 255 = {r:.4f}")
print(f"({r:.4f}) ^ {g} = {r ** g:.4f}")
print(f"255 · {r ** g:.4f} = {255 * r ** g:.2f}  -> làm tròn {int(to_u8(255 * r ** g))}")


# === SNIPPET: table | Bảng ba giá trị gamma ===
levels = np.array([0, 32, 64, 128, 192, 255])
print("mức vào:      " + "".join(f"{v:8d}" for v in levels))
for g in (0.4, 1.0, 2.5):
    print(f"gamma = {g:3.1f}:  " + "".join(f"{v:8.2f}" for v in power(levels, g)))


# === SNIPPET: dark | Làm sáng ảnh tên lửa ban đêm ===
for g in (1.0, 0.67, 0.4):
    out = to_u8(power(rocket, g))
    print(f"gamma = {g:4.2f}: trung bình {out.mean():6.1f}, {np.mean(out < 64) * 100:3.0f}% điểm tối hơn 64")


# === SNIPPET: crt | Bù gamma cho màn hình CRT ===
cat = gray("chelsea").astype(float)
shown = power(cat, 2.5)
pre = to_u8(power(cat, 0.4))
final = power(pre, 2.5)
print(f"ảnh gốc: trung bình {cat.mean():.1f}")
print(f"CRT hiện thẳng (mũ 2,5): trung bình {shown.mean():.1f}")
print(f"bù trước bằng 0,4 rồi CRT hiện: trung bình {final.mean():.1f}, lệch lớn nhất so với gốc {np.abs(final - cat).max():.2f}")


# === SNIPPET: lut | Tra bảng: tính 256 giá trị một lần ===
lut = to_u8(power(np.arange(256), 0.4))
fast = lut[rocket]  # mỗi điểm ảnh tra bảng theo giá trị của nó
print("bảng có", lut.size, "phần tử; lut[64] =", int(lut[64]))
print("tra bảng bằng tính trực tiếp:", bool(np.array_equal(fast, to_u8(power(rocket, 0.4)))))
print("cv2.LUT cho cùng kết quả:", bool(np.array_equal(cv2.LUT(rocket, lut), fast)))


# === SNIPPET: exercise | Bài tự kiểm tra ===
C = np.array([[0, 51, 102], [153, 204, 255]], dtype=float)
print("255 - C:", (255 - C).astype(int).tolist())
print("gamma 0,5:", np.round(power(C, 0.5), 2).tolist())
g_needed = np.log(128 / 255) / np.log(64 / 255)
print(f"gamma để 64 thành 128: {g_needed:.4f}; kiểm tra: {power(64, g_needed):.2f}")
