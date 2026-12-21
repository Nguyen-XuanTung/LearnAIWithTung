"""XLA-02: Tăng tương phản và tách ngưỡng (giáo trình mục 4.1.2-4.1.3, tr.107-110).

Phóng đại tương phản theo hàm ba đoạn (4.13), tách ngưỡng, cắt lát mức xám (4.14)-(4.15).
Ảnh 8 bit, giá trị 0..255. Đoạn cuối của (4.13) dùng L; hàm stretch() cho chọn L = 256 như sách
hoặc 255, xem lưu ý trong bài.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "public" / "images" / "xla"


def to_u8(x: np.ndarray) -> np.ndarray:
    """Làm tròn nửa lên rồi kẹp vào 0..255."""
    return np.clip(np.floor(np.asarray(x, dtype=float) + 0.5), 0, 255).astype(np.uint8)


def gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def stretch(f, r1: float, s1: float, r2: float, s2: float, L: float = 256) -> np.ndarray:
    """(4.13): ba đoạn thẳng nối (0, 0), (r1, s1), (r2, s2) và (L, L)."""
    f = np.asarray(f, dtype=float)
    r1, s1, r2, s2, L = (float(v) for v in (r1, s1, r2, s2, L))
    low = s1 * f / r1 if r1 > 0 else np.zeros_like(f)
    mid = (f - r1) / (r2 - r1) * (s2 - s1) + s1 if r2 > r1 else np.full_like(f, s2)
    high = (f - r2) / (L - r2) * (L - s2) + s2 if L > r2 else np.full_like(f, s2)
    return np.where(f <= r1, low, np.where(f <= r2, mid, high))


# === SNIPPET: hand | Tính tay ba đoạn ===
r1, s1, r2, s2 = 85, 20, 125, 200
for f in (50, 85, 105, 125, 170, 255):
    print(f"f = {f:3d} -> {float(stretch(f, r1, s1, r2, s2)):7.2f}")


# === SNIPPET: slopes | Độ dốc của từng đoạn ===
print(f"đoạn 1: {s1}/{r1} = {s1 / r1:.2f}")
print(f"đoạn 2: ({s2} - {s1})/({r2} - {r1}) = {(s2 - s1) / (r2 - r1):.2f}")
print(f"đoạn 3: (256 - {s2})/(256 - {r2}) = {(256 - s2) / (256 - r2):.2f}")


# === SNIPPET: minmax | Trải khoảng đang dùng ra hết 0..255 ===
brick = gray(IMG / "samples" / "brick.png")
lo, hi = int(brick.min()), int(brick.max())
print(f"{np.mean((brick > 85) & (brick <= 125)) * 100:.0f}% điểm nằm trong 85..125, {np.mean(brick > 125) * 100:.0f}% sáng hơn 125")
out = to_u8(stretch(brick, lo, 0, hi, 255))
print(f"ảnh gạch: mức xám từ {lo} đến {hi}, độ lệch chuẩn {brick.std():.1f}")
print(f"sau khi trải: từ {out.min()} đến {out.max()}, độ lệch chuẩn {out.std():.1f}")
print(f"f = 100 -> {float(stretch(100, lo, 0, hi, 255)):.2f}")


# === SNIPPET: outlier | Khi vài điểm sáng chiếm hết thang ===
rocket = gray(IMG / "samples" / "rocket.png")
p1, p99 = np.percentile(rocket, [1, 99])
mm = to_u8(stretch(rocket, rocket.min(), 0, rocket.max(), 255))
pc = to_u8(stretch(rocket, p1, 0, p99, 255))
print(f"ảnh tên lửa: nhỏ nhất {rocket.min()}, lớn nhất {rocket.max()}, nhưng 98% điểm nằm trong {p1:.0f}..{p99:.0f}")
print(f"trải theo nhỏ nhất, lớn nhất: độ lệch chuẩn {rocket.std():.1f} -> {mm.std():.1f}")
print(f"trải theo phân vị 1% và 99%: độ lệch chuẩn {rocket.std():.1f} -> {pc.std():.1f}")


# === SNIPPET: order | Thứ tự mức xám được giữ ===
f = np.arange(256)
for name, args in [("(85, 20), (125, 200)", (85, 20, 125, 200)), ("(85, 200), (125, 60)", (85, 200, 125, 60))]:
    s = stretch(f, *args)
    print(f"{name}: tăng đều = {bool(np.all(np.diff(s) >= 0))}")


# === SNIPPET: threshold | Tách ngưỡng ===
D = np.array([[35, 120, 200], [90, 128, 129], [250, 60, 140]])
print("D > 128:")
print(np.where(D > 128, 255, 0))
coins = gray(IMG / "coins.png")
t = coins.mean()
print(f"ảnh đồng xu: ngưỡng bằng mức xám trung bình {t:.1f}")
print(f"góc trên trái (nền): trung bình {coins[:40, :60].mean():.1f}; góc dưới trái (nền): trung bình {coins[-15:, :15].mean():.1f}")


# === SNIPPET: slicing | Cắt lát mức xám (4.14) và (4.15) ===
a, b = 100, 210
inside = (D > a) & (D < b)
print("(4.14), chỉ còn hai mức:")
print(np.where(inside, 255, 0))
print("(4.15), giữ nền:")
print(np.where(inside, 255, D))


# === SNIPPET: last_piece | Đoạn cuối của (4.13): L hay L - 1 ===
for L in (256, 255):
    v = float(stretch(255, 100, 30, 150, 220, L=L))
    print(f"L = {L}: f = 255 -> {v:.2f} -> 8 bit {int(to_u8(v))}")


# === SNIPPET: opencv | Trong OpenCV ===
norm = cv2.normalize(brick, None, 0, 255, cv2.NORM_MINMAX)
print("cv2.normalize(NORM_MINMAX) bằng trải nhỏ nhất, lớn nhất:", bool(np.abs(norm.astype(int) - out.astype(int)).max() <= 1))
_, binary = cv2.threshold(coins, 128, 255, cv2.THRESH_BINARY)
print("cv2.threshold(128, THRESH_BINARY) bằng f > 128:", bool(np.array_equal(binary, np.where(coins > 128, 255, 0))))


# === SNIPPET: exercise | Bài tự kiểm tra ===
print("Câu 1:", [round(float(v), 2) for v in stretch(np.array([40, 75, 120, 150]), 60, 20, 140, 230)])
print("Câu 2:", [round(float(v), 2) for v in stretch(np.array([50, 75, 150]), 50, 0, 150, 255)])
E = np.array([[12, 55, 180], [95, 140, 230], [60, 200, 101]])
print("Câu 3, ngưỡng 100:", np.where(E > 100, 255, 0).tolist())
print("Câu 3, cắt lát (50, 150), giữ nền:", np.where((E > 50) & (E < 150), 255, E).tolist())
