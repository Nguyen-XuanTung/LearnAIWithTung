"""XLA-27: Lọc trung vị (giáo trình mục 4.1.1.3, tr.96-97).

Các con số đo trực tiếp trên các ảnh đang hiện trong bài (public/images/xla/fig), tạo bởi
scripts/gen_xla_figures.py: nhiễu muối tiêu có hạt giống cố định, rồi lọc với biên sao chép.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "public" / "images" / "xla" / "fig"


def load(name: str) -> np.ndarray:
    path = ROOT / "public" / "images" / "xla" / f"{name}.png" if name == "camera" else FIG / f"{name}.png"
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


cam = load("camera")
noisy = load("c4-sp-noisy")


# === SNIPPET: window | Một cửa sổ 3 x 3 thật của ảnh nhiễu ===
r, c = 43, 116
win = noisy[r - 1 : r + 2, c - 1 : c + 2]
print("cửa sổ:", win.astype(int).tolist())
print("xếp tăng dần:", sorted(win.astype(int).ravel().tolist()))
print(f"trung bình: {win.mean():.2f}")
print(f"trung vị: {np.median(win):g}")
print(f"giá trị trong ảnh gốc: {cam[r, c]:g}")


# === SNIPPET: compare | Sai số so với ảnh gốc, nhiễu muối tiêu 10% ===
for name, label in [
    ("c4-sp-noisy", "ảnh nhiễu"),
    ("c4-sp-mean3", "trung bình 3 x 3"),
    ("c4-sp-gauss", "Gaussian 5 x 5 (4.4)"),
    ("c4-sp-median3", "trung vị 3 x 3"),
    ("c4-sp-median5", "trung vị 5 x 5"),
]:
    print(f"RMSE {label}: {rmse(load(name), cam):.2f}")


# === SNIPPET: heavy | Khi nhiễu dày đặc (30%) ===
for name, label in [("c4-sp30-median3", "trung vị 3 x 3"), ("c4-sp30-median5", "trung vị 5 x 5")]:
    print(f"nhiễu 30%, RMSE {label}: {rmse(load(name), cam):.2f}")


# === SNIPPET: edge | Một bậc thang độ sáng: trung bình làm dốc, trung vị giữ nguyên ===
step = np.tile(np.repeat([40.0, 200.0], 16), (16, 1))
print("hàng vào:   ", step[8, 12:20].astype(int).tolist())
print("trung bình 5 x 5:", ndimage.correlate(step, np.full((5, 5), 1 / 25), mode="nearest")[8, 12:20].round(1).tolist())
print("trung vị 5 x 5:  ", ndimage.median_filter(step, size=5, mode="nearest")[8, 12:20].astype(int).tolist())


# === SNIPPET: book | Ví dụ có giá trị trùng nhau trong giáo trình (tr.96) ===
values = [10, 20, 20, 20, 15, 20, 20, 25, 100]
print("xếp lại:", sorted(values), "-> trung vị", int(np.median(values)))


# === SNIPPET: opencv | cv2.medianBlur cho cùng kết quả ===
u8 = noisy.astype(np.uint8)
same = np.array_equal(cv2.medianBlur(u8, 3), ndimage.median_filter(u8, size=3, mode="nearest"))
print("cv2.medianBlur(ảnh, 3) giống median_filter với biên sao chép:", same)
