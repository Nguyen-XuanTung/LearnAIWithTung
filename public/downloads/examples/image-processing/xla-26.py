"""XLA-26: Làm mượt bằng lọc trung bình và lọc Gaussian (giáo trình mục 4.1.1.1-4.1.1.2, tr.90-95).

Các con số đo trên đúng các ảnh trong bài (public/images/xla/fig), tạo bởi scripts/gen_xla_figures.py:
ảnh camera cộng nhiễu Gaussian độ lệch 20, hạt giống cố định, rồi lọc với biên sao chép.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "public" / "images" / "xla" / "fig"


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64)


def to_u8(a: np.ndarray) -> np.ndarray:
    """Làm tròn nửa lên như khi lưu ảnh, rồi cắt về 0..255."""
    return np.clip(np.floor(a + 0.5), 0, 255)


def mean_filter(img: np.ndarray, n: int) -> np.ndarray:
    return ndimage.correlate(img, np.full((n, n), 1.0 / (n * n)), mode="nearest")


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


cam = load(ROOT / "public" / "images" / "xla" / "camera.png")
noisy = load(FIG / "c4-gn-noisy.png")

# Cửa sổ Gaussian nguyên của giáo trình, công thức (4.4), tr.95, sigma = 1.
W_G = np.array(
    [[1, 4, 7, 4, 1], [4, 16, 26, 16, 4], [7, 26, 41, 26, 7], [4, 16, 26, 16, 4], [1, 4, 7, 4, 1]], dtype=np.float64
)
# Cửa sổ trung bình có trọng số (4.1), tr.91, với hàng cuối 1 2 1 (sách in 1 1 1, xem lưu ý trong bài).
W_A16 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64)


# === SNIPPET: window | Một cửa sổ 3 x 3 trên vùng trời ===
r, c = 20, 30
win = noisy[r - 1 : r + 2, c - 1 : c + 2]
print("cửa sổ ảnh nhiễu:", win.astype(int).tolist())
print("cùng chỗ, ảnh gốc:", cam[r - 1 : r + 2, c - 1 : c + 2].astype(int).tolist())
print(f"tổng {win.sum():g}, trung bình {win.mean():.2f}")
print(f"có trọng số w_a16: {(win * W_A16).sum():g}/16 = {(win * W_A16).sum() / 16:.2f}")


# === SNIPPET: sqrtn | Nhiễu còn lại trên vùng trời ===
sky = (slice(5, 45), slice(5, 60))
print(f"độ lệch của nhiễu: {(noisy - cam)[sky].std():.2f}")
for n in (3, 5):
    left = to_u8(mean_filter(noisy, n)) - cam
    print(f"sau trung bình {n} x {n}: {left[sky].std():.2f}")
left = to_u8(ndimage.correlate(noisy, W_G / 273, mode="nearest")) - cam
print(f"sau Gaussian (4.4): {left[sky].std():.2f}")
wa16 = to_u8(ndimage.correlate(noisy, W_A16 / 16, mode="nearest"))
print(f"sau w_a16: {(wa16 - cam)[sky].std():.2f}")


# === SNIPPET: compare | Sai số trên cả ảnh ===
for name, label in [
    ("c4-gn-noisy", "ảnh nhiễu"),
    ("c4-gn-mean3", "trung bình 3 x 3"),
    ("c4-gn-mean5", "trung bình 5 x 5"),
    ("c4-gn-mean7", "trung bình 7 x 7"),
    ("c4-gn-gauss", "Gaussian 5 x 5 (4.4)"),
]:
    print(f"RMSE {label}: {rmse(load(FIG / f'{name}.png'), cam):.2f}")
print(f"RMSE w_a16: {rmse(wa16, cam):.2f}")


# === SNIPPET: weights | Hệ số của cửa sổ Gaussian (4.4) ===
print("tổng các hệ số:", int(W_G.sum()))
print(f"tâm: 41/273 = {41 / 273:.3f}, góc: 1/273 = {1 / 273:.4f}")
print("tổng theo cột:", W_G.sum(axis=0).astype(int).tolist())


# === SNIPPET: edge | Cùng cỡ 5 x 5: ai giữ biên tốt hơn ===
step = np.tile(np.repeat([40.0, 200.0], 16), (16, 1))
print("hàng vào:        ", step[8, 12:20].astype(int).tolist())
print("trung bình 5 x 5:", mean_filter(step, 5)[8, 12:20].round(1).tolist())
print("Gaussian (4.4):  ", ndimage.correlate(step, W_G / 273, mode="nearest")[8, 12:20].round(1).tolist())


# === SNIPPET: app | Làm mờ để tách vật lớn ===
ret = load(ROOT / "public" / "images" / "xla" / "samples" / "retina.png")
blur = mean_filter(ret, 15)
for label, img in [("ảnh gốc", ret), ("sau trung bình 15 x 15", blur)]:
    mask = img >= 0.85 * img.max()
    print(f"ngưỡng 85% trên {label}: {ndimage.label(mask)[1]} vùng, {int(mask.sum())} điểm ảnh")


# === SNIPPET: opencv | Trong OpenCV ===
img = noisy.astype(np.float32)
same_blur = np.allclose(cv2.blur(img, (3, 3), borderType=cv2.BORDER_REPLICATE), mean_filter(noisy, 3), atol=1e-3)
print("cv2.blur(ảnh, (3, 3), BORDER_REPLICATE) giống trung bình 3 x 3:", same_blur)
k = cv2.getGaussianKernel(5, 1.0)
print("cửa sổ của cv2.GaussianBlur(ảnh, (5, 5), 1) nhân 273, hàng giữa:", (k @ k.T * 273)[2].round(1).tolist())
