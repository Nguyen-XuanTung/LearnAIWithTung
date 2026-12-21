"""XLA-44: Độ đo thông tin và chất lượng ảnh (giáo trình mục 7.1.4-7.1.5, tr.207-210).

Lượng thông tin (7.5), entropy (7.6), entropy của ảnh (7.7) với tổng chạy k = 0..L-1,
SAD (7.8), RMSE (7.9) và tỉ số E_MS (7.10).
"""

from __future__ import annotations

import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"))


def entropy(p) -> float:
    """(7.6), (7.7): bỏ qua các mức có xác suất 0."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0


def image_entropy(img: np.ndarray) -> float:
    return entropy(np.bincount(img.ravel(), minlength=256) / img.size)


# === SNIPPET: info | Lượng thông tin (7.5) và entropy (7.6) ===
for p in (1.0, 0.5, 0.25, 0.1):
    print(f"P = {p:<4}  I = {-np.log2(p) + 0.0:.3f} bit")
P = [0.50, 0.25, 0.15, 0.10]
L = [1, 2, 3, 3]
H = entropy(P)
Lavg = sum(p * l for p, l in zip(P, L))
print(f"entropy H = {H:.4f} bit")
print(f"mã 1, 2, 3, 3 bit: L_avg = {Lavg:.2f} bit")
print(f"R so với 8 bit: {1 - Lavg / 8:.4f}")
print(f"H lớn nhất với 4 mức: {entropy([0.25] * 4):.0f} bit")


# === SNIPPET: image | Entropy của ảnh camera ===
d = np.concatenate([cam[:, :1].astype(int), cam[:, 1:].astype(int) - cam[:, :-1].astype(int)], axis=1)
print(f"ảnh camera: H = {image_entropy(cam):.3f} bit/điểm")
print(f"ảnh hiệu theo hàng: H = {image_entropy((d % 256).astype(np.uint8)):.3f} bit/điểm")
z = 8 * len(zlib.compress(cam.tobytes(), 9)) / cam.size
print(f"zlib trên ảnh camera: {z:.3f} bit/điểm")
flat = np.full((64, 64), 128, dtype=np.uint8)
print(f"ảnh một màu: H = {image_entropy(flat):.3f} bit/điểm")


# === SNIPPET: quality | SAD (7.8), RMSE (7.9), E_MS (7.10) ===
def sad(f: np.ndarray, g: np.ndarray) -> float:
    return float(np.abs(f.astype(float) - g.astype(float)).sum())


def rmse(f: np.ndarray, g: np.ndarray) -> float:
    return float(np.sqrt(((f.astype(float) - g.astype(float)) ** 2).mean()))


def ems(f: np.ndarray, g: np.ndarray) -> float:
    """(7.10): năng lượng ảnh sau nén chia năng lượng sai khác."""
    return float((g.astype(float) ** 2).sum() / ((f.astype(float) - g.astype(float)) ** 2).sum())


def requantize(img: np.ndarray, bits: int) -> np.ndarray:
    step = 2 ** (8 - bits)
    return ((img // step) * step + step // 2).astype(np.uint8)


q5, q3 = requantize(cam, 5), requantize(cam, 3)
print(f"{'ảnh':5}  {'SAD':>8}  {'RMSE':>5}  {'E_MS':>5}  {'dB':>5}")
for name, g in (("5 bit", q5), ("3 bit", q3)):
    e = ems(cam, g)
    print(f"{name}  {sad(cam, g):8.0f}  {rmse(cam, g):5.2f}  {e:5.0f}  {10 * np.log10(e):5.2f}")
psnr = 10 * np.log10(255**2 / rmse(cam, q5) ** 2)
print(f"PSNR 5 bit: {psnr:.2f} dB")
print(f"cv2.PSNR cho cùng số: {cv2.PSNR(cam, q5):.2f} dB")


# === SNIPPET: same | Cùng RMSE, khác hẳn khi nhìn ===
shift = np.clip(cam.astype(float) - 8, 0, 255)
target = rmse(cam, shift)
rng = np.random.default_rng(44)
noise = rng.normal(0, 1, cam.shape)
noise *= target / np.sqrt((noise**2).mean())          # chỉnh để RMSE đúng bằng target
noisy = cam.astype(float) + noise                         # để số thực, không cắt, cho RMSE khớp
print(f"tối đi 8 mức: RMSE = {rmse(cam, shift):.3f}")
print(f"thêm nhiễu:   RMSE = {rmse(cam, noisy):.3f}")


# === SNIPPET: check | Đáp án phần tự kiểm tra ===
print(f"câu 1: H = {entropy([0.5, 0.5]):.0f} bit, H = {entropy([0.9, 0.1]):.3f} bit")
f = np.array([[10, 10], [20, 20]])
g = np.array([[12, 10], [20, 16]])
print(f"câu 2: SAD = {sad(f, g):.0f}, RMSE = {rmse(f, g):.3f}")
