"""XLA-51: Đọc thêm, biến đổi cosin rời rạc (giáo trình phụ lục A.2, tr.246-247).

Ma trận DCT theo (A.52), biến đổi xuôi (A.50) và ngược (A.51) cho một dãy 4 điểm và một khối 4 x 4,
mẫu cơ sở hai chiều, dựng lại một khối 8 x 8 của ảnh camera (Lav Varshney, CC0) từ ít hệ số, so DCT với
DFT trên một dãy dốc đều, và đối chiếu với scipy.fft và OpenCV.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import fft

ROOT = Path(__file__).resolve().parents[2]


def dct_matrix(n: int) -> np.ndarray:
    """(A.52): A[i, j] = C_i cos((2j + 1) i pi / 2n), C_0 = sqrt(1/n), C_i = sqrt(2/n)."""
    i, j = np.mgrid[0:n, 0:n]
    c = np.where(i == 0, math.sqrt(1 / n), math.sqrt(2 / n))
    return c * np.cos((2 * j + 1) * i * math.pi / (2 * n))


def zigzag(n: int) -> list[tuple[int, int]]:
    """Thứ tự quét của Hình 7.10: theo từng đường chéo, đổi chiều sau mỗi đường."""
    order = []
    for d in range(2 * n - 1):
        cells = [(i, d - i) for i in range(n) if 0 <= d - i < n]
        order += cells if d % 2 else cells[::-1]
    return order


def mat(m: np.ndarray, fmt: str = "{:8.3f}") -> None:
    for row in m:
        print("  " + "".join(fmt.format(round(float(v), 6) + 0.0) for v in row))


def vec(v: np.ndarray, fmt: str = "{:.3f}") -> str:
    return "[" + ", ".join(fmt.format(round(float(x), 6) + 0.0) for x in v) + "]"


camera = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L")).astype(float)


# === SNIPPET: matrix | Ma trận A với n = 4 theo (A.52) ===
A = dct_matrix(4)
print("A (4 x 4):")
mat(A, "{:8.4f}")
print("độ dài các hàng:")
print(f"  {vec(np.linalg.norm(A, axis=1))}")
print(f"A[1] . A[3] = {A[1] @ A[3]:.4f}")
print(f"A A^T = I: {np.allclose(A @ A.T, np.eye(4))}")


# === SNIPPET: row | Một dãy 4 điểm: xuôi, ngược, bỏ bớt hệ số ===
x = np.array([10, 12, 14, 16], dtype=float)
y = A @ x                                                  # (A.50) cho một dãy
print(f"x = {vec(x, '{:g}')}")
print(f"y = {vec(y)}")
print(f"tổng bình phương: x {x @ x:.1f}, y {y @ y:.1f}")
print(f"A^T y = {vec(A.T @ y, '{:.2f}')}")                          # (A.51)
y2 = y.copy()
y2[2:] = 0
print("chỉ giữ y0, y1:")
print(f"  {vec(A.T @ y2, '{:.2f}')}")


# === SNIPPET: edge | Khối 4 x 4 có cạnh ngang ===
X = np.array([
    [10, 10, 10, 10],
    [10, 10, 10, 10],
    [20, 20, 20, 20],
    [20, 20, 20, 20],
], dtype=float)
cols = A @ X                                               # DCT từng cột
print("A X (biến đổi từng cột):")
mat(cols)
Y = cols @ A.T                                             # rồi từng hàng: (A.50)
print("Y = A X A^T:")
mat(Y)
print(f"A^T Y A = X: {np.allclose(A.T @ Y @ A, X)}")      # (A.51)


# === SNIPPET: basis | Mẫu cơ sở: mỗi hệ số ứng với một khối ===
def basis(n: int, u: int, v: int) -> np.ndarray:
    """Khối ứng với Y[u, v] = 1, các hệ số khác bằng 0: tích ngoài của hàng u và hàng v của A."""
    An = dct_matrix(n)
    return np.outer(An[u], An[v])


print("mẫu (0, 1):")
mat(basis(4, 0, 1))
print("mẫu (1, 0):")
mat(basis(4, 1, 0))
total = sum(Y[u, v] * basis(4, u, v) for u in range(4) for v in range(4))
print(f"tổng Y[u,v] x mẫu (u,v) = X: {np.allclose(total, X)}")


# === SNIPPET: partial | Dựng lại ảnh từ ít hệ số của mỗi khối ===
A8 = dct_matrix(8)
order = zigzag(8)


def keep_first(img: np.ndarray, k: int) -> np.ndarray:
    """Mỗi khối 8 x 8: DCT, giữ k hệ số đầu theo zig-zag, bỏ các hệ số còn lại, rồi DCT ngược."""
    mask = np.zeros((8, 8))
    for i, j in order[:k]:
        mask[i, j] = 1
    out = np.zeros_like(img)
    for r in range(0, img.shape[0], 8):
        for c in range(0, img.shape[1], 8):
            F = A8 @ img[r:r + 8, c:c + 8] @ A8.T
            out[r:r + 8, c:c + 8] = A8.T @ (F * mask) @ A8
    return out


partial = {}
print("  k   RMSE")
for k in (1, 3, 6, 10, 15, 28, 64):
    partial[k] = keep_first(camera, k)
    print(f"{k:3d} {math.sqrt(((partial[k] - camera) ** 2).mean()):6.2f}")


# === SNIPPET: dft | DCT và DFT trên một dãy dốc đều ===
ramp = np.arange(8, dtype=float) * 10 + 20                 # 20, 30, ..., 90
c = A8 @ ramp
c3 = c.copy()
c3[3:] = 0
dct3 = A8.T @ c3                                           # giữ 3 hệ số DCT
d = np.fft.fft(ramp)
d3 = np.zeros_like(d)
d3[[0, 1, 7]] = d[[0, 1, 7]]                               # giữ tần số 0 và cặp tần số 1: 3 số thực
dft3 = np.fft.ifft(d3).real
for name, row in (("gốc", ramp), ("DCT", dct3), ("DFT", dft3)):
    print(f"{name}: " + " ".join(f"{v:3.0f}" for v in row))
for name, approx in (("DCT", dct3), ("DFT", dft3)):
    err = approx - ramp
    print(f"{name}: lệch lớn nhất {np.abs(err).max():.1f}, RMSE {math.sqrt((err ** 2).mean()):.1f}")
mirror = np.concatenate([ramp, ramp[::-1]])               # 20 ... 90, 90 ... 20: không có bước nhảy
k = np.arange(8)
half = (np.exp(-1j * np.pi * k / 16) * np.fft.fft(mirror)[:8]).real / 2
scale = np.where(k == 0, math.sqrt(1 / 8), math.sqrt(2 / 8))
print(f"DCT = DFT của dãy soi gương: {np.allclose(scale * half, c)}")


# === SNIPPET: libs | Đối chiếu với scipy.fft và OpenCV ===
block = camera[80:88, 120:128]
mine = A8 @ block @ A8.T
print(f"scipy dctn, norm='ortho': {np.allclose(fft.dctn(block, norm='ortho'), mine)}")
print(f"scipy idctn ngược lại: {np.allclose(fft.idctn(mine, norm='ortho'), block)}")
print(f"cv2.dct: {np.allclose(cv2.dct(block.astype(np.float32)), mine, atol=1e-3)}")
print(f"cv2.idct: {np.allclose(cv2.idct(mine.astype(np.float32)), block, atol=1e-3)}")
print("scipy fft.dct(x):")
print(f"mặc định: {vec(fft.dct(x), '{:.2f}')}")
print(f"ortho: {vec(fft.dct(x, norm='ortho'))}")


# === SNIPPET: check | Tự kiểm tra ===
print(f"câu 1a: {vec(A @ np.array([5.0, 5, 5, 5]), '{:.0f}')}")
print(f"câu 1b: {vec(A @ np.array([1.0, -1, -1, 1]), '{:.0f}')}")
print(f"câu 2: {vec(A @ x[::-1])}")
Yq = np.zeros((4, 4))
Yq[0, 1] = 4
print("câu 3: khối có Y[0,1] = 4:")
mat(A.T @ Yq @ A, "{:7.2f}")
