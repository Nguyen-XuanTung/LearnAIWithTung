"""XLA-04: Cửa sổ trượt (giáo trình tr.59-64, ma trận của bài tập 3.2 tr.85).

Cửa sổ trung bình, ba cách xử lý biên, cửa sổ dịch chuyển và đạo hàm (3.6)-(3.9),
tương quan và tích chập.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

I = np.array([
    [1, 2, 1, 2, 1, 1],
    [1, 3, 3, 2, 3, 1],
    [1, 5, 6, 5, 5, 1],
    [2, 5, 7, 7, 4, 2],
    [1, 3, 3, 2, 3, 1],
    [1, 2, 1, 1, 1, 2],
], dtype=float)
MEAN = np.ones((3, 3)) / 9


def show(m: np.ndarray, fmt: str = "{:6.2f}") -> None:
    for row in m:
        print("  " + " ".join(fmt.format(round(float(v), 6) + 0.0) for v in row))


# === SNIPPET: mean | Cửa sổ trung bình tại một điểm và trên cả ảnh ===
print("=== 1. Trung bình 3 x 3 tại hàng 3, cột 3 (đếm từ 1) ===")
patch = I[1:4, 1:4]
print("vùng 3 x 3:", patch.astype(int).tolist())
print(f"tổng = {int(patch.sum())}, trung bình = {patch.sum() / 9:.4f}")


# === SNIPPET: border | Ba cách xử lý biên ===
print("\n=== 2. Ba cách xử lý biên ===")
valid = ndimage.correlate(I, MEAN, mode="nearest")[1:-1, 1:-1]
print("không tính ở biên (4 x 4):")
show(valid)
zero = ndimage.correlate(I, MEAN, mode="constant", cval=0)
copy = ndimage.correlate(I, MEAN, mode="nearest")
print(f"góc trên trái: chèn 0 -> {zero[0, 0]:.4f} (= 7/9), sao chép biên -> {copy[0, 0]:.4f} (= 13/9)")
print("phần bên trong giống nhau ở cả ba cách:", bool(np.allclose(zero[1:-1, 1:-1], valid) and np.allclose(copy[1:-1, 1:-1], valid)))


# === SNIPPET: derivative | Cửa sổ dịch chuyển và đạo hàm (3.7)-(3.9) ===
w_t = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]])
w_u = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
w_x = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]])
print("\n=== 3. Cửa sổ dịch chuyển và đạo hàm ===")
row = I[2]
print("hàng 3:", row.astype(int).tolist())
print("dịch chuyển w_t, sao chép biên:", ndimage.correlate(I, w_t, mode="nearest")[2].astype(int).tolist())
gx = ndimage.correlate(I, w_x, mode="nearest")[2]
print("đạo hàm w_x, sao chép biên:", gx.astype(int).tolist())
print("w_x = w_t - w_u:", bool(np.array_equal(w_x, w_t - w_u)))


# === SNIPPET: convolution | Tương quan và tích chập ===
corner = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
print("\n=== 4. Cửa sổ có số 1 ở góc trên trái, coi ngoài ảnh bằng 0 ===")
print("tương quan, hàng 2 và 3 của kết quả:")
show(ndimage.correlate(I, corner, mode="constant")[1:3], "{:3.0f}")
print("tích chập (cửa sổ xoay 180 độ), hàng 2 và 3 của kết quả:")
show(ndimage.convolve(I, corner, mode="constant")[1:3], "{:3.0f}")
