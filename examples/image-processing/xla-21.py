"""XLA-21: Cửa sổ trượt, nhân rồi cộng (giáo trình mục 3.1, tr.59-62; ma trận bài tập 3.2 tr.85).

Một phép tính tại một điểm, ba cách xử lý biên, tương quan và tích chập,
và kiểm tra OpenCV đang tính phép nào.
"""

from __future__ import annotations

import cv2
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


# === SNIPPET: one | Một điểm: nhân chín cặp số rồi cộng ===
r, c = 2, 2  # hàng 3, cột 3 khi đếm từ 1
patch = I[r - 1 : r + 2, c - 1 : c + 2]
products = patch * MEAN
print("vùng 3 x 3:", patch.astype(int).tolist())
print("tổng chín giá trị:", int(patch.sum()))
print(f"kết quả: {products.sum():.4f}")


# === SNIPPET: border | Ba cách xử lý biên ===
zero = ndimage.correlate(I, MEAN, mode="constant", cval=0)
copy = ndimage.correlate(I, MEAN, mode="nearest")
valid = copy[1:-1, 1:-1]
print(f"góc trên trái, chèn 0: {zero[0, 0]:.4f}")
print(f"góc trên trái, sao chép biên: {copy[0, 0]:.4f}")
print("không tính ở biên: ảnh ra cỡ", valid.shape)
print("4 x 4 ô giữa giống nhau ở cả ba cách:", bool(np.allclose(zero[1:-1, 1:-1], valid)))


# === SNIPPET: corrconv | Tương quan và tích chập với cửa sổ không đối xứng ===
w_x = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=float)
corr = ndimage.correlate(I, w_x, mode="nearest")
conv = ndimage.convolve(I, w_x, mode="nearest")
print("hàng 3:", I[2].astype(int).tolist())
print("tương quan, hàng 3:", corr[2].astype(int).tolist())
print("tích chập, hàng 3:", conv[2].astype(int).tolist())


# === SNIPPET: opencv | cv2.filter2D tính tương quan, không lật cửa sổ ===
cv = cv2.filter2D(I, -1, w_x, borderType=cv2.BORDER_REPLICATE)
print("filter2D giống tương quan:", bool(np.allclose(cv, corr)))
print("filter2D giống tích chập:", bool(np.allclose(cv, conv)))
