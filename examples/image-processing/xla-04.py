"""XLA-04: Cửa sổ đơn vị, dịch chuyển, đạo hàm và trung bình (giáo trình 3.1.1-3.1.3, tr.62-65).

Ma trận của bài tập 3.2 (tr.85). Cửa sổ áp dụng bằng tương quan (3.2), biên sao chép điểm gần nhất.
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

w_u = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
w_t = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]])
w_x = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]])
w_y = np.array([[0, 0, 0], [0, -1, 0], [0, 1, 0]])


def apply(w: np.ndarray) -> np.ndarray:
    return ndimage.correlate(I, w.astype(float), mode="nearest")


# === SNIPPET: flat | Tổng hệ số quyết định vùng phẳng ra sao ===
flat = np.full((5, 5), 120.0)
for name, w in [("đơn vị", w_u), ("trung bình", np.ones((3, 3)) / 9), ("đạo hàm ngang", w_x)]:
    out = ndimage.correlate(flat, w.astype(float), mode="nearest")[2, 2]
    print(f"vùng phẳng 120, cửa sổ {name}: tổng hệ số {w.sum():g}, kết quả {out:g}")


# === SNIPPET: shift | Cửa sổ dịch chuyển (3.7) ===
print("hàng 3:", I[2].astype(int).tolist())
print("sau cửa sổ dịch chuyển:", apply(w_t)[2].astype(int).tolist())
print("ảnh ra giống ảnh vào:", bool(np.array_equal(apply(w_u), I)))


# === SNIPPET: derivative | Cửa sổ đạo hàm (3.8) và (3.9) ===
print("đạo hàm ngang, hàng 3:", apply(w_x)[2].astype(int).tolist())
print("cột 3:", I[:, 2].astype(int).tolist())
print("đạo hàm dọc, cột 3:", apply(w_y)[:, 2].astype(int).tolist())
print("w_x = w_t - w_u:", bool(np.array_equal(w_x, w_t - w_u)))
