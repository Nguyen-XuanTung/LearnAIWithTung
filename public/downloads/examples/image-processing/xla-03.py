"""XLA-03: Lược đồ xám và cân bằng lược đồ xám (giáo trình tr.75-86).

Ánh xạ s_k = round((L - 1) T(r_k)), làm tròn nửa lên, như bài giảng. So sánh với cách nhân L
của Hình 3.16 (tr.79) và kiểm tra việc cân bằng hai lần.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

L = 8  # ảnh 3 bit


def equalize(img: np.ndarray, scale: int = L - 1) -> tuple[dict[int, int], np.ndarray]:
    levels, counts = np.unique(img, return_counts=True)
    total = img.size
    acc = 0
    mapping = {}
    for r, n in zip(levels.tolist(), counts.tolist()):
        acc += n
        mapping[r] = int(Fraction(acc * scale, total) + Fraction(1, 2))  # làm tròn nửa lên, tính chính xác
    return mapping, np.vectorize(mapping.get)(img)


def table(img: np.ndarray) -> None:
    levels, counts = np.unique(img, return_counts=True)
    acc = 0
    for r, n in zip(levels.tolist(), counts.tolist()):
        acc += n
        print(f"  r = {r}: n = {n}, T = {acc}/{img.size}, 7 T = {7 * acc / img.size:.4f}")


# === SNIPPET: worked | Ví dụ tính tay trong bài ===
A = np.array([[2, 3, 3, 2], [3, 4, 4, 3], [3, 4, 5, 3], [2, 4, 5, 2]])
print("=== 1. Ảnh 4 x 4 của bài ===")
table(A)
mapping, out = equalize(A)
print("ánh xạ:", mapping)
print("ảnh kết quả:", out.tolist())
print("lược đồ mới:", np.bincount(out.ravel(), minlength=L).tolist())
print("nhân với L như Hình 3.16:", equalize(A, L)[0])


# === SNIPPET: twice | Cân bằng thêm một lần ===
again, out2 = equalize(out)
print("\n=== 2. Cân bằng ảnh kết quả thêm một lần ===")
print("ánh xạ:", again, " ảnh không đổi:", bool(np.array_equal(out, out2)))


# === SNIPPET: exercises | Đáp án bài tự làm ===
B = np.array([[0, 1, 1, 0], [1, 2, 2, 1], [1, 2, 3, 1], [0, 1, 1, 4]])
print("\n=== 3. Bài 1 ===")
table(B)
mb, ob = equalize(B)
print("ánh xạ:", mb)
print("ảnh kết quả:", ob.tolist())
print("Bài 2, cân bằng lần hai không đổi:", bool(np.array_equal(ob, equalize(ob)[1])))
C = np.full((4, 4), 3)
print("Bài 3, ảnh toàn mức 3 ->", equalize(C)[0])
