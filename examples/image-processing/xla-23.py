"""XLA-23: Xói mòn và mở rộng (giáo trình mục 3.3.1-3.3.2, tr.68-71).

Ảnh nhị phân là tập A các điểm bằng 1. Cấu tử B là tập các độ lệch quanh gốc (0, 0).
Xói mòn (3.16): A ⊖ B = {z | (B)z ⊆ A}. Mở rộng (3.17): A ⊕ B = {z | (B̂)z ∩ A ≠ ∅}.
Ngoài ảnh coi là 0. Độ lệch viết theo (hàng, cột).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]


def erode(A: np.ndarray, B: list[tuple[int, int]]) -> np.ndarray:
    """(3.16): z được giữ khi mọi điểm z + b, b thuộc B, đều nằm trong A."""
    h, w = A.shape
    out = np.zeros_like(A)
    for r in range(h):
        for c in range(w):
            out[r, c] = all(0 <= r + dr < h and 0 <= c + dc < w and A[r + dr, c + dc] for dr, dc in B)
    return out


def dilate(A: np.ndarray, B: list[tuple[int, int]]) -> np.ndarray:
    """(3.17): z được giữ khi B̂ dời tới z chạm A, tức có b thuộc B với z - b nằm trong A."""
    h, w = A.shape
    out = np.zeros_like(A)
    for r in range(h):
        for c in range(w):
            out[r, c] = any(0 <= r - dr < h and 0 <= c - dc < w and A[r - dr, c - dc] for dr, dc in B)
    return out


SQUARE3 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
CROSS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


def show(M: np.ndarray) -> None:
    for row in M.astype(int):
        print("  ", " ".join(str(v) for v in row))


# === SNIPPET: sets | Đối xứng và tịnh tiến cấu tử ===
B = [(0, 0), (0, 1), (1, 1)]
print("B           =", B)
print("B̂ (3.14)    =", [(-r, -c) for r, c in B])
print("(B)z, z = (2, 3) (3.15) =", [(r + 2, c + 3) for r, c in B])


# === SNIPPET: erode_hand | Xói mòn tính tay ===
A = np.zeros((6, 7), dtype=bool)
A[1:5, 1:6] = True  # khối 4 x 5
A[2, 6] = True  # một mẩu lồi ra bên phải
print("A:")
show(A)
print("A ⊖ vuông 3 x 3:")
show(erode(A, SQUARE3))


# === SNIPPET: dilate_hand | Mở rộng tính tay ===
P = np.zeros((6, 7), dtype=bool)
P[1:5, 1] = True
P[1:5, 3] = True  # hai cột cách nhau một khe rộng 1
P[4, 5] = True  # một chấm lẻ
print("P:")
show(P)
print("P ⊕ chữ thập:")
show(dilate(P, CROSS))


# === SNIPPET: reflect | Vì sao (3.17) phải lật cấu tử ===
dot = np.zeros((5, 5), dtype=bool)
dot[2, 2] = True
R = [(0, 0), (0, 1)]  # gốc và ô bên phải gốc
print("một điểm ⊕ R, theo (3.17):")
show(dilate(dot, R))
print("nếu quên lật (dùng R thay cho R̂ trong 3.17):")
show(dilate(dot, [(-r, -c) for r, c in R]))


# === SNIPPET: minmax | Xói mòn là lấy nhỏ nhất, mở rộng là lấy lớn nhất ===
print("xói mòn bằng lấy nhỏ nhất trong cửa sổ 3 x 3:", bool(np.array_equal(erode(A, SQUARE3), ndimage.minimum_filter(A, 3, mode="constant", cval=0))))
print("mở rộng bằng lấy lớn nhất trong cửa sổ 3 x 3:", bool(np.array_equal(dilate(A, SQUARE3), ndimage.maximum_filter(A, 3, mode="constant", cval=0))))


# === SNIPPET: sizes | Khối vuông co lại và phình ra bao nhiêu ===
Q = np.zeros((16, 16), dtype=bool)
Q[3:13, 3:13] = True  # khối 10 x 10, hàng và cột 3..12
for k in (3, 5):
    W = [(dr, dc) for dr in range(-(k // 2), k // 2 + 1) for dc in range(-(k // 2), k // 2 + 1)]
    e, d = erode(Q, W), dilate(Q, W)
    print(f"cấu tử {k} x {k}: xói mòn còn {int(e.any(1).sum())} x {int(e.any(0).sum())}, mở rộng thành {int(d.any(1).sum())} x {int(d.any(0).sum())}")
for name, origin in [("gốc ở ô (1, 1)", (1, 1)), ("gốc ở ô (2, 2)", (2, 2))]:
    W4 = [(dr - origin[0], dc - origin[1]) for dr in range(4) for dc in range(4)]
    e = erode(Q, W4)
    rows = np.nonzero(e.any(1))[0]
    print(f"cấu tử 4 x 4, {name}: còn {len(rows)} x {int(e.any(0).sum())}, từ hàng {rows[0]} tới {rows[-1]}")


# === SNIPPET: horse | Trên một hình bóng thật ===
g = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "samples" / "horse.png").convert("L")) < 128
H = g if g.mean() < 0.5 else ~g
for name, k in [("gốc", 0), ("xói mòn 3 x 3", -3), ("xói mòn 7 x 7", -7), ("mở rộng 3 x 3", 3), ("mở rộng 7 x 7", 7)]:
    if k == 0:
        M = H
    elif k < 0:
        M = ndimage.binary_erosion(H, np.ones((-k, -k), bool))
    else:
        M = ndimage.binary_dilation(H, np.ones((k, k), bool))
    print(f"{name:14s}: {int(M.sum()):6d} điểm, {ndimage.label(M)[1]} mảnh")


# === SNIPPET: gray | Ảnh xám: nhỏ nhất và lớn nhất ===
Z = np.array([[12, 40, 35], [80, 50, 90], [20, 60, 30]])
print("vùng 3 x 3:", Z.tolist())
print("xói mòn (nhỏ nhất):", int(Z.min()), "| mở rộng (lớn nhất):", int(Z.max()))
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L")).astype(float)
for name, out in [
    ("gốc", cam),
    ("trung vị 5 x 5", ndimage.median_filter(cam, 5, mode="nearest")),
    ("xói mòn 5 x 5", ndimage.grey_erosion(cam, size=(5, 5), mode="nearest")),
    ("mở rộng 5 x 5", ndimage.grey_dilation(cam, size=(5, 5), mode="nearest")),
]:
    print(f"trung bình, {name}: {out.mean():.1f}")


# === SNIPPET: library | Trong thư viện ===
K = np.array([[0, 0, 0], [0, 1, 1], [0, 0, 0]], dtype=np.uint8)  # tâm và ô bên phải tâm
d8 = dot.astype(np.uint8)
print("scipy binary_dilation:", ndimage.binary_dilation(dot, structure=K.astype(bool))[2].astype(int).tolist())
print("cv2.dilate:           ", cv2.dilate(d8, K)[2].tolist())
print("cv2.dilate với cấu tử đã lật:", cv2.dilate(d8, K[::-1, ::-1].copy())[2].tolist())
print("cv2.erode bằng (3.16):", bool(np.array_equal(cv2.erode(A.astype(np.uint8), K, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool), erode(A, [(0, 0), (0, 1)]))))


# === SNIPPET: exercise | Bài tự kiểm tra ===
E = np.zeros((5, 6), dtype=bool)
E[1:4, 1:5] = True
E[0, 4] = True
print("E ⊖ chữ thập:")
show(erode(E, CROSS))
print("E ⊕ chữ thập:")
show(dilate(E, CROSS))
J = np.array([[5, 1, 7, 2], [3, 8, 6, 4], [9, 2, 5, 7], [4, 6, 3, 8]])
print("J xói mòn 3 x 3 (biên lặp lại):")
show(ndimage.grey_erosion(J, size=(3, 3), mode="nearest"))
print("J mở rộng 3 x 3 (biên lặp lại):")
show(ndimage.grey_dilation(J, size=(3, 3), mode="nearest"))
print("bỏ qua ô ngoài ảnh cho cùng kết quả:", bool(np.array_equal(ndimage.minimum_filter(J, 3, mode="nearest"), ndimage.generic_filter(J.astype(float), np.nanmin, 3, mode="constant", cval=np.nan))))
