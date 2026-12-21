"""XLA-05: Opening và closing (giáo trình mục 3.3.3, tr.71-74).

Opening (3.18): A ∘ B = (A ⊖ B) ⊕ B. Closing (3.19): A • B = (A ⊕ B) ⊖ B.
Xói mòn và mở rộng theo (3.16), (3.17) như bài Xói mòn và mở rộng; ngoài ảnh coi là 0.
Độ lệch của cấu tử viết theo (hàng, cột).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]


def erode(A: np.ndarray, B: list[tuple[int, int]]) -> np.ndarray:
    h, w = A.shape
    out = np.zeros_like(A)
    for r in range(h):
        for c in range(w):
            out[r, c] = all(0 <= r + dr < h and 0 <= c + dc < w and A[r + dr, c + dc] for dr, dc in B)
    return out


def dilate(A: np.ndarray, B: list[tuple[int, int]]) -> np.ndarray:
    h, w = A.shape
    out = np.zeros_like(A)
    for r in range(h):
        for c in range(w):
            out[r, c] = any(0 <= r - dr < h and 0 <= c - dc < w and A[r - dr, c - dc] for dr, dc in B)
    return out


def opening(A, B):
    return dilate(erode(A, B), B)


def closing(A, B):
    return erode(dilate(A, B), B)


def show(M: np.ndarray) -> None:
    for row in M.astype(int):
        print("  ", " ".join(str(v) for v in row))


def count(M: np.ndarray) -> tuple[int, int]:
    """Số vùng trắng và số lỗ (vùng đen không chạm mép), liên thông 4 như sim."""
    objects = ndimage.label(M)[1]
    lab, n = ndimage.label(~M)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    holes = len(set(range(1, n + 1)) - border)
    return objects, holes


SQUARE3 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
CROSS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]

# Khối 4 x 4, một chỗ lồi rộng 1 điểm ở hàng 3 và một chấm lẻ ở góc.
A = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=bool,
)

# Khối 5 x 5 có một lỗ ở giữa và một khe ở cạnh dưới.
C = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=bool,
)


# === SNIPPET: open_hand | Opening tính tay: xói mòn rồi mở rộng ===
E = erode(A, SQUARE3)
O = dilate(E, SQUARE3)
print("A ⊖ B:")
show(E)
print("(A ⊖ B) ⊕ B:")
show(O)
print("số điểm 1:", int(A.sum()), "->", int(E.sum()), "->", int(O.sum()))


# === SNIPPET: close_hand | Closing tính tay: mở rộng rồi xói mòn ===
D = dilate(C, SQUARE3)
print("C ⊕ B:")
show(D)
print("(C ⊕ B) ⊖ B:")
show(erode(D, SQUARE3))
print("closing với chữ thập:")
show(closing(C, CROSS))


# === SNIPPET: union | Công thức (3.20): hợp các bản dời của B nằm gọn trong A ===
U = np.zeros_like(A)
h, w = A.shape
for r in range(h):
    for c in range(w):
        pts = [(r + dr, c + dc) for dr, dc in SQUARE3]
        if all(0 <= y < h and 0 <= x < w and A[y, x] for y, x in pts):
            for y, x in pts:
                U[y, x] = True
print("hợp các bản dời bằng opening:", bool(np.array_equal(U, opening(A, SQUARE3))))
for B, name in [(CROSS, "chữ thập"), ([(0, 0), (0, 1), (1, 1)], "cấu tử lệch 3 điểm")]:
    U = np.zeros_like(A)
    for r in range(h):
        for c in range(w):
            pts = [(r + dr, c + dc) for dr, dc in B]
            if all(0 <= y < h and 0 <= x < w and A[y, x] for y, x in pts):
                for y, x in pts:
                    U[y, x] = True
    print(f"  với {name}:", bool(np.array_equal(U, opening(A, B))))


# === SNIPPET: closing_point | Cách đọc closing ở tr.73, với ≠ và với = ===
Cl = closing(C, SQUARE3)
P = np.pad(C, 2)  # đủ rộng để mọi bản dời chứa một điểm của C đều nằm trong khung
ok_ne, ok_eq = True, True
for r in range(h):
    for c in range(w):
        # mọi bản dời (B)z chứa w = (r, c): z = w - b với b thuộc B
        touches = [any(P[r - br + dr + 2, c - bc + dc + 2] for dr, dc in SQUARE3) for br, bc in SQUARE3]
        ok_ne &= bool(Cl[r, c]) == all(touches)
        ok_eq &= bool(Cl[r, c]) == (not any(touches))
print("w thuộc closing khi mọi bản dời chứa w đều chạm C (≠ ∅):", ok_ne)
print("đọc theo bản in (= ∅):", ok_eq)


# === SNIPPET: properties | Các tính chất ở tr.73-74 ===
O1 = opening(A, SQUARE3)
C1 = closing(C, SQUARE3)
print("opening nằm trong A:", bool((O1 <= A).all()), "| C nằm trong closing:", bool((C <= C1).all()))
print("opening hai lần bằng một lần:", bool(np.array_equal(opening(O1, SQUARE3), O1)))
print("closing hai lần bằng một lần:", bool(np.array_equal(closing(C1, SQUARE3), C1)))
A2 = A.copy()
A2[5, 1:4] = True  # thêm điểm vào A, được D chứa A
print("A nằm trong D thì opening của A nằm trong opening của D:", bool((O1 <= opening(A2, SQUARE3)).all()))


# === SNIPPET: duality | Đối ngẫu (3.21): phần bù của closing là opening của phần bù ===
L = [(0, 0), (0, 1), (1, 1)]  # cấu tử lệch
L_hat = [(-r, -c) for r, c in L]
pad = 4
Pc = np.pad(C, pad)
left = ~closing(Pc, L)
right_hat = opening(~Pc, L_hat)
right = opening(~Pc, L)
inner = (slice(pad, -pad), slice(pad, -pad))
print("(C • L) bù = (C bù) ∘ L̂:", bool(np.array_equal(left[inner], right_hat[inner])))
print("nếu quên lật (dùng L):", bool(np.array_equal(left[inner], right[inner])))


# === SNIPPET: horse | Dọn một hình bóng có nhiễu ===
g = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "samples" / "horse.png").convert("L")) < 128
H = g if g.mean() < 0.5 else ~g
rng = np.random.default_rng(5)
N = H.copy()
N[rng.random(H.shape) < 0.02] = True  # chấm trắng rải khắp ảnh
N[(rng.random(H.shape) < 0.02) & H] = False  # lỗ đen bên trong con ngựa
sq = np.ones((3, 3), bool)
results = {
    "ảnh có nhiễu": N,
    "opening": ndimage.binary_opening(N, sq),
    "closing": ndimage.binary_closing(N, sq),
    "opening rồi closing": ndimage.binary_closing(ndimage.binary_opening(N, sq), sq),
}
for name, M in results.items():
    obj, holes = count(M)
    wrong = int((M != H).sum())
    print(f"{name}: {obj} vùng, {holes} lỗ, sai {wrong} điểm")


# === SNIPPET: coins | Ảnh đồng xu tách ngưỡng, như trong sim ===
coins = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "coins.png").convert("L"))
T = coins > 106
for name, M in [
    ("sau tách ngưỡng", T),
    ("closing 3 x 3", ndimage.binary_erosion(ndimage.binary_dilation(T, sq), sq)),
    ("opening 3 x 3", ndimage.binary_dilation(ndimage.binary_erosion(T, sq), sq)),
    ("opening rồi closing", ndimage.binary_erosion(ndimage.binary_dilation(ndimage.binary_dilation(ndimage.binary_erosion(T, sq), sq), sq), sq)),
]:
    obj, holes = count(M)
    print(f"{name:20s}: {obj:4d} vùng, {holes:4d} lỗ")


# === SNIPPET: gray | Opening và closing ảnh xám trên một hàng ===
row = np.array([3, 3, 9, 3, 3, 7, 7, 7, 3, 1, 3, 3])
print("hàng gốc:      ", row.tolist())
print("opening rộng 3:", ndimage.grey_opening(row, size=3, mode="nearest").tolist())
print("closing rộng 3:", ndimage.grey_closing(row, size=3, mode="nearest").tolist())


# === SNIPPET: library | Trong thư viện ===
u8 = A.astype(np.uint8)
k = np.ones((3, 3), np.uint8)
print("cv2.morphologyEx OPEN bằng (3.18):", bool(np.array_equal(cv2.morphologyEx(u8, cv2.MORPH_OPEN, k).astype(bool), opening(A, SQUARE3))))
print("scipy binary_opening bằng (3.18):", bool(np.array_equal(ndimage.binary_opening(A, sq), opening(A, SQUARE3))))
edge = np.zeros((6, 6), bool)
edge[:, :3] = True  # vật chạm mép trái
print("vật chạm mép, scipy binary_closing còn giữ cột 0:", bool(ndimage.binary_closing(edge, sq)[:, 0].all()))
print("vật chạm mép, cv2 MORPH_CLOSE còn giữ cột 0:", bool(cv2.morphologyEx(edge.astype(np.uint8), cv2.MORPH_CLOSE, k)[:, 0].all()))


# === SNIPPET: exercise | Bài tự kiểm tra ===
X = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 1, 1, 0],
        [0, 1, 1, 1, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=bool,
)
print("X ∘ vuông 3 x 3:")
show(opening(X, SQUARE3))
print("X • vuông 3 x 3:")
show(closing(X, SQUARE3))
r2 = np.array([5, 5, 1, 5, 5, 0, 0, 5, 5, 8, 8, 5, 5])
print("hàng:", r2.tolist())
print("closing rộng 3:", ndimage.grey_closing(r2, size=3, mode="nearest").tolist())
print("opening rộng 3:", ndimage.grey_opening(r2, size=3, mode="nearest").tolist())
