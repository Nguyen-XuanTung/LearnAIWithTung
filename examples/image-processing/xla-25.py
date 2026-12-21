"""XLA-25: Bài tập chương 3 (giáo trình tr.85-87).

Mỗi bài tập 3.1-3.10 của sách có một bài tương tự với số liệu riêng ở đây.
Biên: lặp lại điểm gần nhất như tr.62. Cân bằng lược đồ: s = round((L - 1) T(r)),
làm tròn nửa lên, như bài Cân bằng lược đồ xám. Chỉ số theo NumPy: u theo hàng, v theo cột.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]


def show(name: str, A: np.ndarray) -> None:
    print(name)
    for row in np.asarray(A).tolist():
        print("  " + " ".join(f"{v:>5.2f}" if isinstance(v, float) else f"{v:>5}" for v in row))


def equalize_map(img: np.ndarray, L: int) -> dict[int, int]:
    """Bảng ánh xạ (3.28) cho các mức có trong ảnh, làm tròn nửa lên."""
    levels, counts = np.unique(img, return_counts=True)
    acc, out = 0, {}
    for r, n in zip(levels.tolist(), counts.tolist()):
        acc += n
        out[r] = int(Fraction(acc * (L - 1), img.size) + Fraction(1, 2))
    return out


def apply(img: np.ndarray, m: dict[int, int]) -> np.ndarray:
    return np.vectorize(m.get)(img)


# === SNIPPET: cost | BT 3.1: đếm số phép nhân và phép cộng ===
def window_naive(f: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Trượt cửa sổ theo định nghĩa, đếm từng phép nhân và phép cộng."""
    n = w.shape[0]
    r = n // 2
    P = np.pad(f, r, mode="edge")
    out = np.zeros(f.shape)
    mul = add = 0
    for x in range(f.shape[0]):
        for y in range(f.shape[1]):
            acc = 0.0
            for s in range(n):
                for t in range(n):
                    term = w[s, t] * P[x + s, y + t]
                    mul += 1
                    if s or t:
                        add += 1
                    acc += term
            out[x, y] = acc
    return out, mul, add


small = np.arange(42).reshape(6, 7) % 5
_, mul, add = window_naive(small, np.ones((3, 3)) / 9)
print(f"ảnh 6 x 7, cửa sổ 3 x 3: đếm được {mul} phép nhân, {add} phép cộng")
print(f"công thức M N n^2 = {6 * 7 * 9}, M N (n^2 - 1) = {6 * 7 * 8}")
M, N, n = 480, 640, 5
print(f"ảnh {M} x {N}, cửa sổ {n} x {n}: {M * N * n * n:,} phép nhân, {M * N * (n * n - 1):,} phép cộng")
print(f"bỏ qua biên: {(M - n + 1) * (N - n + 1) * n * n:,} phép nhân")
print(f"tách thành 1 x {n} rồi {n} x 1: {M * N * 2 * n:,} phép nhân")

# === SNIPPET: mean | BT 3.2: cửa sổ trung bình 3 x 3 ===
K = np.array([
    [2, 3, 3, 1, 1],
    [2, 5, 6, 4, 1],
    [3, 6, 9, 7, 2],
    [1, 4, 7, 5, 2],
    [1, 1, 2, 2, 3],
])
sums = ndimage.correlate(K, np.ones((3, 3), dtype=int), mode="nearest")
show("tổng 3 x 3 (biên lặp lại):", sums)
show("chia 9, làm tròn 2 chữ số:", (sums / 9).round(2))
print("khớp với trượt cửa sổ theo định nghĩa:", bool(np.allclose(window_naive(K, np.ones((3, 3)) / 9)[0], sums / 9)))

# === SNIPPET: morph | BT 3.3: xói mòn và mở rộng xám 3 x 3 ===
show("xói mòn (nhỏ nhất trong cửa sổ):", ndimage.grey_erosion(K, size=(3, 3), mode="nearest"))
show("mở rộng (lớn nhất trong cửa sổ):", ndimage.grey_dilation(K, size=(3, 3), mode="nearest"))
Bk = (K >= 4).astype(int)  # cách hiểu thứ hai: ngưỡng trước, rồi làm trên ảnh nhị phân
show("ảnh nhị phân K >= 4:", Bk)
square = np.ones((3, 3), dtype=bool)
show("xói mòn nhị phân (ngoài ảnh là 0):", ndimage.binary_erosion(Bk, square, border_value=0).astype(int))
show("mở rộng nhị phân:", ndimage.binary_dilation(Bk, square, border_value=0).astype(int))

# === SNIPPET: flat | BT 3.4: vì sao lược đồ sau cân bằng không phẳng ===
E = np.array([[1, 1, 2, 4], [1, 2, 2, 6], [1, 2, 4, 6], [1, 1, 2, 4]])
L = 8
print("lược đồ trước:", np.bincount(E.ravel(), minlength=L).tolist())
m1 = equalize_map(E, L)
print("ánh xạ:", m1)
E1 = apply(E, m1)
print("lược đồ sau: ", np.bincount(E1.ravel(), minlength=L).tolist())
print("lược đồ phẳng lý tưởng: 2 điểm mỗi mức")

# === SNIPPET: twice | BT 3.5: cân bằng lần hai ===
m2 = equalize_map(E1, L)
print("ánh xạ lần hai:", m2)
print("lần hai không đổi gì:", bool(np.array_equal(apply(E1, m2), E1)))
rocket = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "samples" / "rocket.png").convert("L"))
r1 = apply(rocket, equalize_map(rocket, 256))
print("ảnh rocket, lần hai không đổi gì:", bool(np.array_equal(apply(r1, equalize_map(r1, 256)), r1)))

# === SNIPPET: constant | BT 3.6: H là hằng số ===
f = np.array([[3, 0, 2], [1, 4, 1], [2, 0, 3]], dtype=float)
A = 3
g = np.fft.ifft2(A * np.fft.fft2(f))
print("H = 3, ảnh kết quả:", (g.real.round(6) + 0.0).astype(int).tolist())
print("bằng 3 f:", bool(np.allclose(g, 3 * f)))

# === SNIPPET: conj | BT 3.7: lấy liên hợp phức của phổ ===
f = np.arange(1, 10, dtype=float).reshape(3, 3)
g = np.fft.ifft2(np.conj(np.fft.fft2(f))).real.round(6)
print("ảnh gốc:", f.astype(int).tolist())
print("kết quả:", g.astype(int).tolist())
idx = (-np.arange(3)) % 3
print("bằng f(-x, -y):", bool(np.array_equal(g, f[idx][:, idx])))
print("bằng xoay 180° rồi dời vòng một điểm:", bool(np.array_equal(g, np.roll(np.rot90(f, 2), 1, axis=(0, 1)))))

# === SNIPPET: symmetric | BT 3.8: H thực và đối xứng ===
S = 6
k = np.minimum(np.arange(S), S - np.arange(S))  # khoảng cách tới gốc theo vòng: 0 1 2 3 2 1
H = 1 / (1 + (k[:, None] ** 2 + k[None, :] ** 2) / 4)
print("H thực, H(u, v) = H(-u, -v):", bool(np.allclose(H, H[(-np.arange(S)) % S][:, (-np.arange(S)) % S])))
h = np.fft.ifft2(H)
print("h thực (phần ảo nhỏ hơn 1e-12):", bool(np.abs(h.imag).max() < 1e-12))
hi = (-np.arange(S)) % S
print("h(x, y) = h(-x, -y):", bool(np.allclose(h.real, h.real[hi][:, hi])))
H2 = H.copy()
H2[0, 1] = 2  # vẫn thực nhưng hết đối xứng
print("H thực nhưng không đối xứng thì h có phần ảo:", bool(np.abs(np.fft.ifft2(H2).imag).max() > 0.01))

# === SNIPPET: shift | BT 3.9: nhân phổ với một thừa số pha ===
p = np.arange(25, dtype=float).reshape(5, 5)
U, V = np.mgrid[0:5, 0:5]
a, b = 2, 3
q = np.fft.ifft2(np.fft.fft2(p) * np.exp(-2j * np.pi * (U * a + V * b) / 5)).real.round(6)
print("(a, b) = (2, 3), hàng đầu của kết quả:", q.astype(int).tolist()[0])
print("bằng dời vòng 2 hàng xuống, 3 cột sang phải:", bool(np.array_equal(q, np.roll(p, (a, b), axis=(0, 1)))))
odd = np.fft.ifft2(np.fft.fft2(p) * np.exp(-1j * (U * 1 + V * 1)))
print("thừa số e^{-i(u + v)}, không có 2π/M: phần ảo lớn nhất", round(float(np.abs(odd.imag).max()), 2))

# === SNIPPET: neighbours | BT 3.10: trung bình các điểm lân cận ===
S = 8
u, v = np.mgrid[0:S, 0:S]
diag = np.zeros((S, S))
for dx, dy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
    diag[dx % S, dy % S] = 0.25
H_diag = np.fft.fft2(diag)
print("bốn điểm chéo: H = cos(2πu/8) cos(2πv/8):", bool(np.allclose(H_diag, np.cos(2 * np.pi * u / S) * np.cos(2 * np.pi * v / S))))
cross = np.zeros((S, S))
for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
    cross[dx % S, dy % S] = 0.25
H_cross = np.fft.fft2(cross)
print("bốn điểm trên dưới trái phải: H = (cos(2πu/8) + cos(2πv/8))/2:", bool(np.allclose(H_cross, (np.cos(2 * np.pi * u / S) + np.cos(2 * np.pi * v / S)) / 2)))
for name, Hm in [("chéo", H_diag), ("chữ thập", H_cross)]:
    vals = [round(float(Hm[i, j].real), 2) + 0.0 for i, j in [(0, 0), (0, 4), (4, 4)]]
    print(f"{name}: H(0,0), H(0,4), H(4,4) = {vals}")
board = (-1.0) ** (u + v)  # ô bàn cờ, tần số (4, 4)
avg_diag = ndimage.correlate(board, np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]]) / 4, mode="wrap")
print("ô bàn cờ sau trung bình bốn điểm chéo không đổi:", bool(np.allclose(avg_diag, board)))
