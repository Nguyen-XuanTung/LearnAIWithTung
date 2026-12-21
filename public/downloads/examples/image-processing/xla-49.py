"""XLA-49: Đọc thêm: tích chập (giáo trình Phụ lục A.3, tr.248-253).

Tích chập rời rạc (A.68): (f ⊗ g)(x) = tổng theo k của f(k) g(x - k): lật g, trượt, nhân, cộng.
Tương quan (3.2, tr.61) thì không lật. Các ví dụ dùng số mới, không chép ví dụ của sách.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage, signal

ROOT = Path(__file__).resolve().parents[2]


# === SNIPPET: by_hand | Tích chập một chiều tính tay ===
f = np.array([2, 1, 3])
g = np.array([1, 2])
for x in range(len(f) + len(g) - 1):
    terms = [(int(f[k]), int(g[x - k])) for k in range(len(f)) if 0 <= x - k < len(g)]
    print(f"x = {x}: " + " + ".join(f"{a}·{b}" for a, b in terms) + f" = {sum(a * b for a, b in terms)}")
print("np.convolve:", np.convolve(f, g).tolist())


# === SNIPPET: corr | Không lật thì là tương quan ===
print("tích chập f ⊗ g:", np.convolve(f, g).tolist())
print("tích chập g ⊗ f:", np.convolve(g, f).tolist())
print("tương quan f với g:", np.correlate(f, g, mode="full").tolist())
print("tương quan g với f:", np.correlate(g, f, mode="full").tolist())


# === SNIPPET: delta | Xung đơn vị giữ nguyên, xung lệch thì dịch ===
row = np.array([10, 40, 90, 40, 10, 0, 0])
print("hàng ảnh:              ", row.tolist())
print("⊗ [0, 1, 0]:           ", np.convolve(row, [0, 1, 0], mode="same").tolist())
print("⊗ [0, 0, 0, 0, 1]:     ", np.convolve(row, [0, 0, 0, 0, 1], mode="same").tolist())


# === SNIPPET: assoc | Làm mờ hai lần bằng một lần ===
box = np.array([1, 1, 1])
print("hộp ⊗ hộp =", np.convolve(box, box).tolist())
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"), dtype=float)
box2 = np.ones((3, 3)) / 9
twice = signal.convolve2d(signal.convolve2d(cam, box2), box2)
once = signal.convolve2d(cam, signal.convolve2d(box2, box2))
print("lọc hộp 3 × 3 hai lần, so với một lần bằng cửa sổ 5 × 5 tương ứng: sai khác lớn nhất", float(np.abs(twice - once).max().round(9)))


# === SNIPPET: separable | Sobel tách thành hai cửa sổ một chiều ===
smooth = np.array([[1], [2], [1]])
diff = np.array([[-1, 0, 1]])
print("[1, 2, 1] dọc ⊗ [-1, 0, 1] ngang =", signal.convolve2d(smooth, diff).tolist())
sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
print("bằng cửa sổ Sobel Sx (6.19):", bool(np.array_equal(smooth @ diff, sx)))
print("phép nhân mỗi điểm: 3 × 3 là 9, hai lần một chiều là 3 + 3 = 6")


# === SNIPPET: fourier | Tích chập thành phép nhân trong miền tần số ===
a = np.array([3.0, 1, 4, 1, 5, 9, 2, 6])
b = np.array([1.0, 2, 1, 0, 0, 0, 0, 0])
N = len(a)
direct = np.array([sum(a[k] * b[(x - k) % N] for k in range(N)) for x in range(N)])  # tích chập vòng
via_fft = np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)).real
print("tích chập vòng trực tiếp:", direct.astype(int).tolist())
print("qua FFT, nhân phổ:       ", np.round(via_fft).astype(int).tolist())


# === SNIPPET: continuous | Hai hàm hộp liên tục ===
def box_conv(x: float, h1: float, w1: float, h2: float, w2: float) -> float:
    """Hộp cao h1 trên [0, w1] chập với hộp cao h2 trên [0, w2]: h1 · h2 · độ dài phần giao của [0, w1] và [x - w2, x]."""
    return h1 * h2 * max(0.0, min(w1, x) - max(0.0, x - w2))


for x in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    print(f"(f ⊗ g)({x}) = {box_conv(x, 1, 2, 0.5, 1):.2f}")
dx = 0.001
grid = np.arange(0, 4, dx)
numeric = np.convolve((grid < 2) * 1.0, (grid < 1) * 0.5)[: len(grid)] * dx
print("lệch lớn nhất so với tích phân số (bước 0,001):", round(float(max(abs(numeric[i] - box_conv(i * dx, 1, 2, 0.5, 1)) for i in range(len(grid)))), 3))


# === SNIPPET: sizes | Ba kích thước đầu ra ===
img = np.arange(16).reshape(4, 4)
k = np.ones((3, 3))
for mode in ("full", "same", "valid"):
    print(f"{mode:5s}: {signal.convolve2d(img, k, mode=mode).shape}")


# === SNIPPET: library | Thư viện nào lật, thư viện nào không ===
shift = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]])
pic = np.zeros((3, 5), dtype=int)
pic[1, 2] = 9
print("ndimage.convolve, hàng giữa: ", ndimage.convolve(pic, shift, mode="constant")[1].tolist())
print("ndimage.correlate, hàng giữa:", ndimage.correlate(pic, shift, mode="constant")[1].tolist())


# === SNIPPET: exercise | Bài tự kiểm tra ===
print("[3, 0, 2, 1] ⊗ [1, -1] =", np.convolve([3, 0, 2, 1], [1, -1]).tolist())
for x in (0.5, 1.0, 2.0, 3.0, 3.5, 4.0):
    print(f"hộp cao 2 rộng 1 ⊗ hộp cao 1 rộng 3, tại x = {x}: {box_conv(x, 2, 1, 1, 3):g}")
