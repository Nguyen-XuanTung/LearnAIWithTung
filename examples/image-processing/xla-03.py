"""XLA-03: Cân bằng lược đồ xám (giáo trình mục 3.4.2, tr.76-80).

Ánh xạ s_k = round((L - 1) T(r_k)) với T(r_k) = Σ_{j ≤ k} n_j / n (3.28), làm tròn nửa lên.
So sánh với cách nhân L của Hình 3.16 (tr.79) và kiểm tra việc cân bằng hai lần.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "public" / "images" / "xla"


def gray(name: str) -> np.ndarray:
    path = IMG / f"{name}.png" if (IMG / f"{name}.png").exists() else IMG / "samples" / f"{name}.png"
    return np.asarray(Image.open(path).convert("L"))


def mapping(img: np.ndarray, scale: int) -> dict[int, int]:
    """Bảng ánh xạ cho các mức có trong ảnh, tính bằng phân số để làm tròn đúng."""
    levels, counts = np.unique(img, return_counts=True)
    acc, out = 0, {}
    for r, n in zip(levels.tolist(), counts.tolist()):
        acc += n
        out[r] = int(Fraction(acc * scale, img.size) + Fraction(1, 2))  # làm tròn nửa lên
    return out


def equalize(img: np.ndarray, levels: int = 256) -> np.ndarray:
    c = np.cumsum(np.bincount(img.ravel(), minlength=levels)) / img.size
    return np.floor((levels - 1) * c + 0.5).astype(np.uint8)[img]


def apply(img: np.ndarray, m: dict[int, int]) -> np.ndarray:
    return np.vectorize(m.get)(img)


# === SNIPPET: hand | Tính tay trên ảnh 3 bit ===
L = 8
A = np.array([[2, 3, 3, 2], [3, 4, 4, 3], [3, 4, 5, 3], [2, 4, 5, 2]])
levels, counts = np.unique(A, return_counts=True)
acc = 0
for r, n in zip(levels.tolist(), counts.tolist()):
    acc += n
    print(f"r = {r}: n = {n}, T = {acc}/16 = {acc / 16:.3f}, 7T = {7 * acc / 16:.3f}")
mA = mapping(A, L - 1)
out = apply(A, mA)
print("ánh xạ:", mA)
print("ảnh mới:", out.tolist())
print("lược đồ mới:", np.bincount(out.ravel(), minlength=L).tolist())


# === SNIPPET: scale_L | Nhân với L như Hình 3.16 ===
print("nhân L - 1 = 7:", mapping(A, L - 1))
print("nhân L = 8:    ", mapping(A, L))


# === SNIPPET: twice | Cân bằng thêm một lần ===
again = mapping(out, L - 1)
print("ánh xạ lần hai:", again)
print("ảnh không đổi:", bool(np.array_equal(apply(out, again), out)))
print("nhân L, lần hai cũng không đổi:", bool(np.array_equal(apply(apply(A, mapping(A, L)), mapping(apply(A, mapping(A, L)), L)), apply(A, mapping(A, L)))))


# === SNIPPET: continuous | Bản liên tục: ánh xạ bằng hàm phân phối cho phân bố đều ===
rng = np.random.default_rng(1)
r = np.sqrt(rng.random(100_000))  # mật độ p_r(r) = 2r trên [0, 1], nhiều điểm sáng
s = r**2  # T(r) = tích phân của 2w từ 0 tới r = r^2, công thức (3.24)
print("r, số điểm trong 5 khoảng bằng nhau:", np.histogram(r, bins=5, range=(0, 1))[0].tolist())
print("s, số điểm trong 5 khoảng bằng nhau:", np.histogram(s, bins=5, range=(0, 1))[0].tolist())


# === SNIPPET: rocket | Ảnh tên lửa chụp đêm ===
g = gray("rocket")
e = equalize(g)
mm = (g.astype(float) - g.min()) / (g.max() - g.min()) * 255  # kéo giãn min-max (4.13)
for name, x in [("ảnh gốc", g), ("kéo giãn min-max", mm), ("cân bằng", e)]:
    lo, hi = np.percentile(x, [1, 99])
    print(f"{name}: trung bình {x.mean():.1f}, độ lệch chuẩn {x.std():.1f}, 98% số điểm trong {lo:.0f}..{hi:.0f}")
print("số mức xám có dùng:", len(np.unique(g)), "->", len(np.unique(e)))
lut_r = np.floor(255 * np.cumsum(np.bincount(g.ravel(), minlength=256)) / g.size + 0.5)
print(f"khoảng 20..100 chứa {((g >= 20) & (g <= 100)).mean():.1%} số điểm, thành {int(lut_r[20])}..{int(lut_r[100])}")
print(f"trên 120 chỉ có {(g > 120).mean():.1%} số điểm, thành {int(lut_r[121])}..255")


# === SNIPPET: sky | Cái giá: kéo giãn cả chênh lệch nhỏ ===
cam = gray("camera")
ce = equalize(cam)
sky = (slice(10, 60), slice(150, 250))
print(f"bầu trời, độ lệch chuẩn: {cam[sky].std():.2f} -> {ce[sky].astype(float).std():.2f}")
lut = np.floor(255 * np.cumsum(np.bincount(cam.ravel(), minlength=256)) / cam.size + 0.5)
print("mức 195 và 208 thành", int(lut[195]), "và", int(lut[208]))


# === SNIPPET: opencv | Trong thư viện ===
cv = cv2.equalizeHist(cam)
print("cv2.equalizeHist khác cách của bài tối đa", int(np.abs(cv.astype(int) - ce.astype(int)).max()), "mức")
h = np.bincount(cam.ravel(), minlength=256)
c = np.cumsum(h)
cmin = c[h > 0][0]
lut_cv = np.clip(np.floor((c - cmin) * 255 / (cam.size - cmin) + 0.5), 0, 255).astype(np.uint8)
print("cv2 dùng (c - c_min) / (n - c_min):", bool(np.array_equal(lut_cv[cam], cv)))


# === SNIPPET: exercise | Bài tự kiểm tra ===
B = np.array([[0, 1, 1, 0], [1, 2, 2, 1], [1, 2, 3, 1], [0, 1, 1, 4]])
mB = mapping(B, L - 1)
oB = apply(B, mB)
print("ánh xạ:", mB)
print("ảnh mới:", oB.tolist())
print("lần hai không đổi:", bool(np.array_equal(apply(oB, mapping(oB, L - 1)), oB)))
C = np.full((4, 4), 3)
print("ảnh toàn mức 3 thành:", mapping(C, L - 1))
