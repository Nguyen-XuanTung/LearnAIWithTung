"""XLA-24: Lược đồ xám (giáo trình mục 3.4.1, tr.74-76).

h(r_k) = n_k là số điểm ảnh có mức xám r_k; p(r_k) = n_k / n là lược đồ đã chuẩn hóa.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "public" / "images" / "xla"


def gray(name: str) -> np.ndarray:
    path = IMG / f"{name}.png" if (IMG / f"{name}.png").exists() else IMG / "samples" / f"{name}.png"
    return np.asarray(Image.open(path).convert("L"))


# === SNIPPET: count | Đếm điểm ảnh theo từng mức xám ===
A = np.array([[2, 3, 3, 2], [3, 4, 4, 3], [3, 4, 5, 3], [2, 4, 5, 2]])
L = 8  # ảnh 3 bit, mức 0..7
h = np.bincount(A.ravel(), minlength=L)
p = h / A.size
print("h(r_k) =", h.tolist())
print("p(r_k) =", [round(float(v), 3) for v in p])
print("tổng p =", float(p.sum()))


# === SNIPPET: shapes | Bốn ảnh thật, bốn kiểu lược đồ ===
for name, label in [("rocket", "tối"), ("ihc", "sáng"), ("clock", "tương phản thấp"), ("camera", "tương phản cao")]:
    g = gray(name)
    lo, hi = np.percentile(g, [1, 99])
    print(f"{label}: trung bình {g.mean():.1f}, 98% số điểm trong {lo:.0f}..{hi:.0f}")


# === SNIPPET: shuffle | Lược đồ không biết điểm nào nằm đâu ===
cam = gray("camera")
rng = np.random.default_rng(0)
mixed = rng.permutation(cam.ravel()).reshape(cam.shape)
print("hai ảnh giống nhau:", bool(np.array_equal(cam, mixed)))
print("hai lược đồ giống nhau:", bool(np.array_equal(np.bincount(cam.ravel(), minlength=256), np.bincount(mixed.ravel(), minlength=256))))


# === SNIPPET: normalize | Chuẩn hóa để so ảnh khác cỡ ===
small = np.asarray(Image.fromarray(cam).resize((128, 128), Image.BILINEAR))
for g, name in [(cam, "256 x 256"), (small, "128 x 128")]:
    hh = np.bincount(g.ravel(), minlength=256)
    dark = hh[:64].sum()
    print(f"{name}: {dark} điểm tối hơn 64, tức p = {dark / g.size:.3f}")


# === SNIPPET: mean | Độ sáng và độ tương phản đọc từ lược đồ ===
r = np.arange(L)
mu = float((r * p).sum())
sigma = float(np.sqrt(((r - mu) ** 2 * p).sum()))
print(f"trung bình = Σ r p(r) = {mu:.4f}; tính thẳng trên ảnh: {A.mean():.4f}")
print(f"độ lệch chuẩn từ lược đồ = {sigma:.4f}; tính thẳng: {A.std():.4f}")


# === SNIPPET: cumulative | Lược đồ tích lũy ===
c = np.cumsum(h)
print("số điểm có mức ≤ r_k:", c.tolist())
print("tỉ lệ:", [round(float(v), 3) for v in c / A.size])


# === SNIPPET: library | Trong thư viện ===
h1 = np.bincount(cam.ravel(), minlength=256)
h2 = cv2.calcHist([cam], [0], None, [256], [0, 256]).ravel().astype(int)
h3, _ = np.histogram(cam, bins=256, range=(0, 256))
h4, edges = np.histogram(cam)
print("bincount = cv2.calcHist:", bool(np.array_equal(h1, h2)), "| = np.histogram 256 ô:", bool(np.array_equal(h1, h3)))
print("np.histogram mặc định có", len(h4), "ô, ô đầu từ", edges[0], "tới", edges[1])


# === SNIPPET: exercise | Bài tự kiểm tra ===
E = np.array([[0, 1, 1, 6], [1, 1, 2, 7], [1, 2, 2, 7], [0, 1, 6, 7]])
hE = np.bincount(E.ravel(), minlength=8)
print("h =", hE.tolist())
print("p =", [float(v) for v in hE / E.size])
print("trung bình =", float((np.arange(8) * hE).sum() / E.size))
print("số điểm có mức ≤ 2:", int(hE[:3].sum()))
