"""XLA-41: Toán tử la bàn và Laplace (giáo trình mục 6.1.2-6.1.3, tr.184-186).

Vùng 3 x 3 đánh số z1..z9 theo hàng như Hình 6.2. Tám cửa sổ la bàn S0..S7 được sinh
bằng cách xoay vòng ngoài của cửa sổ Sobel S0 (6.25), mỗi lần một ô. Biên ảnh lặp lại (tr.62).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "public" / "images" / "xla" / "fig"

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)  # (6.19)
SOBEL_Y = SOBEL_X.T  # (6.20), cũng là S0 của (6.25)
L4 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=float)  # (6.28)
L8 = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=float)  # (6.30)


def corr(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return ndimage.correlate(img, k, mode="nearest")


# === SNIPPET: ring | Sinh tám cửa sổ bằng cách xoay vòng ngoài ===
RING = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]  # tám ô ngoài, đi theo chiều kim đồng hồ


def rotate(w: np.ndarray) -> np.ndarray:
    """Mỗi ô ngoài nhận giá trị của ô kế tiếp trên vòng: các hệ số trượt đi một ô (45 độ)."""
    out = np.zeros_like(w)
    for i, (r, c) in enumerate(RING):
        out[r, c] = w[RING[(i + 1) % 8]]
    return out


S = [SOBEL_Y]
for _ in range(7):
    S.append(rotate(S[-1]))
for i in (0, 1, 2, 6):
    print(f"S{i} =", S[i].astype(int).tolist())
print("S(i+4) = -S(i) với mọi i:", all(np.array_equal(S[i + 4], -S[i]) for i in range(4)))


# === SNIPPET: hand | La bàn trên vùng có cạnh chéo ===
Z = np.array([[10, 10, 60], [10, 60, 110], [60, 110, 110]], dtype=float)
G = [float((Z * w).sum()) for w in S]
print("G0..G7 =", [int(g) for g in G])
best = int(np.argmax(np.abs(G)))
print(f"lớn nhất: |G{best}| = {abs(G[best]):g}")
gx, gy = (Z * SOBEL_X).sum(), (Z * SOBEL_Y).sum()
print(f"Sobel: Gx = {gx:g}, Gy = {gy:g}, độ lớn {np.hypot(gx, gy):.2f}")


# === SNIPPET: photo | So với độ lớn Sobel trên ảnh camera ===
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"), dtype=float)
resp = np.stack([corr(cam, w) for w in S])
compass = np.abs(resp).max(axis=0)
sobel = np.hypot(corr(cam, SOBEL_X), corr(cam, SOBEL_Y))
strong = sobel >= 0.25 * sobel.max()
ratio = compass[strong] / sobel[strong]
print(f"điểm cạnh mạnh: {strong.sum()}, tỉ số la bàn / Sobel: nhỏ nhất {ratio.min():.3f}, lớn nhất {ratio.max():.3f}")
print("số phép nhân chập mỗi điểm: la bàn 8, gradient 2")


# === SNIPPET: step | Laplace trên một bậc thang ===
step = np.tile([20.0, 20, 20, 180, 180, 180], (5, 1))
lap = corr(step, L4)
print("hàng giữa của ảnh:  ", step[2].astype(int).tolist())
print("L4 trên hàng giữa:  ", lap[2].astype(int).tolist())


# === SNIPPET: center | Tâm nằm đúng trên cạnh ===
print("L4 tại tâm vùng chéo:", (Z * L4).sum())
print("L8 tại tâm vùng chéo:", (Z * L8).sum())


# === SNIPPET: noise | Laplace và Sobel trên cùng ảnh nhiễu ===
noisy = np.asarray(Image.open(FIG / "c6-noisy.png").convert("L"), dtype=float)
sky = (slice(5, 45), slice(5, 60))
lap_n = np.abs(corr(noisy, L4))
sob_n = np.hypot(corr(noisy, SOBEL_X), corr(noisy, SOBEL_Y))
for name, m in [("Laplace 4", lap_n), ("Sobel", sob_n)]:
    edge = m >= 0.25 * m.max()
    print(f"{name:9s} ngưỡng 25% giá trị lớn nhất: {edge[sky].mean() * 100:4.1f}% vùng trời thành cạnh giả")


# === SNIPPET: opencv | Dấu của Laplace trong thư viện ===
cv_lap = cv2.Laplacian(cam, cv2.CV_64F, ksize=1)  # cửa sổ [0 1 0; 1 -4 1; 0 1 0]
ours = ndimage.correlate(cam, L4, mode="mirror")  # mirror của scipy = BORDER_REFLECT_101 của OpenCV
print("cv2.Laplacian(ksize=1) bằng -L4 (6.28):", bool(np.allclose(cv_lap, -ours)))
print("scipy.ndimage.laplace bằng -L4 (6.28):", bool(np.allclose(ndimage.laplace(cam, mode="nearest"), -corr(cam, L4))))


# === SNIPPET: exercise | Bài tự kiểm tra: L4 trên ảnh 4 x 4 ===
I = np.array([[2, 2, 6, 6], [2, 2, 6, 6], [2, 3, 7, 6], [3, 3, 7, 7]], dtype=float)
full = corr(I, L4)
print("bốn điểm bên trong:", full[1:3, 1:3].astype(int).tolist())
print("cả ảnh, biên lặp lại:")
for row in full.astype(int):
    print("  ", row.tolist())

V = np.array([[200, 200, 20], [200, 200, 20], [200, 200, 20]], dtype=float)
GV = [int((V * w).sum()) for w in S]
print("vùng sáng bên trái: G0..G7 =", GV, "| có dấu lớn nhất ở S%d" % int(np.argmax(GV)))
