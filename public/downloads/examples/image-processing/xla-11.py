"""XLA-11: Bộ tách cạnh Canny (giáo trình mục 6.1.4, tr.186-187).

Năm bước: làm mượt Gaussian sigma = 1,4; gradient Sobel; giữ cực đại theo hướng gradient;
ngưỡng kép; nối cạnh yếu vào cạnh mạnh. Quy ước tr.52: x là cột, y là hàng, y tăng xuống dưới.
Biên ảnh lặp lại (tr.62). Hàm canny() dưới đây làm giống canny() trong src/sims/math/xla.ts.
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
SOBEL_Y = SOBEL_X.T  # (6.20)
# Hướng gradient làm tròn về 0, 45, 90, 135 độ -> bước (hàng, cột) tới láng giềng phía trước.
STEPS = {0: (0, 1), 45: (1, 1), 90: (1, 0), 135: (1, -1)}


def gauss_kernel(n: int, sigma: float) -> np.ndarray:
    a = n // 2
    s, t = np.mgrid[-a : a + 1, -a : a + 1]
    k = np.exp(-(s * s + t * t) / (2 * sigma * sigma))
    return k / k.sum()


def corr(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return ndimage.correlate(img, k, mode="nearest")


def rounded(angle: float) -> int:
    """Góc gradient (độ) làm tròn về bội gần nhất của 45, gộp hướng ngược nhau: 0, 45, 90 hoặc 135."""
    return int(np.floor(np.mod(angle, 180.0) / 45 + 0.5)) % 4 * 45


def suppress(mag: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Bước 3: giữ điểm lớn nhất so với hai láng giềng theo hướng gradient, các điểm khác thành 0."""
    h, w = mag.shape
    thin = np.zeros_like(mag)
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            dr, dc = STEPS[rounded(ang[r, c])]
            m = mag[r, c]
            if m >= mag[r + dr, c + dc] and m >= mag[r - dr, c - dc]:
                thin[r, c] = m
    return thin


def link(thin: np.ndarray, low: float, high: float, chain: bool = True) -> np.ndarray:
    """Bước 4 và 5. chain=True: đi tiếp qua các điểm yếu liền nhau; False: chỉ láng giềng trực tiếp của điểm mạnh."""
    strong = thin >= high
    weak = (thin >= low) & ~strong
    if not chain:
        near = ndimage.binary_dilation(strong, structure=np.ones((3, 3), bool))
        return strong | (weak & near)
    keep = strong.copy()
    stack = list(zip(*np.nonzero(strong)))
    h, w = thin.shape
    while stack:
        r, c = stack.pop()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and weak[rr, cc] and not keep[rr, cc]:
                    keep[rr, cc] = True
                    stack.append((rr, cc))
    return keep


def canny(img: np.ndarray, low: float, high: float, sigma: float = 1.4) -> dict[str, np.ndarray]:
    smooth = corr(img, gauss_kernel(5, sigma))
    gx, gy = corr(smooth, SOBEL_X), corr(smooth, SOBEL_Y)
    mag = np.hypot(gx, gy)
    thin = suppress(mag, np.degrees(np.arctan2(gy, gx)))
    return {"smooth": smooth, "mag": mag, "thin": thin, "edges": link(thin, low, high)}


# === SNIPPET: rounding | Làm tròn hướng gradient ===
for gx, gy in [(50, 5), (40, 30), (-20, 60), (30, -35), (-40, -10)]:
    a = np.degrees(np.arctan2(gy, gx))
    dr, dc = STEPS[rounded(a)]
    print(f"Gx = {gx:3d}, Gy = {gy:3d}: {a:6.1f}° → {rounded(a):3d}°, so với ô ({dr:+d}, {dc:+d}) và ô đối diện")


# === SNIPPET: nms | Giữ cực đại trên một dải cạnh ===
M = np.array(
    [
        [12, 48, 118, 72, 20],
        [15, 55, 131, 80, 24],
        [10, 51, 126, 77, 18],
    ],
    dtype=float,
)
print("độ lớn hàng giữa:     ", M[1].astype(int).tolist())
keep = suppress(M, np.zeros_like(M))  # cạnh dọc: gradient nằm ngang, góc 0 độ
print("sau bước 3, hàng giữa:", keep[1].astype(int).tolist())
P = np.array([[0, 60, 0], [120, 100, 80], [0, 50, 0]], dtype=float)
for a in (0, 90):
    print(f"điểm 100, hướng {a:2d}°: giữ = {bool(suppress(P, np.full((3, 3), float(a)))[1, 1] > 0)}")


# === SNIPPET: hysteresis | Ngưỡng kép và nối cạnh ===
row = np.array([[0, 120, 70, 60, 75, 0, 65, 70, 0]], dtype=float)
padded = np.pad(row, 1)  # thêm viền 0 để mỗi điểm đều có đủ tám láng giềng
low, high = 50, 100
print("độ lớn sau bước 3:  ", row[0].astype(int).tolist())
print("mạnh (>= 100):      ", (row[0] >= high).astype(int).tolist())
print("yếu (50 đến 99):    ", ((row[0] >= low) & (row[0] < high)).astype(int).tolist())
print("nối theo chuỗi:     ", link(padded, low, high)[1, 1:-1].astype(int).tolist())
print("chỉ láng giềng kề:  ", link(padded, low, high, chain=False)[1, 1:-1].astype(int).tolist())


# === SNIPPET: stages | Năm bước trên ảnh camera ===
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"), dtype=float)
st = canny(cam, 40, 100)
n = cam.size
thin = st["thin"]
print(f"sau bước 3 còn {np.mean(thin > 0) * 100:.1f}% điểm khác 0")
print(f"cạnh mạnh (>= 100): {int((thin >= 100).sum())} điểm")
print(f"cạnh yếu (40 đến 99): {int(((thin >= 40) & (thin < 100)).sum())} điểm")
print(f"cạnh cuối cùng: {int(st['edges'].sum())} điểm ({st['edges'].mean() * 100:.2f}% ảnh)")
print(f"nếu chỉ nhận cạnh yếu kề cạnh mạnh: {int(link(thin, 40, 100, chain=False).sum())} điểm")


# === SNIPPET: single | Một ngưỡng so với hai ngưỡng ===
def pieces(b: np.ndarray) -> int:
    return int(ndimage.label(b, structure=np.ones((3, 3)))[1])


for name, b in [
    ("Bước 1-2 rồi một ngưỡng 40", st["mag"] >= 40),
    ("Bước 1-2 rồi một ngưỡng 100", st["mag"] >= 100),
    ("Bước 3 rồi một ngưỡng 40", thin >= 40),
    ("Bước 3 rồi một ngưỡng 100", thin >= 100),
    ("Canny, ngưỡng 40 và 100", st["edges"]),
]:
    print(f"{name:27s}: {int(b.sum()):5d} điểm, {pieces(b):4d} mảnh rời")


# === SNIPPET: thresholds | Đổi cặp ngưỡng ===
for lo, hi in [(20, 50), (40, 100), (80, 200)]:
    e = link(thin, lo, hi)
    print(f"ngưỡng {lo:3d} và {hi:3d}: {int(e.sum()):5d} điểm cạnh, {pieces(e):4d} mảnh rời")


# === SNIPPET: noise | Ảnh có nhiễu ===
noisy = np.asarray(Image.open(FIG / "c6-noisy.png").convert("L"), dtype=float)
sky = (slice(5, 45), slice(5, 60))
sn = canny(noisy, 40, 100)
print(f"ảnh nhiễu: {int(sn['edges'].sum())} điểm cạnh, vùng trời {sn['edges'][sky].mean() * 100:.1f}% thành cạnh giả")
print(f"ảnh gốc:   {int(st['edges'].sum())} điểm cạnh, vùng trời {st['edges'][sky].mean() * 100:.1f}% thành cạnh giả")


# === SNIPPET: opencv | cv2.Canny ===
u8 = cam.astype(np.uint8)
blur = cv2.GaussianBlur(u8, (5, 5), 1.4)
cv_edges = cv2.Canny(blur, 40, 100, L2gradient=True) > 0
ours = st["edges"]
both = (cv_edges & ours).sum()
print(f"cv2.Canny: {int(cv_edges.sum())} điểm, của bài: {int(ours.sum())} điểm, trùng nhau {both / (cv_edges | ours).sum() * 100:.1f}%")
print(f"cv2.Canny không làm mượt trước: {int((cv2.Canny(u8, 40, 100, L2gradient=True) > 0).sum())} điểm")


# === SNIPPET: exercise | Bài tự kiểm tra ===
Q = np.array([[30, 115, 40], [70, 110, 120], [20, 85, 60]], dtype=float)
for a in (0, 45, 90, 135):
    dr, dc = STEPS[a]
    pair = (int(Q[1 + dr, 1 + dc]), int(Q[1 - dr, 1 - dc]))
    print(f"hướng {a:3d}°: so 110 với {pair}, giữ = {bool(suppress(Q, np.full((3, 3), float(a)))[1, 1] > 0)}")
G = np.array(
    [
        [0, 0, 0, 0, 0, 0],
        [0, 130, 0, 0, 0, 0],
        [0, 0, 80, 70, 0, 0],
        [0, 0, 0, 0, 90, 0],
        [0, 60, 0, 0, 0, 0],
    ],
    dtype=float,
)
for chain, name in [(True, "nối theo chuỗi"), (False, "chỉ láng giềng kề")]:
    print(f"giữ lại ({name}):")
    for r in link(G, 50, 100, chain=chain).astype(int):
        print("  ", r.tolist())
