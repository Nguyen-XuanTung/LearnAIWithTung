"""XLA-19: Lượng tử hóa và mức xám (giáo trình mục 2.3.2, tr.47-52).

Bộ lượng tử tuyến tính theo (2.5)-(2.6) với M = 255, làm tròn nửa lên như khi lưu ảnh.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
XLA = ROOT / "public" / "images" / "xla"
M = 255.0


def levels_table(L: int) -> tuple[list[float], list[float]]:
    t = [M * (k - 1) / L for k in range(1, L + 2)]  # (2.6), k = 1..L+1
    r = [M * k / L - M / (2 * L) for k in range(1, L + 1)]  # (2.5), k = 1..L
    return t, r


def quantize(x: np.ndarray, L: int) -> np.ndarray:
    k = np.minimum(np.floor(x * L / M) + 1, L)  # x nằm trong [t_k, t_{k+1})
    return np.floor(M * k / L - M / (2 * L) + 0.5)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


# === SNIPPET: table | Bảng giá trị chuyển và giá trị khôi phục, L = 4 ===
t, r = levels_table(4)
print("t_k:", [round(v, 3) for v in t])
print("r_k:", [round(v, 3) for v in r])
print("r_k làm tròn:", quantize(np.array(r), 4).astype(int).tolist())


# === SNIPPET: block | Lượng tử 6 x 6 điểm của ảnh camera về 4 mức ===
cam = np.asarray(Image.open(XLA / "camera.png").convert("L"), dtype=np.float64)
block = cam[74:80, 128:134]
for row in quantize(block, 4).astype(int).tolist():
    print("  ", row)


# === SNIPPET: bits | Ít mức hơn thì nhẹ hơn ===
for L in (256, 16, 4, 2):
    k = int(np.log2(L))
    print(f"L = {L:3d}: k = {k} bit, ảnh 256 x 256 cần {256 * 256 * k // 8 // 1024} KiB")


# === SNIPPET: error | Sai số trên ảnh camera ===
for L in (256, 16, 4, 2):
    print(f"L = {L:3d}: RMSE {rmse(quantize(cam, L), cam):.2f}")


# === SNIPPET: nonuniform | Đặt mức theo lược đồ xám ===
cat = np.asarray(Image.open(XLA / "samples" / "chelsea.png").convert("L"), dtype=np.float64)
print(f"ảnh mèo: 90% điểm ảnh nằm trong {np.percentile(cat, 5):.0f}..{np.percentile(cat, 95):.0f}")
uni = quantize(cat, 4)
for v in np.unique(uni):
    print(f"  đều, mức {int(v):3d}: {np.mean(uni == v) * 100:5.1f}% điểm ảnh")
t = np.percentile(cat, [25, 50, 75])
edges = np.concatenate([[-1.0], t, [256.0]])
non = np.zeros_like(cat)
r = []
for i in range(4):
    inside = (cat > edges[i]) & (cat <= edges[i + 1])
    r.append(int(np.floor(cat[inside].mean() + 0.5)))
    non[inside] = r[-1]
print("phi tuyến: ngưỡng", t.astype(int).tolist(), "mức", r)
print(f"RMSE đều: {rmse(uni, cat):.2f}, phi tuyến: {rmse(non, cat):.2f}")


# === SNIPPET: exercise | Lời giải phần tự kiểm tra ===
print("L = 4:", quantize(np.array([10.0, 70, 128, 200, 255]), 4).astype(int).tolist())
t8, r8 = levels_table(8)
print("L = 8, r_k làm tròn:", quantize(np.array(r8), 8).astype(int).tolist())
for k in (4, 5, 6):
    print(f"k = {k}: hai mức kề nhau cách {M / 2**k:.2f}")
