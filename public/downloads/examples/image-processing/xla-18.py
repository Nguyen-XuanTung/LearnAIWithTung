"""XLA-18: Lấy mẫu và độ phân giải (giáo trình mục 2.3.1, tr.41-46).

Lấy mẫu một hàng ảnh với bước T nghĩa là giữ các điểm ở vị trí 0, T, 2T, ... (công thức (2.2)).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]


# === SNIPPET: count | Bớt mẫu thì bớt bao nhiêu điểm ảnh ===
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"))
for step in (1, 4, 8, 16):
    sampled = cam[::step, ::step]
    print(f"bước {step:2d}: {sampled.shape[1]} x {sampled.shape[0]} = {sampled.size} mẫu")


# === SNIPPET: stripes2 | Sọc 1 điểm ảnh, lấy mẫu bước 2 ===
row = np.array([0, 255] * 8)
print("hàng gốc:      ", row.tolist())
print("giữ 0, 2, 4...:", row[0::2].tolist())
print("giữ 1, 3, 5...:", row[1::2].tolist())


# === SNIPPET: stripes4 | Sọc chu kỳ 4, lấy mẫu bước 3 ===
row = np.array([0, 0, 255, 255] * 6)
print("hàng gốc:", row.tolist())
print("bước 3:  ", row[0::3].tolist())


# === SNIPPET: nyquist | Kiểm tra bằng điều kiện Shannon ===
for period, T in [(2, 2), (4, 3), (6, 2), (8, 3)]:
    f, limit = 1 / period, 1 / (2 * T)
    verdict = "sinh sọc giả" if f > limit else "không sinh sọc giả"
    print(f"sọc chu kỳ {period}, f = {f:.3f}; bước T = {T}, 1/(2T) = {limit:.3f}: {verdict}")


# === SNIPPET: prefilter | Làm mờ trước khi lấy mẫu ===
row = np.array([0, 255] * 8, dtype=float)
blurred = ndimage.correlate1d(row, [0.5, 0.5], mode="wrap")
print("trung bình 2 điểm kề:", blurred.tolist()[:8])
print("rồi lấy mẫu bước 2: ", blurred[0::2].tolist())


# === SNIPPET: exercise | Câu 1 của phần tự kiểm tra ===
row = np.array([0, 0, 0, 255, 255, 255] * 5)
print("chu kỳ 6, bước 4:", row[0::4].tolist())
