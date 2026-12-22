"""XLA-17: Cảm biến ảnh (giáo trình mục 2.2, tr.38-41).

Mô phỏng ba việc mà sách mô tả bằng lời: dải cảm quang chụp từng dòng khi vật hoặc máy bay di chuyển,
mảng cảm quang cộng dồn ánh sáng trong một thời gian phơi, và tấm lọc màu đặt trước cảm quang.
Cảnh dùng để chụp là ảnh tự tạo và ảnh phi hành gia (NASA, phạm vi công cộng).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]

# === SNIPPET: sizes | Bao nhiêu cảm quang, bao nhiêu byte ===
n = 4000 * 4000                                    # mảng CCD 4000 x 4000 mà sách nhắc ở tr.40
print(f"mảng 4000 x 4000: {n:,} cảm quang")
print(f"ảnh xám 8 bit: {n / 2**20:.1f} MiB")
print(f"ảnh màu 3 x 8 bit: {3 * n / 2**20:.1f} MiB")
dpi = 300                                          # máy quét giả định: 300 điểm mỗi inch
cols, rows = round(210 / 25.4 * dpi), round(297 / 25.4 * dpi)
print(f"trang A4 ở {dpi} dpi: dải {cols} cảm quang,")
print(f"  quét {rows} dòng")


# === SNIPPET: line | Dải cảm quang trên máy bay ===
size = 600
yy, xx = np.mgrid[0:size, 0:size]
r = np.hypot(xx - 300, yy - 300)
scene = np.full((size, size), 230.0)                       # mặt đất sáng
scene[(xx % 100 < 4) | (yy % 100 < 4)] = 150               # lưới đường, cách nhau 100
scene[(r > 228) & (r < 240)] = 20                          # một vòng tròn tối, đường kính 480


def fly(step: np.ndarray) -> np.ndarray:
    """Mỗi lần chụp, dải 150 cảm quang đọc trung bình một dòng 4 x 4; sau đó máy bay tiến step điểm."""
    pos = np.concatenate([[0.0], np.cumsum(step)])
    pos = pos[pos <= size - 4]
    lines = [scene[int(p):int(p) + 4].reshape(4, 150, 4).mean(axis=(0, 2)) for p in pos]
    return np.array(lines)


def grid_rows(img: np.ndarray) -> list[int]:
    """Các dòng cắt qua một đường lưới ngang: cả dòng tối hơn hẳn mặt đất."""
    dark = np.nonzero(np.median(img, axis=1) < 200)[0]
    return [int(d) for i, d in enumerate(dark) if i == 0 or d != dark[i - 1] + 1]


k = np.arange(400)
flights = {
    "đều, 4 điểm mỗi lần": np.full(400, 4.0),
    "nhanh hơn 25%": np.full(400, 5.0),
    "lúc nhanh lúc chậm": 4.0 * (1 + 0.4 * np.sin(2 * np.pi * k / 40)),
}
images = {}
for name, step in flights.items():
    images[name] = img = fly(step)
    g = grid_rows(img)
    print(f"{name}: {img.shape[0]} dòng")
    print(f"  khoảng cách lưới: {np.diff(g).tolist()}")


# === SNIPPET: exposure | Mảng cảm quang: cộng dồn ánh sáng ===
gray = np.asarray(Image.open(ROOT / "public/images/xla/samples/astronaut.png").convert("L")).astype(float)
R = gray / 255                                     # giả định: cường độ sáng tương đối của cảnh, 0..1
shots = {}
for t in (0.25, 1.0, 4.0):                         # thời gian phơi, đơn vị tùy chọn
    v = np.clip(np.floor(255 * R * t + 0.5), 0, 255)   # tỉ lệ với ánh sáng x thời gian, tối đa 255
    shots[t] = v
    print(f"t = {t}: giá trị {v.min():.0f}..{v.max():.0f},")
    print(f"  {np.mean(v == 255):.1%} điểm chạm 255")


# === SNIPPET: bayer | Một mảng, ba màu: tấm lọc khảm ===
rgb = np.asarray(Image.open(ROOT / "public/images/xla/samples/astronaut.png").convert("RGB")).astype(float)
H, W, _ = rgb.shape
masks = np.zeros((H, W, 3), dtype=bool)
masks[0::2, 0::2, 0] = True                        # đỏ ở hàng chẵn, cột chẵn
masks[0::2, 1::2, 1] = True                        # lục: hai ô trong mỗi khối 2 x 2
masks[1::2, 0::2, 1] = True
masks[1::2, 1::2, 2] = True                        # lam ở hàng lẻ, cột lẻ
raw = (rgb * masks).sum(axis=2)                    # mỗi cảm quang chỉ đo một màu
print("tỉ lệ cảm quang R, G, B:", masks.mean(axis=(0, 1)))

k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4    # nội suy song tuyến cho R và B
k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4     # và cho G
demo = np.stack([
    ndimage.convolve(raw * masks[..., c], k_g if c == 1 else k_rb, mode="mirror") for c in range(3)
], axis=2)
demo = np.clip(np.floor(demo + 0.5), 0, 255)
err = np.abs(demo - rgb)
print(f"đo được {raw.size:,} trên {rgb.size:,} giá trị")
print(f"sai số tuyệt đối trung bình: {err.mean():.2f}")
print(f"sai số lớn nhất: {err.max():.0f}")
edges = ndimage.sobel(rgb.mean(axis=2), 0) ** 2 + ndimage.sobel(rgb.mean(axis=2), 1) ** 2 > 200**2
print(f"trung bình ở vùng cạnh mạnh: {err[edges].mean():.2f}")
print(f"  ở vùng còn lại: {err[~edges].mean():.2f}")
