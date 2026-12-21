"""XLA-20: Pixel và ma trận ảnh (giáo trình mục 2.4, tr.52-55).

Đọc đúng các ảnh hiện trong bài và in ra các con số mà bài trích dẫn.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
XLA = ROOT / "public" / "images" / "xla"


# === SNIPPET: matrix | Ảnh xám là một ma trận số nguyên ===
cam = np.asarray(Image.open(XLA / "camera.png").convert("L"))
print("kích thước (số hàng, số cột):", cam.shape)
print("kiểu dữ liệu:", cam.dtype, "| nhỏ nhất", cam.min(), "| lớn nhất", cam.max())
block = cam[74:80, 128:134]
print("6 x 6 điểm ảnh, hàng 74-79, cột 128-133:")
for row in block.tolist():
    print("  ", row)


# === SNIPPET: index | Lấy một điểm ảnh theo tọa độ (x, y) của giáo trình ===
x, y = 130, 76  # cột 130, hàng 76
print(f"f({x}, {y}) = cam[{y}, {x}] =", cam[y, x])
print(f"cam[{x}, {y}] là điểm khác:", cam[x, y])


# === SNIPPET: storage | Dung lượng M x N x c x k bit ===
def size_bits(m: int, n: int, c: int, k: int) -> int:
    return m * n * c * k


bits = size_bits(256, 256, 1, 8)
print(f"camera 256 x 256, xám 8 bit: {bits} bit = {bits // 8} byte = {bits // 8 // 1024} KiB")
bits = size_bits(1080, 1920, 3, 8)
print(f"ảnh màu 1920 x 1080: {bits} bit = {bits // 8} byte, khoảng {bits / 8 / 2**20:.2f} MiB")
bits = size_bits(256, 256, 1, 1)
print(f"ảnh nhị phân 256 x 256: {bits // 8} byte")
print("tệp camera.png trên đĩa:", (XLA / "camera.png").stat().st_size, "byte (đã nén)")


# === SNIPPET: color | Một điểm ảnh màu là ba con số ===
rgb = np.asarray(Image.open(XLA / "samples" / "astronaut.png").convert("RGB"))
print("ảnh màu:", rgb.shape)
print("điểm (x=60, y=250) trên bộ đồ cam, thứ tự R, G, B:", rgb[250, 60].tolist())
bgr = cv2.imread(str(XLA / "samples" / "astronaut.png"))
print("cùng điểm đọc bằng cv2.imread, thứ tự B, G, R:", bgr[250, 60].tolist())


# === SNIPPET: uint8 | Cộng vượt 255 ===
a = np.array([[250]], dtype=np.uint8)  # một "ảnh" 1 x 1
ten = np.array([[10]], dtype=np.uint8)
print("numpy, kiểu uint8: 250 + 10 =", (a + ten)[0, 0])
print("cv2.add:           250 + 10 =", cv2.add(a, ten)[0, 0])
print("đổi sang int rồi cắt về 0..255:", np.clip(a.astype(np.int32) + 10, 0, 255)[0, 0])
