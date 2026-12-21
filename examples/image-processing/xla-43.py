"""XLA-43: Vì sao nén được ảnh (giáo trình mục 7.1 đến 7.1.3, tr.201-207).

Tỉ lệ dư thừa (7.1), độ dài mã trung bình (7.2) và ba loại dư thừa, đo trên ảnh camera.
zlib là một bộ nén không mất thông tin có sẵn trong Python, dùng để có số đo thật.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"))


# === SNIPPET: size | Ảnh và video chưa nén lớn tới đâu ===
frame = 1920 * 1080 * 3                               # byte của một khung hình Full HD, 24 bit
minute = frame * 30 * 60                              # 30 khung hình mỗi giây
print(f"một khung hình: {frame} byte")
print(f"  tức {frame / 2**20:.2f} MiB")
print(f"một phút, 30 hình/giây: {minute / 2**30:.2f} GiB")


# === SNIPPET: ratio | Tỉ lệ dư thừa (7.1) với một bộ nén thật ===
raw = cam.tobytes()
packed = zlib.compress(raw, 9)
b, b2 = 8 * len(raw), 8 * len(packed)
print(f"ảnh camera {cam.shape[1]} x {cam.shape[0]}, 8 bit")
print(f"b  = {b} bit")
print(f"b' = {b2} bit sau zlib")
print(f"b'/b = {b2 / b:.3f}, R = {1 - b2 / b:.3f}")
print("giải nén ra đúng ảnh gốc:", zlib.decompress(packed) == raw)


# === SNIPPET: spatial | Dư thừa không gian: hiệu hai điểm kề nhau ===
d = cam[:, 1:].astype(int) - cam[:, :-1].astype(int)   # hiệu theo hàng ngang
print(f"{d.size} cặp điểm kề nhau theo hàng")
for k in (0, 2, 8):
    print(f"  |hiệu| <= {k}: {100 * (np.abs(d) <= k).mean():5.1f}%")
print(f"độ lệch chuẩn: ảnh {cam.std():.1f}, hiệu {d.std():.1f}")
diff_img = np.concatenate([cam[:, :1].astype(int), d], axis=1)      # cột đầu giữ nguyên
back = np.cumsum(diff_img, axis=1)
print("cộng dồn hiệu lấy lại ảnh:", bool(np.array_equal(back, cam)))
packed_d = zlib.compress((diff_img % 256).astype(np.uint8).tobytes(), 9)
print(f"zlib trên ảnh hiệu: {8 * len(packed_d)} bit")


# === SNIPPET: visual | Dư thừa thị giác: bớt mức xám ===
def requantize(img: np.ndarray, bits: int) -> np.ndarray:
    """Giữ bits bit cao, đặt mỗi mức vào giữa khoảng của nó."""
    step = 2 ** (8 - bits)
    return (img // step) * step + step // 2


for bits in (6, 5, 3):
    q = requantize(cam, bits)
    err = np.abs(q.astype(int) - cam.astype(int))
    print(f"{bits} bit, {2 ** bits} mức:")
    print(f"  sai lớn nhất {err.max()}, trung bình {err.mean():.2f}")


# === SNIPPET: coding | Dư thừa mã: độ dài mã trung bình (7.2) ===
P = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
fixed = {s: 2 for s in P}
variable = {"a": 1, "b": 2, "c": 3, "d": 3}               # độ dài các mã 0, 10, 110, 111
for name, lengths in (("mã 2 bit", fixed), ("mã 0/10/110/111", variable)):
    print(f"{name}: L_avg = {sum(lengths[s] * P[s] for s in P):.2f} bit")
counts = np.sort(np.bincount(cam.ravel(), minlength=256))[::-1]
print(f"ảnh camera dùng {int((counts > 0).sum())} trên 256 mức")
print(f"16 mức hay gặp nhất: {100 * counts[:16].sum() / cam.size:.1f}% điểm ảnh")


# === SNIPPET: check | Đáp án phần tự kiểm tra ===
print("câu 1: R =", 1 - 2 / 8)
L = {"p": 1, "q": 2, "r": 3, "s": 3}
Q = {"p": 0.5, "q": 0.25, "r": 0.125, "s": 0.125}
print(f"câu 2: L_avg = {sum(L[s] * Q[s] for s in Q):.2f} bit")
