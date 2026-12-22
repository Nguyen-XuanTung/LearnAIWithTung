"""XLA-14: Chuẩn nén JPEG (giáo trình mục 7.3-7.3.1, tr.218-224).

DCT bằng ma trận (7.14) theo (A.50)-(A.52), lượng tử (7.15)-(7.18), quét zig-zag (Hình 7.10), mã DC bằng hiệu
và Bảng 7.2, mã AC bằng cặp (run, size) và Bảng 7.3. Như ví dụ ở tr.224-229, khối được trừ 128 trước DCT.
Các hàm dct_matrix, zigzag và jpeg_block được scripts/gen_xla_fixtures.py dùng để kiểm thử hình tương tác.
"""

from __future__ import annotations

import bz2
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]

Q_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
])


def dct_matrix(n: int) -> np.ndarray:
    """(A.52): A[i, j] = C_i cos((2j + 1) i pi / 2n), C_0 = sqrt(1/n), C_i = sqrt(2/n)."""
    i, j = np.mgrid[0:n, 0:n]
    c = np.where(i == 0, math.sqrt(1 / n), math.sqrt(2 / n))
    return c * np.cos((2 * j + 1) * i * math.pi / (2 * n))


def round_half_away(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + 0.5 + 1e-9)


def zigzag(n: int) -> list[tuple[int, int]]:
    """Thứ tự quét của Hình 7.10: theo từng đường chéo, đổi chiều sau mỗi đường."""
    order = []
    for d in range(2 * n - 1):
        cells = [(i, d - i) for i in range(n) if 0 <= d - i < n]
        order += cells if d % 2 else cells[::-1]
    return order


def show(m: np.ndarray, fmt: str = "{:6.0f}") -> None:
    for row in m:
        print("  " + " ".join(fmt.format(round(float(v), 6) + 0.0) for v in row))


camera = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L")).astype(float)
A8 = dct_matrix(8)


def jpeg_block(block: np.ndarray, qs: float = 1.0) -> dict:
    F = A8 @ (block - 128) @ A8.T                       # (A.50)
    Fq = round_half_away(F / (Q_LUMA * qs))              # (7.17)
    rec = A8.T @ (Fq * Q_LUMA * qs) @ A8 + 128           # (7.18), (A.51)
    rec = np.clip(np.floor(rec + 0.5), 0, 255)
    return {"F": F, "Fq": Fq, "rec": rec}


def compress(img: np.ndarray, qs: float) -> np.ndarray:
    rec = np.zeros_like(img)
    for r in range(0, img.shape[0], 8):
        for c in range(0, img.shape[1], 8):
            rec[r:r + 8, c:c + 8] = jpeg_block(img[r:r + 8, c:c + 8], qs)["rec"]
    return rec


def size_bits(v: int) -> tuple[int, str]:
    """Nhóm size và bit phụ của Bảng 7.2: số dương ghi nhị phân, số âm ghi phần bù một."""
    if v == 0:
        return 0, ""
    s = abs(v).bit_length()
    return s, format(v if v > 0 else v + (1 << s) - 1, f"0{s}b")


def ac_pairs(seq: list[int]) -> list[tuple[int, int, str] | str]:
    """63 hệ số AC thành các bộ (run, size, bit phụ), ZRL khi gặp 16 số 0 liền, EOB ở cuối."""
    nz = [k for k, v in enumerate(seq) if v != 0]
    out: list[tuple[int, int, str] | str] = []
    run = 0
    for v in seq[: nz[-1] + 1] if nz else []:
        if v == 0:
            run += 1
            continue
        while run > 15:
            out.append("ZRL")
            run -= 16
        out.append((run, *size_bits(v)))
        run = 0
    return out + ["EOB"]


# === SNIPPET: matrix | Ma trận DCT 8 x 8 (7.14) ===
print("4 cột đầu của A, làm tròn 3 chữ số:")
show(A8[:, :4], "{:6.3f}")
mirror = all(np.allclose(A8[i, 7 - j], (-1) ** i * A8[i, j]) for i in range(8) for j in range(8))
print("A[i, 7-j] = (-1)^i A[i, j]:", mirror)
print("A A^T = I:", bool(np.allclose(A8 @ A8.T, np.eye(8))))


# === SNIPPET: blocks | Hai khối 8 x 8: bầu trời và bãi cỏ ===
BLOCKS = {"bầu trời": (32, 224), "bãi cỏ": (232, 192)}
for name, (r, c) in BLOCKS.items():
    b = camera[r:r + 8, c:c + 8]
    out = jpeg_block(b)
    print(f"{name}, hàng {r}, cột {c}:")
    print(f"  trung bình {b.mean():.2f}, độ lệch {b.std():.2f}")
    print(f"  F(0,0) = {out['F'][0, 0]:.3f}")
    print(f"  8 x (trung bình - 128) = {8 * (b.mean() - 128):.3f}")
    big = int((np.abs(out["F"]) >= 10).sum())
    print(f"  {big} hệ số có |F| >= 10")


# === SNIPPET: quant | Lượng tử với bảng (7.15), Qs = 1 ===
for name, (r, c) in BLOCKS.items():
    out = jpeg_block(camera[r:r + 8, c:c + 8])
    print(f"{name}: {int((out['Fq'] != 0).sum())} hệ số khác 0")
    show(out["Fq"], "{:3.0f}")


# === SNIPPET: zigzag | Quét zig-zag khối bãi cỏ ===
grass = jpeg_block(camera[232:240, 192:200])["Fq"].astype(int)
zz = [int(grass[i, j]) for i, j in zigzag(8)]
last = max(k for k, v in enumerate(zz) if v != 0)
print("thứ tự:", " ".join(f"({i},{j})" for i, j in zigzag(8)[:5]), "...")
for k in range(0, last + 1, 8):
    print("  " + " ".join(f"{v:3d}" for v in zz[k:min(k + 8, last + 1)]))
print(f"rồi {63 - last} số 0")
print("số ZRL cần dùng:", ac_pairs(zz[1:]).count("ZRL"))


# === SNIPPET: dc | Hệ số DC của các khối kề nhau ===
row_dc = [int(jpeg_block(camera[32:40, c:c + 8])["Fq"][0, 0]) for c in range(160, 256, 8)]
print("DC, 12 khối ở hàng 32, cột 160 tới 248:")
print(" ", *row_dc)
diffs = [row_dc[0]] + [row_dc[k] - row_dc[k - 1] for k in range(1, len(row_dc))]
print("hiệu với khối trước:")
print(" ", *diffs)


# === SNIPPET: hand | Mã một khối thành chuỗi bit ===
DC_CODE = {0: "00", 1: "010", 2: "011", 3: "100", 4: "101", 5: "110", 6: "1110"}       # Bảng 7.2
AC_CODE = {(0, 1): "00", (0, 2): "01", (0, 3): "100", "EOB": "1010", (0, 4): "1011",    # Bảng 7.3
           (1, 1): "1100", (0, 5): "11010", (1, 2): "11011", (2, 1): "11100",
           (3, 1): "111010", (4, 1): "111011", (0, 6): "1111000", (1, 3): "1111001",
           (5, 1): "1111010", (6, 1): "1111011", (0, 7): "11111000", (2, 2): "11111001",
           (7, 1): "11111010", (1, 4): "111110110", "ZRL": "11111111001"}
block = np.zeros((8, 8), dtype=int)
block[0, 0], block[0, 1], block[2, 0], block[1, 1], block[3, 0] = 20, 5, -2, 1, -1
prev_dc = 23
seq = [int(block[i, j]) for i, j in zigzag(8)]
d = seq[0] - prev_dc
s, extra = size_bits(d)
bits = DC_CODE[s] + extra
print(f"DC: d = {seq[0]} - {prev_dc} = {d}")
print(f"  size {s}: {DC_CODE[s]}, bit phụ {extra}")
for item in ac_pairs(seq[1:]):
    if isinstance(item, str):
        print(f"{item}: {AC_CODE[item]}")
        bits += AC_CODE[item]
    else:
        run, size, extra = item
        print(f"({run},{size}) bit phụ {extra}: {AC_CODE[(run, size)]} {extra}")
        bits += AC_CODE[(run, size)] + extra
print("chuỗi bit:")
print(" ", bits)
print(f"{len(bits)} bit thay cho 64 x 8 = 512 bit")


# === SNIPPET: pillow | JPEG thật bằng Pillow ===
def jpeg_bytes(img: Image.Image, quality: int) -> tuple[int, np.ndarray, dict]:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    back = Image.open(io.BytesIO(buf.getvalue()))
    return len(buf.getvalue()), np.asarray(back).astype(float), back.quantization


cam_img = Image.fromarray(camera.astype(np.uint8))
for q in (50, 25, 75):
    print(f"quality {q}: hàng đầu bảng độ sáng")
    print(" ", list(jpeg_bytes(cam_img, q)[2][0])[:8])
print("ảnh camera, 65536 điểm, 8 bit:")
print("   q   byte  bit/điểm   RMSE")
for q in (90, 75, 50, 25, 10):
    n, back, _ = jpeg_bytes(cam_img, q)
    rmse = math.sqrt(((back - camera) ** 2).mean())
    print(f"  {q:2d}  {n:5d}  {8 * n / camera.size:8.2f}  {rmse:5.2f}")
for qs in (1, 2):
    own = math.sqrt(((compress(camera, qs) - camera) ** 2).mean())
    print(f"tự làm bằng jpeg_block, Qs = {qs}: RMSE {own:.2f}")
astro = Image.open(ROOT / "public/images/xla/samples/astronaut.png").convert("RGB")
raw = 3 * astro.width * astro.height
print(f"ảnh màu {astro.width} x {astro.height}, {raw} byte:")
for q in (90, 75, 50):
    n = jpeg_bytes(astro, q)[0]
    print(f"  q {q}: {n} byte, nén {raw / n:.1f} lần")


# === SNIPPET: drawn | Ảnh vẽ bằng máy tính ===
drawn = Image.new("L", (256, 256), 255)
pen = ImageDraw.Draw(drawn)
for x in range(0, 256, 32):
    pen.line([(x, 0), (x, 255)], fill=0)
pen.rectangle([40, 40, 120, 100], fill=0)
pen.ellipse([150, 140, 230, 220], outline=0, width=3)
pen.line([(10, 250), (250, 130)], fill=80, width=2)
d_arr = np.asarray(drawn).astype(float)
# Nén không mất thông tin bằng bz2: kích thước PNG đổi theo bản zlib đi kèm Pillow,
# còn bzip2 1.0.8 cho cùng một số byte trên mọi máy.
lossless = bz2.compress(drawn.tobytes(), 9)
n, back, _ = jpeg_bytes(drawn, 75)
print(f"nén không mất gì (bz2): {len(lossless)} byte")
print("  giải nén ra đúng hình:", bz2.decompress(lossless) == drawn.tobytes())
print(f"JPEG q 75: {n} byte")
print(f"  sai lớn nhất {int(np.abs(back - d_arr).max())} mức,"
      f" RMSE {math.sqrt(((back - d_arr) ** 2).mean()):.2f}")


# === SNIPPET: blocking | Đứt khối khi Qs lớn ===
def jumps(img: np.ndarray) -> tuple[float, float]:
    """Trung bình |hiệu| hai điểm kề nhau theo hàng: qua biên khối và bên trong khối."""
    d = np.abs(np.diff(img, axis=1))
    edge = d[:, 7::8]
    inside = np.delete(d, np.s_[7::8], axis=1)
    return float(edge.mean()), float(inside.mean())


sky = np.s_[0:96, 0:256]
print("vùng trời, |hiệu| hai điểm kề nhau:")
print(f"{'':10}qua biên  trong khối")
e, i = jumps(camera[sky])
print(f"{'ảnh gốc':10}{e:8.2f}  {i:10.2f}")
for qs in (1, 8):
    e, i = jumps(compress(camera, qs)[sky])
    print(f"{'Qs = ' + str(qs):10}{e:8.2f}  {i:10.2f}")


# === SNIPPET: check | Đáp án phần tự kiểm tra ===
for v in (6, -1, -5, 12):
    print(f"câu 1: {v} -> {size_bits(v)}")
f00 = -77.6
q = int(round_half_away(np.array(f00 / (16 * 2))))
print(f"câu 2: round({f00}/32) = {q}")
print(f"  giải lượng tử: {q * 32}")
print("câu 3:")
for item in ac_pairs([3, 0, 0, -2, 0, 0, 0, 0, 1] + [0] * 54):
    print(" ", item)
print("câu 4: codebyte của (2, 1) =", hex(16 * 2 + 1))
