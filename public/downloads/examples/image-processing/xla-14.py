"""XLA-14: Nén JPEG và biến đổi cosin rời rạc (giáo trình tr.218-231, phụ lục A.2 tr.246-247).

DCT bằng ma trận (A.50)-(A.52), lượng tử (7.15), (7.17), giải lượng tử (7.18), quét zig-zag,
cặp (run, size) của mã loạt dài, độ đo SAD (7.8), RMSE (7.9), SNR (7.10). Bài tập 7.7.
Như ví dụ trong giáo trình, khối 8 x 8 được trừ 128 trước khi biến đổi.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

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


# === SNIPPET: matrix | Ma trận DCT 4 x 4 theo (A.52) ===
A4 = dct_matrix(4)
print("=== 1. Ma trận DCT 4 x 4 ===")
show(A4, "{:7.3f}")
print("A A^T = I:", bool(np.allclose(A4 @ A4.T, np.eye(4))))


# === SNIPPET: bt77 | Bài tập 7.7: khối 4 x 4, bước lượng tử 2 ===
X = np.array([[7, 6, 6, 6], [6, 6, 6, 5], [6, 6, 5, 5], [6, 5, 5, 4]], dtype=float)
Y = A4 @ X @ A4.T
print("\n=== 2. Bài tập 7.7 ===")
print("a. Y = A X A^T:")
show(Y, "{:7.3f}")
Yq = round_half_away(Y / 2)
print("b. lượng tử với QP = 2:")
show(Yq, "{:4.0f}")
seq = [int(Yq[i, j]) for i, j in zigzag(4)]
print("c. quét zig-zag:", seq)
counts = Counter(seq)
print("d. phân bố:", ", ".join(f"{v}: {counts[v]}/16" for v in sorted(counts, key=lambda v: (-counts[v], v))))


def huffman(weights: dict) -> dict:
    """Cùng quy tắc với bài Nén ảnh: entropy và mã không mất thông tin."""
    order = sorted(weights, key=lambda s: -weights[s])
    nodes = [(weights[s], i, [s]) for i, s in enumerate(order)]
    codes = {s: "" for s in order}
    nid = len(nodes)
    while len(nodes) > 1:
        nodes.sort(key=lambda t: (t[0], -t[1]))
        (w1, _, s1), (w2, _, s2) = nodes[0], nodes[1]
        for s in s1:
            codes[s] = "1" + codes[s]
        for s in s2:
            codes[s] = "0" + codes[s]
        nodes = nodes[2:] + [(w1 + w2, nid, s1 + s2)]
        nid += 1
    return codes


codes = huffman(dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))))
print("e. mã Huffman:", ", ".join(f"{v} -> {codes[v]}" for v in sorted(codes, key=lambda v: (len(codes[v]), v))))
bits = sum(len(codes[v]) for v in seq)
print(f"   chuỗi 16 hệ số tốn {bits} bit, so với 16 x 2 = 32 bit nếu dùng mã cố định 2 bit cho ba giá trị")
Xr = A4.T @ (Yq * 2) @ A4
print("khôi phục (A.51) rồi làm tròn:")
show(np.round(Xr), "{:4.0f}")
print("SAD (7.8) =", int(np.abs(np.round(Xr) - X).sum()))


# === SNIPPET: blocks | Hai khối 8 x 8 của ảnh camera: bầu trời và bãi cỏ ===
camera = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L")).astype(float)
A8 = dct_matrix(8)


def jpeg_block(block: np.ndarray, qs: float = 1.0) -> dict:
    F = A8 @ (block - 128) @ A8.T                       # (A.50)
    Fq = round_half_away(F / (Q_LUMA * qs))              # (7.17)
    rec = A8.T @ (Fq * Q_LUMA * qs) @ A8 + 128           # (7.18), (A.51)
    rec = np.clip(np.floor(rec + 0.5), 0, 255)
    return {"F": F, "Fq": Fq, "rec": rec}


print("\n=== 3. Khối 8 x 8, Qs = 1 ===")
for name, (r, c) in (("bầu trời", (4, 28)), ("bãi cỏ", (29, 24))):
    b = camera[8 * r:8 * r + 8, 8 * c:8 * c + 8]
    out = jpeg_block(b)
    nz = int((out["Fq"] != 0).sum())
    sad = int(np.abs(out["rec"] - b).sum())
    rmse = math.sqrt(((out["rec"] - b) ** 2).mean())
    print(f"{name} (hàng {8 * r}, cột {8 * c}): độ lệch chuẩn {b.std():.2f}, F(0,0) = {out['F'][0, 0]:.2f},"
          f" {nz} hệ số khác 0, SAD = {sad}, RMSE = {rmse:.2f}")
    if name == "bãi cỏ":
        print("  khối hệ số sau lượng tử:")
        show(out["Fq"], "{:4.0f}")
    else:
        print("  khối hệ số sau lượng tử, 4 x 4 góc trên trái (phần còn lại đều bằng 0):")
        show(out["Fq"][:4, :4], "{:4.0f}")


# === SNIPPET: entropy | Từ khối hệ số tới chuỗi bit: zig-zag, (run, size) và bit phụ ===
def size_bits(v: int) -> tuple[int, str]:
    """Nhóm size và bit phụ của Bảng 7.2: số dương ghi nhị phân, số âm ghi phần bù một."""
    if v == 0:
        return 0, ""
    s = abs(v).bit_length()
    return s, format(v if v > 0 else v + (1 << s) - 1, f"0{s}b")


grass = jpeg_block(camera[232:240, 192:200])["Fq"].astype(int)
zz = [int(grass[i, j]) for i, j in zigzag(8)]
last = max(k for k, v in enumerate(zz) if v != 0)
print("\n=== 4. Bãi cỏ sau quét zig-zag ===")
print("DC =", zz[0], " size, bit phụ:", size_bits(zz[0]))
print("AC tới hệ số khác 0 cuối cùng:", zz[1:last + 1])
pairs, run = [], 0
for v in zz[1:last + 1]:
    if v == 0:
        run += 1
    else:
        while run > 15:                                  # run tối đa 15; 16 số 0 liền là ZRL = (15, 0)
            pairs.append("ZRL")
            run -= 16
        pairs.append((run, *size_bits(v)))
        run = 0
print("bộ (run, size, bit phụ):", pairs + ["EOB"])
print(f"{63 - last} hệ số 0 cuối khối gói trong một ký hiệu EOB")


# === SNIPPET: image | Toàn ảnh: Qs càng lớn, càng nhiều số 0 và càng sai ===
print("\n=== 5. Toàn ảnh camera, 1024 khối ===")
for qs in (0.5, 1, 2, 4, 8):
    rec = np.zeros_like(camera)
    zeros = 0
    for r in range(0, 256, 8):
        for c in range(0, 256, 8):
            out = jpeg_block(camera[r:r + 8, c:c + 8], qs)
            rec[r:r + 8, c:c + 8] = out["rec"]
            zeros += int((out["Fq"] == 0).sum())
    rmse = math.sqrt(((rec - camera) ** 2).mean())
    snr = (rec ** 2).sum() / ((camera - rec) ** 2).sum()
    print(f"Qs = {qs}: {100 * zeros / camera.size:.2f}% hệ số bằng 0, RMSE = {rmse:.2f}, SNR (7.10) = {snr:.0f}")


# === SNIPPET: check | Kiểm tra đáp án các bài tự làm ===
print("\n=== 6. Đáp án bài tự làm ===")
for v in (6, -1, -5, 12, 0):
    print(f"Bài 2: {v} -> size, bit phụ = {size_bits(v)}")
f00 = -77.6
q = round_half_away(np.array(f00 / (16 * 2)))
print(f"Bài 3: round({f00}/(16 x 2)) = {int(q)}, giải lượng tử = {int(q) * 32}")
ac = [3, 0, 0, -2, 0, 0, 0, 0, 1] + [0] * 54
out, run = [], 0
for v in ac[: max(k for k, x in enumerate(ac) if x) + 1]:
    if v == 0:
        run += 1
    else:
        out.append((run, *size_bits(v)))
        run = 0
print("Bài 4:", out + ["EOB"])
