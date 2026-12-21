"""XLA-47: Đánh giá chất lượng nén JPEG (giáo trình mục 7.3.2, tr.224-229).

Làm lại cách của Ví dụ 7.1 và 7.2 trên hai khối của ảnh camera (Lav Varshney, CC0): DCT, lượng tử với bảng
(7.15), giải nén, đo SAD (7.8) và đếm số bit bằng bảng Huffman chuẩn của JPEG. Giáo trình chỉ in một phần
Bảng 7.3, nên bảng đủ được đọc từ một file JPEG do Pillow ghi ra, rồi đối chiếu với các dòng sách có in.
Các hàm dct_matrix, zigzag, jpeg_block, size_bits, ac_pairs chép nguyên từ xla-14.py.
"""

from __future__ import annotations

import io
import math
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


camera = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L")).astype(float)
A8 = dct_matrix(8)


def jpeg_block(block: np.ndarray, qs: float = 1.0) -> dict:
    F = A8 @ (block - 128) @ A8.T                       # (A.50)
    Fq = round_half_away(F / (Q_LUMA * qs))              # (7.17)
    rec = A8.T @ (Fq * Q_LUMA * qs) @ A8 + 128           # (7.18), (A.51)
    rec = np.clip(np.floor(rec + 0.5), 0, 255)
    return {"F": F, "Fq": Fq, "rec": rec}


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


def huffman_tables(data: bytes) -> dict[int, dict[int, str]]:
    """Đọc các đoạn DHT (FF C4) của một file JPEG và dựng mã Huffman chính tắc:
    mã ngắn trước, cùng độ dài thì tăng dần theo thứ tự ký hiệu trong file."""
    tables, i = {}, 2
    while data[i + 1] != 0xDA:                            # dừng ở đoạn SOS
        length = int.from_bytes(data[i + 2:i + 4], "big")
        seg = data[i + 4:i + 2 + length]
        j = 0
        while data[i + 1] == 0xC4 and j < len(seg):
            counts = list(seg[j + 1:j + 17])
            symbols = list(seg[j + 17:j + 17 + sum(counts)])
            code, k, table = 0, 0, {}
            for size, cnt in enumerate(counts, start=1):
                for _ in range(cnt):
                    table[symbols[k]] = format(code, f"0{size}b")
                    code += 1
                    k += 1
                code <<= 1
            tables[seg[j]] = table
            j += 17 + sum(counts)
        i += 2 + length
    return tables


def scan_bytes(data: bytes) -> int:
    """Số byte dữ liệu ảnh: từ sau đầu đoạn SOS tới trước dấu kết thúc FF D9."""
    i = 2
    while data[i + 1] != 0xDA:
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return len(data) - (i + 2 + int.from_bytes(data[i + 2:i + 4], "big")) - 2


# === SNIPPET: tables | Bảng Huffman chuẩn đọc từ file JPEG ===
buf = io.BytesIO()
Image.fromarray(camera.astype(np.uint8)).save(buf, "JPEG", quality=50)
jpeg_file = buf.getvalue()
tables = huffman_tables(jpeg_file)
DC, AC = tables[0x00], tables[0x10]                      # bảng DC và bảng AC số 0
BOOK_DC = {0: "00", 1: "010", 2: "011", 3: "100", 4: "101", 5: "110", 6: "1110",
           10: "11111110", 11: "111111110"}               # các dòng Bảng 7.2 có in
BOOK_AC = {0x01: "00", 0x02: "01", 0x03: "100", 0x00: "1010", 0x04: "1011", 0x11: "1100",
           0x05: "11010", 0x12: "11011", 0x21: "11100", 0x31: "111010", 0x41: "111011",
           0x06: "1111000", 0x13: "1111001", 0x51: "1111010", 0x61: "1111011",
           0x07: "11111000", 0x22: "11111001", 0x71: "11111010", 0x14: "111110110",
           0xF0: "11111111001"}                            # các dòng Bảng 7.3 có in
print(f"bảng DC: {len(DC)} mã, bảng AC: {len(AC)} mã")
print(f"khớp Bảng 7.2: {sum(DC[k] == v for k, v in BOOK_DC.items())}/{len(BOOK_DC)} dòng")
print(f"khớp Bảng 7.3: {sum(AC[k] == v for k, v in BOOK_AC.items())}/{len(BOOK_AC)} dòng")


def block_bits(Fq: np.ndarray, prev_dc: int = 0) -> str:
    """Chuỗi bit của một khối: hiệu DC theo Bảng 7.2, rồi các cặp AC theo bảng AC."""
    zz = [int(Fq[i, j]) for i, j in zigzag(8)]
    s, extra = size_bits(zz[0] - prev_dc)
    bits = DC[s] + extra
    for item in ac_pairs(zz[1:]):
        if item == "EOB":
            bits += AC[0x00]
        elif item == "ZRL":
            bits += AC[0xF0]
        else:
            run, size, extra = item
            bits += AC[16 * run + size] + extra
    return bits


def report(name: str, r: int, c: int) -> dict:
    f = camera[r:r + 8, c:c + 8]
    out = jpeg_block(f)
    bits = block_bits(out["Fq"])
    sad = int(np.abs(out["rec"] - f).sum())
    print(f"{name}, hàng {r}, cột {c}:")
    print(f"  độ lệch chuẩn {f.std():.2f}")
    print("  F^ sau lượng tử:")
    show(out["Fq"], "{:3.0f}")
    print("  f~ sau giải nén:")
    show(out["rec"], "{:3.0f}")
    print(f"  {int((out['Fq'] != 0).sum())} hệ số khác 0, SAD = {sad}")
    print(f"  {len(bits)} bit")
    return {"f": f, **out, "bits": bits, "sad": sad}


# === SNIPPET: smooth | Khối ít chi tiết ===
smooth = report("khối ít chi tiết", 80, 144)
zz = [int(smooth["Fq"][i, j]) for i, j in zigzag(8)]
print("  DC:", zz[0], "rồi các bộ AC:")
for item in ac_pairs(zz[1:]):
    print("   ", item)
print("  chuỗi bit:")
print("   ", smooth["bits"])


# === SNIPPET: detailed | Khối nhiều chi tiết ===
detailed = report("khối nhiều chi tiết", 80, 120)
print(f"so với khối ít chi tiết: {len(detailed['bits']) / len(smooth['bits']):.1f} lần số bit,")
print(f"  {detailed['sad'] / smooth['sad']:.1f} lần SAD")


# === SNIPPET: all | Cả 1024 khối của ảnh ===
stats = []
for r in range(0, 256, 8):
    for c in range(0, 256, 8):
        f = camera[r:r + 8, c:c + 8]
        out = jpeg_block(f)
        stats.append((f.std(), len(block_bits(out["Fq"])), int(np.abs(out["rec"] - f).sum())))
stats = np.array(stats)
print("độ lệch     số   bit trung   SAD trung")
print("chuẩn      khối       bình        bình")
for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 999)):
    sel = stats[(stats[:, 0] >= lo) & (stats[:, 0] < hi)]
    label = f"{lo}-{hi}" if hi < 999 else f"từ {lo}"
    print(f"{label:8} {len(sel):6d} {sel[:, 1].mean():10.1f} {sel[:, 2].mean():11.1f}")


# === SNIPPET: sweep | Cả ảnh với nhiều mức Qs ===
def encode(img: np.ndarray, qs: float) -> tuple[str, np.ndarray]:
    """Mã cả ảnh: hiệu DC tính với khối ngay trước theo thứ tự quét mành."""
    rec, parts, prev = np.zeros_like(img), [], 0
    for r in range(0, img.shape[0], 8):
        for c in range(0, img.shape[1], 8):
            out = jpeg_block(img[r:r + 8, c:c + 8], qs)
            parts.append(block_bits(out["Fq"], prev))
            prev = int(out["Fq"][0, 0])
            rec[r:r + 8, c:c + 8] = out["rec"]
    return "".join(parts), rec


curve = []
print("  Qs   bit/điểm   RMSE")
for qs in (0.5, 1, 2, 4, 8):
    bits, rec = encode(camera, qs)
    total = len(bits)
    rmse = math.sqrt(((rec - camera) ** 2).mean())
    curve.append((total / camera.size, rmse))
    print(f"{qs:4}   {total / camera.size:8.3f}  {rmse:5.2f}")


# === SNIPPET: pillow | So với file JPEG thật ===
bits1 = encode(camera, 1)[0]
padded = bits1 + "1" * (-len(bits1) % 8)                 # bit 1 lấp cho đủ byte cuối
raw = bytes(int(padded[k:k + 8], 2) for k in range(0, len(padded), 8))
print(f"tự mã, Qs = 1: {len(bits1)} bit = {len(raw)} byte")
print(f"  chèn 00 sau {raw.count(0xFF)} byte FF: {len(raw) + raw.count(0xFF)} byte")
print(f"file JPEG quality 50: {len(jpeg_file)} byte,")
print(f"  phần dữ liệu ảnh {scan_bytes(jpeg_file)} byte")


# === SNIPPET: check | Đáp án phần tự kiểm tra ===
f_ = np.array([[100, 102], [98, 101]])
g_ = np.array([[101, 101], [99, 99]])
print(f"câu 1: SAD = {int(np.abs(f_ - g_).sum())}, RMSE = {math.sqrt(((f_ - g_) ** 2).mean()):.2f}")
q2 = np.zeros((8, 8))
q2[0, 0], q2[0, 1] = 3, 1
bits2 = block_bits(q2)
print(f"câu 2: {bits2} ({len(bits2)} bit)")
