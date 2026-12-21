"""XLA-48: Bài tập chương 7 (giáo trình tr.230-231).

Mỗi bài của sách có một bài tương tự với số liệu riêng: ảnh ngôi nhà 8 x 8 tự vẽ, chuỗi 'abaaa',
khối 4 x 4 có cạnh dọc, hai khối của ảnh camera (Lav Varshney, CC0) và ảnh astronaut (NASA, phạm vi
công cộng). Các hàm entropy, huffman chép nguyên từ xla-45.py; arithmetic, binary_code, decode từ
xla-46.py; dct_matrix, round_half_away, zigzag, jpeg_block, size_bits, ac_pairs, huffman_tables,
scan_bytes, block_bits từ xla-47.py.
"""

from __future__ import annotations

import io
import math
import tempfile
from collections import Counter
from fractions import Fraction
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


def entropy(probs) -> float:
    return -sum(p * math.log2(p) for p in probs if p > 0)


def huffman(counts: dict[str, float]) -> dict[str, str]:
    """Ghép hai nút nhỏ nhất cho tới khi còn một. Nút lấy ra trước nhận bit 1, nút sau nhận bit 0.
    Khi bằng nhau, nút đứng sau trong danh sách (xếp theo xác suất giảm dần) được lấy trước."""
    order = sorted(counts, key=lambda s: -counts[s])
    if len(order) == 1:
        return {order[0]: "0"}
    nodes = [(counts[s], i, [s]) for i, s in enumerate(order)]
    codes = {s: "" for s in order}
    next_id = len(nodes)
    while len(nodes) > 1:
        nodes.sort(key=lambda n: (n[0], -n[1]))
        (w1, _, s1), (w2, _, s2) = nodes[0], nodes[1]
        for s in s1:
            codes[s] = "1" + codes[s]
        for s in s2:
            codes[s] = "0" + codes[s]
        nodes = nodes[2:] + [(w1 + w2, next_id, s1 + s2)]
        next_id += 1
    return codes


def arithmetic(text: str, probs: dict[str, Fraction]) -> list[tuple[str, Fraction, Fraction]]:
    symbols = sorted(probs)
    starts, acc = {}, Fraction(0)
    for s in symbols:
        starts[s] = acc
        acc += probs[s]
    low, high = Fraction(0), Fraction(1)
    steps = []
    for ch in text:
        width = high - low
        low, high = low + width * starts[ch], low + width * (starts[ch] + probs[ch])
        steps.append((ch, low, high))
    return steps


def binary_code(low: Fraction, high: Fraction) -> str:
    """k bit ngắn nhất b1..bk sao cho mọi số bắt đầu bằng 0.b1..bk đều nằm trong [low, high).
    Khi đó bộ giải mã đọc thêm bit nào phía sau cũng không ra khỏi khoảng."""
    k = 1
    while True:
        m = math.ceil(low * 2**k)
        if Fraction(m + 1, 2**k) <= high:
            return format(m, f"0{k}b")
        k += 1


def decode(value: Fraction, probs: dict[str, Fraction], n: int) -> list[tuple[str, Fraction, Fraction]]:
    """Giải mã n ký hiệu: tìm đoạn chứa value, thu khoảng, lặp lại."""
    symbols = sorted(probs)
    low, high = Fraction(0), Fraction(1)
    out = []
    for _ in range(n):
        width, acc = high - low, Fraction(0)
        for s in symbols:
            lo, hi = low + width * acc, low + width * (acc + probs[s])
            if lo <= value < hi:
                out.append((s, lo, hi))
                low, high = lo, hi
                break
            acc += probs[s]
    return out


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


buf = io.BytesIO()
Image.fromarray(camera.astype(np.uint8)).save(buf, "JPEG", quality=50)
tables = huffman_tables(buf.getvalue())
DC, AC = tables[0x00], tables[0x10]                      # bảng chuẩn cho kênh sáng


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


def mat(m: np.ndarray, fmt: str = "{:4g}") -> None:
    for row in m:
        print("  " + "".join(fmt.format(round(float(v), 6) + 0.0) for v in row))


# === SNIPPET: bt71 | Bài 7.1: entropy của ảnh ngôi nhà ===
W, D, R, G, B = 255, 0, 96, 192, 64                      # nền, viền, mái, tường, cửa
house = np.array([
    [W, W, W, D, D, W, W, W],
    [W, W, D, R, R, D, W, W],
    [W, D, R, R, R, R, D, W],
    [D, D, D, D, D, D, D, D],
    [W, D, G, G, G, G, D, W],
    [W, D, G, B, B, G, D, W],
    [W, D, G, B, B, G, D, W],
    [W, D, D, D, D, D, D, W],
])
counts = Counter(house.ravel().tolist())
levels = sorted(counts, key=lambda k: -counts[k])
print("mức  số điểm   P(k)")
for k in levels:
    print(f"{k:4d} {counts[k]:6d}   {counts[k] / 64:.4f}")
H = entropy([counts[k] / 64 for k in levels])
print(f"entropy H = {H:.4f} bit/điểm")


# === SNIPPET: bt72 | Bài 7.2: mã Huffman cho ảnh ngôi nhà ===
codes = huffman(counts)
print("mức  số điểm  mã")
for k in levels:
    print(f"{k:4d} {counts[k]:6d}    {codes[k]}")
total = sum(counts[k] * len(codes[k]) for k in levels)
print(f"tổng {total} bit, {total / 64:.4f} bit/điểm")
print(f"mã 3 bit cố định: {64 * 3} bit")
print(f"mã 8 bit: {64 * 8} bit")


# === SNIPPET: bt73 | Bài 7.3: chương trình mã Huffman một file văn bản ===
def huffman_file(path: Path) -> tuple[dict[str, str], str]:
    text = path.read_text(encoding="utf-8")
    counts = Counter(text)                                # a. phân bố xác suất
    codes = huffman(counts)                               # b. cây Huffman
    return codes, "".join(codes[ch] for ch in text)       # c. ánh xạ ký hiệu sang mã


def unhuffman(codes: dict[str, str], bits: str) -> str:
    back, out, cur = {c: s for s, c in codes.items()}, [], ""
    for b in bits:
        cur += b
        if cur in back:                                   # mã tiền tố: gặp là cắt được ngay
            out.append(back[cur])
            cur = ""
    return "".join(out)


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "vanban.txt"
    path.write_text("con cá con cua", encoding="utf-8")
    codes, bits = huffman_file(path)
    text = path.read_text(encoding="utf-8")
print("ký hiệu  lần  mã")
for s in sorted(codes, key=lambda s: (len(codes[s]), codes[s])):
    print(f"  {repr(s):5} {text.count(s):4d}  {codes[s]}")
print(f"{len(text)} ký tự thành {len(bits)} bit:")
print(f"  {bits[:28]}")
print(f"  {bits[28:]}")
print(f"giải mã đúng: {unhuffman(codes, bits) == text}")


# === SNIPPET: bt74 | Bài 7.4: mã số học chuỗi 'abaaa' ===
probs = {"a": Fraction(4, 5), "b": Fraction(1, 5)}
steps = arithmetic("abaaa", probs)
for ch, low, high in steps:
    print(f"  {ch}: [{float(low):.5f}, {float(high):.5f})")
low, high = steps[-1][1], steps[-1][2]
print(f"độ rộng {float(high - low):.5f}, thông tin {-math.log2(high - low):.2f} bit")
code = binary_code(low, high)
value = Fraction(int(code, 2), 2 ** len(code))
print(f"mã {code}, tức số {float(value)}")
print(f"giải mã: {''.join(s for s, _, _ in decode(value, probs, 5))}")


# === SNIPPET: bt76 | Bài 7.6: chương trình mã số học một file văn bản ===
def arithmetic_file(path: Path) -> tuple[str, int, dict[str, Fraction]]:
    text = path.read_text(encoding="utf-8")
    probs = {s: Fraction(c, len(text)) for s, c in Counter(text).items()}
    _, low, high = arithmetic(text, probs)[-1]            # phân số đúng tuyệt đối, không làm tròn
    return binary_code(low, high), len(text), probs


def arithmetic_float(text: str, probs: dict[str, float]) -> tuple[float, float]:
    """Cùng cách làm nhưng dùng số thực 64 bit của máy tính."""
    starts, acc = {}, 0.0
    for s in sorted(probs):
        starts[s] = acc
        acc += probs[s]
    low, high = 0.0, 1.0
    for ch in text:
        width = high - low
        low, high = low + width * starts[ch], low + width * (starts[ch] + probs[ch])
    return low, high


text = "con cá con cua, " * 3 + "con cá con cua"
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "vanban.txt"
    path.write_text(text, encoding="utf-8")
    code, n, probs = arithmetic_file(path)
value = Fraction(int(code, 2), 2 ** len(code))
back = "".join(s for s, _, _ in decode(value, probs, n))
print(f"{n} ký tự, mã dài {len(code)} bit")
print(f"số thực: {float(value):.12f}...")
print(f"giải mã đúng: {back == text}")
fprobs = {s: float(p) for s, p in probs.items()}
for k in range(1, n + 1):
    lo, hi = arithmetic_float(text[:k], fprobs)
    if lo >= hi:
        print(f"số thực 64 bit: hết chỗ ở ký tự {k}")
        print(f"  low = high = {lo:.12f}")
        break


# === SNIPPET: bt77a | Bài 7.7 a, b: DCT 4 x 4 và lượng tử QP = 2 ===
A4 = dct_matrix(4)                                        # (A.52) với n = 4
X = np.array([
    [3, 3, 9, 9],
    [3, 3, 9, 9],
    [3, 4, 9, 10],
    [4, 4, 10, 10],
], dtype=float)
print("ma trận A (4 x 4):")
mat(A4, "{:8.4f}")
print(f"A A^T = I: {np.allclose(A4 @ A4.T, np.eye(4))}")
F = A4 @ X @ A4.T
print("F = A X A^T:")
mat(F, "{:8.3f}")
Fq = round_half_away(F / 2)
print("sau lượng tử QP = 2:")
mat(Fq)


# === SNIPPET: bt77c | Bài 7.7 c, d, e: zig-zag, xác suất, Huffman ===
seq = [int(Fq[i, j]) for i, j in zigzag(4)]
print("zig-zag:", seq[:8])
print("        ", seq[8:])
freq = Counter(seq)
codes = huffman(freq)
print("giá trị  lần   P      mã")
for v in sorted(freq, key=lambda v: (-freq[v], v)):
    print(f"  {v:4d} {freq[v]:5d}  {freq[v] / 16:.4f}  {codes[v]}")
bits = "".join(codes[v] for v in seq)
print(f"{len(bits)} bit: {bits}")
print(f"entropy {entropy([c / 16 for c in freq.values()]):.4f} bit/ký hiệu")
print(f"mã 3 bit cố định: {16 * 3} bit")


# === SNIPPET: bt78 | Bài 7.8 và 7.9: dự đoán rồi nén theo JPEG ===
def residual(f: np.ndarray) -> np.ndarray:
    """(7.11) với bậc 1: đoán mỗi điểm bằng điểm bên trái; cột đầu đoán bằng điểm phía trên;
    điểm đầu tiên đoán bằng 128."""
    e = np.zeros_like(f)
    e[0, 0] = f[0, 0] - 128
    e[1:, 0] = f[1:, 0] - f[:-1, 0]
    e[:, 1:] = f[:, 1:] - f[:, :-1]
    return e


def rebuild(e: np.ndarray) -> np.ndarray:
    """(7.12): cộng dồn sai số theo đúng thứ tự đã đoán."""
    f = np.zeros_like(e)
    f[0, 0] = e[0, 0] + 128
    for y in range(1, 8):
        f[y, 0] = e[y, 0] + f[y - 1, 0]
    for x in range(1, 8):
        f[:, x] = e[:, x] + f[:, x - 1]
    return f


def predict_jpeg(f: np.ndarray) -> dict:
    e = residual(f)
    Eq = round_half_away((A8 @ e @ A8.T) / Q_LUMA)       # DCT và lượng tử, không trừ 128
    e_rec = A8.T @ (Eq * Q_LUMA) @ A8
    rec = np.clip(np.floor(rebuild(e_rec) + 0.5), 0, 255)
    return {"e": e, "Eq": Eq, "rec": rec, "bits": len(block_bits(Eq))}


results = {}
for name, (r, c) in (("ít chi tiết", (80, 144)), ("nhiều chi tiết", (80, 120))):
    f = camera[r:r + 8, c:c + 8]
    direct = jpeg_block(f)
    pred = predict_jpeg(f)
    results[name] = (f, direct, pred)
    print(f"khối {name}:")
    print("            bit  hệ số   SAD  max")
    for label, Fq, bits, rec in (("thẳng", direct["Fq"], len(block_bits(direct["Fq"])), direct["rec"]),
                                 ("dự đoán", pred["Eq"], pred["bits"], pred["rec"])):
        err = np.abs(rec - f)
        print(f"  {label:8}{bits:5d}{int((Fq != 0).sum()):7d}{int(err.sum()):6d}{int(err.max()):5d}")
f, direct, pred = results["ít chi tiết"]
print("sai số dự đoán e, khối ít chi tiết:")
mat(pred["e"])
print("sai số sau giải nén, dự đoán + JPEG:")
mat(pred["rec"] - f)


# === SNIPPET: bt710 | Bài 7.10: nén ảnh màu theo JPEG ===
def to_ycbcr(rgb: np.ndarray) -> list[np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b                # (5.17)
    return [y, 128 + 0.564 * (b - y), 128 + 0.713 * (r - y)]


def to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r = y + (cr - 128) / 0.713
    b = y + (cb - 128) / 0.564
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return np.stack([r, g, b], axis=-1)


def channel(ch: np.ndarray, Q: np.ndarray, dc: dict, ac: dict) -> tuple[int, np.ndarray]:
    """Một kênh: từng khối 8 x 8 qua DCT, lượng tử, zig-zag, mã Huffman; trả về số bit và ảnh giải nén."""
    rec, bits, prev = np.zeros_like(ch), 0, 0
    for r in range(0, ch.shape[0], 8):
        for c in range(0, ch.shape[1], 8):
            Fq = round_half_away((A8 @ (ch[r:r + 8, c:c + 8] - 128) @ A8.T) / Q)
            rec[r:r + 8, c:c + 8] = A8.T @ (Fq * Q) @ A8 + 128
            zz = [int(Fq[i, j]) for i, j in zigzag(8)]
            size, extra = size_bits(zz[0] - prev)
            bits += len(dc[size]) + len(extra)
            prev = zz[0]
            for item in ac_pairs(zz[1:]):
                if item == "EOB":
                    bits += len(ac[0x00])
                elif item == "ZRL":
                    bits += len(ac[0xF0])
                else:
                    bits += len(ac[16 * item[0] + item[1]]) + len(item[2])
    return bits, rec


rgb = np.asarray(Image.open(ROOT / "public/images/xla/samples/astronaut.png").convert("RGB")).astype(float)
buf = io.BytesIO()
Image.fromarray(rgb.astype(np.uint8)).save(buf, "JPEG", quality=50, subsampling=0)
color_file = buf.getvalue()
qt = Image.open(io.BytesIO(color_file)).quantization
Q_CHROMA = np.array(qt[1]).reshape(8, 8)
t = huffman_tables(color_file)
print(f"bảng 0 của file trùng (7.15): {np.array_equal(np.array(qt[0]).reshape(8, 8), Q_LUMA)}")
print("bảng lượng tử kênh màu, 4 hàng đầu:")
mat(Q_CHROMA[:4])
ycc = to_ycbcr(rgb)
ny, ry = channel(ycc[0], Q_LUMA, t[0x00], t[0x10])
nb, rb = channel(ycc[1], Q_CHROMA, t[0x01], t[0x11])
nr, rr = channel(ycc[2], Q_CHROMA, t[0x01], t[0x11])
color_rec = np.clip(np.floor(to_rgb(ry, rb, rr) + 0.5), 0, 255)
print(f"bit: Y {ny}, Cb {nb}, Cr {nr}")
print(f"tổng {math.ceil((ny + nb + nr) / 8)} byte, ảnh gốc {rgb.size} byte")
pil = np.asarray(Image.open(io.BytesIO(color_file))).astype(float)
print(f"Pillow: dữ liệu ảnh {scan_bytes(color_file)} byte")
print(f"RMSE tự làm {math.sqrt(((color_rec - rgb) ** 2).mean()):.2f},"
      f" Pillow {math.sqrt(((pil - rgb) ** 2).mean()):.2f}")
