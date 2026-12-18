"""XLA-13: Nén ảnh không mất thông tin (giáo trình tr.201-217, bài tập 7.1, 7.2, 7.4 tr.230).

Dư thừa và tỷ lệ nén (7.1), độ dài mã trung bình (7.2), entropy (7.5)-(7.7),
mã Huffman, mã số học, mã loạt dài và mã dự đoán (7.11)-(7.13).
"""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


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


# === SNIPPET: size | Ảnh và video chưa nén lớn tới đâu ===
frame = 1920 * 1080 * 3
print("=== 1. Một khung hình Full HD 24 bit:", frame, "byte, khoảng", round(frame / 2**20, 2), "MiB ===")
print("Một phút video 30 khung hình/giây:", round(frame * 30 * 60 / 2**30, 2), "GiB")


# === SNIPPET: redundancy | Dư thừa mã: độ dài cố định và độ dài thay đổi ===
probs = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
codes = huffman(probs)
lavg = sum(probs[s] * len(codes[s]) for s in probs)
print("\n=== 2. Nguồn bốn biểu tượng ===")
for s in probs:
    print(f"{s}: P = {probs[s]}  mã Huffman = {codes[s]}")
print(f"mã cố định 2 bit, Huffman L_avg = {lavg:.2f} bit, entropy H = {entropy(probs.values()):.4f} bit")
print(f"tỷ lệ dư thừa (7.1) của mã 2 bit so với Huffman: R = 1 - {lavg:.2f}/2 = {1 - lavg / 2:.3f}")


# === SNIPPET: book | Bảng 7.1 và ví dụ 7.1 của giáo trình ===
table = {0: 0.085, 140: 0.035, 204: 0.295, 255: 0.585}
print("\n=== 3. Bảng 7.1 (bài tập 7.1 và 7.2) ===")
print(f"entropy = {entropy(table.values()):.4f} bit/điểm ảnh")
book = huffman({str(k): v for k, v in table.items()})
print("Huffman:", ", ".join(f"{k} -> {book[str(k)]}" for k in table),
      f" L_avg = {sum(p * len(book[str(k)]) for k, p in table.items()):.3f} bit")
ex71 = huffman({"a": 12, "b": 2, "c": 1, "d": 1})
print("Ví dụ 7.1:", ", ".join(f"{s} -> {ex71[s]}" for s in "abcd"))


# === SNIPPET: arithmetic | Mã số học ===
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


print("\n=== 4. Mã số học cho 'bca', P(a) = 0,6, P(b) = 0,3, P(c) = 0,1 (Hình 7.3) ===")
for ch, lo, hi in arithmetic("bca", {"a": Fraction(6, 10), "b": Fraction(3, 10), "c": Fraction(1, 10)}):
    print(f"sau '{ch}': [{float(lo):.4f}, {float(hi):.4f})")

print("\n=== Mã số học cho 'cab', P(a) = 0,5, P(b) = 0,3, P(c) = 0,2 ===")
steps = arithmetic("cab", {"a": Fraction(1, 2), "b": Fraction(3, 10), "c": Fraction(1, 5)})
for ch, lo, hi in steps:
    print(f"sau '{ch}': [{float(lo):.4f}, {float(hi):.4f})  độ rộng {float(hi - lo):.4f}")
lo, hi = steps[-1][1], steps[-1][2]
bits = binary_code(lo, hi)
print(f"mã nhị phân: 0.{bits}, từ {float(Fraction(int(bits, 2), 2 ** len(bits)))} tới {float(Fraction(int(bits, 2) + 1, 2 ** len(bits)))}"
      f"  ({len(bits)} bit; lượng thông tin -log2(độ rộng) = {-math.log2(hi - lo):.3f} bit)")


# === SNIPPET: rle | Mã loạt dài ===
def runs(row: list[int]) -> list[tuple[int, int]]:
    out = []
    for v in row:
        if out and out[-1][0] == v:
            out[-1] = (v, out[-1][1] + 1)
        else:
            out.append((v, 1))
    return out


print("\n=== 5. Mã loạt dài ===")
binary_row = [0] * 9 + [1] * 4 + [0] * 3 + [1] * 8
print("hàng nhị phân:", "".join(map(str, binary_row)))
print("các cặp (giá trị, độ dài):", runs(binary_row))
print("chỉ ghi độ dài, bắt đầu bằng loạt 0:", [n for _, n in runs(binary_row)])
gray_row = [52, 55, 61, 59, 79, 61, 76, 61]
print("hàng xám không lặp:", gray_row, "->", len(runs(gray_row)), "cặp, tức", 2 * len(runs(gray_row)), "số thay cho", len(gray_row))


# === SNIPPET: predict | Mã dự đoán trên ảnh camera ===
row = [100, 102, 103, 103, 105, 110, 111, 111]
err = [row[0]] + [row[i] - row[i - 1] for i in range(1, len(row))]
print("\n=== 6. Mã dự đoán ===")
print("hàng ảnh:", row)
print("sai số dự đoán (7.11) với f^_n = f_(n-1):", err)
back = list(np.cumsum(err))
print("khôi phục theo (7.12):", [int(v) for v in back])

img = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L")).astype(int)


def image_entropy(values: np.ndarray) -> float:
    c = Counter(values.ravel().tolist())
    n = values.size
    return entropy(v / n for v in c.values())


left = np.zeros_like(img)
left[:, 1:] = img[:, :-1]
e1 = img - left
e1[:, 0] = img[:, 0]
e2 = img.copy()                                   # A bên trái, C phía trên (Hình 7.7)
e2[1:, 1:] = img[1:, 1:] - (img[1:, :-1] + img[:-1, 1:]) // 2
e2[0, 1:] = img[0, 1:] - img[0, :-1]
e2[1:, 0] = img[1:, 0] - img[:-1, 0]
print(f"ảnh camera: entropy {image_entropy(img):.4f} bit/điểm ảnh")
print(f"sai số dự đoán 1 chiều, X^ = A: {image_entropy(e1):.4f} bit/điểm ảnh")
print(f"sai số dự đoán 2 chiều, X^ = (A + C)/2 làm tròn xuống: {image_entropy(e2):.4f} bit/điểm ảnh")
print(f"tỷ lệ sai số 1 chiều nằm trong [-8, 8]: {100 * (np.abs(e1[:, 1:]) <= 8).mean():.2f}%")


# === SNIPPET: check | Kiểm tra đáp án bài tập 7.4 ===
print("\n=== 7. Bài tập 7.4: 'aaabbab', P(a) = 0,75, P(b) = 0,25 ===")
steps = arithmetic("aaabbab", {"a": Fraction(3, 4), "b": Fraction(1, 4)})
for ch, lo, hi in steps:
    print(f"sau '{ch}': [{lo}, {hi}) = [{float(lo):.6f}, {float(hi):.6f})")
lo, hi = steps[-1][1], steps[-1][2]
bits = binary_code(lo, hi)
print(f"mã nhị phân: 0.{bits} ({len(bits)} bit), tức khoảng [{float(Fraction(int(bits, 2), 2 ** len(bits)))},"
      f" {float(Fraction(int(bits, 2) + 1, 2 ** len(bits)))})")
print(f"lượng thông tin của chuỗi: {-math.log2(hi - lo):.4f} bit")
