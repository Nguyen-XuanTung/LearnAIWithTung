"""XLA-46: Mã số học (giáo trình mục 7.2.2, tr.212-214).

Hai hàm arithmetic và binary_code giữ nguyên như bản dùng để sinh số liệu kiểm thử cho hình tương tác
(scripts/gen_xla_fixtures.py). Tính bằng phân số Fraction để không sai số làm tròn.
"""

from __future__ import annotations

import math
from fractions import Fraction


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


def f(x: Fraction) -> str:
    return f"{float(x):.4f}"


# === SNIPPET: encode | Mã chuỗi 'cab' ===
P = {"a": Fraction(1, 2), "b": Fraction(3, 10), "c": Fraction(1, 5)}
steps = arithmetic("cab", P)
for ch, lo, hi in steps:
    print(f"sau '{ch}': [{f(lo)}, {f(hi)})  rộng {f(hi - lo)}")
lo, hi = steps[-1][1], steps[-1][2]
info = -math.log2(hi - lo)
print(f"lượng thông tin: {info:.3f} bit")


# === SNIPPET: bits | Chọn một số nhị phân trong khoảng ===
bits = binary_code(lo, hi)
m = int(bits, 2)
print(f"mã: {bits} ({len(bits)} bit)")
print(f"mọi số bắt đầu bằng 0.{bits}:")
print(f"  từ {float(Fraction(m, 2 ** len(bits)))} tới {float(Fraction(m + 1, 2 ** len(bits)))}")


# === SNIPPET: decode | Giải mã ===
value = Fraction(m, 2 ** len(bits))
print(f"nhận số {float(value)}")
for ch, lo2, hi2 in decode(value, P, 3):
    print(f"  nằm trong [{f(lo2)}, {f(hi2)}) -> '{ch}'")


# === SNIPPET: skew | Nguồn lệch: mã số học và Huffman ===
Q = {"x": Fraction(9, 10), "y": Fraction(1, 10)}
text = "x" * 9 + "y" + "x" * 10                           # 20 ký hiệu, một chữ y
st = arithmetic(text, Q)
a_bits = len(binary_code(st[-1][1], st[-1][2]))
info_q = -math.log2(st[-1][2] - st[-1][1])
print("chuỗi 20 ký hiệu, 19 x và 1 y")
print(f"  lượng thông tin {info_q:.2f} bit")
print(f"  mã số học {a_bits} bit, Huffman 20 bit")


# === SNIPPET: book | Ví dụ ở Hình 7.3 của giáo trình ===
B = {"a": Fraction(6, 10), "b": Fraction(3, 10), "c": Fraction(1, 10)}
for ch, lo3, hi3 in arithmetic("bca", B):
    print(f"sau '{ch}': [{float(lo3):g}, {float(hi3):g})")
print("0.875 giải ra:", "".join(s for s, _, _ in decode(Fraction(7, 8), B, 3)))


# === SNIPPET: check | Đáp án phần tự kiểm tra ===
R = {"a": Fraction(7, 10), "b": Fraction(3, 10)}
st = arithmetic("ba", R)
print("câu 1:", ", ".join(f"[{float(lo4):g}, {float(hi4):g})" for _, lo4, hi4 in st))
print("câu 2:", "".join(s for s, _, _ in decode(Fraction(3, 4), R, 3)))
