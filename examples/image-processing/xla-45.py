"""XLA-45: Mã Huffman (giáo trình mục 7.2.1, tr.210-212).

Hai hàm entropy và huffman giữ nguyên như bản dùng để sinh số liệu kiểm thử cho hình tương tác
(scripts/gen_xla_fixtures.py), nên cách gán bit khi hòa là cố định.
"""

from __future__ import annotations

import math
from collections import Counter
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


def merges(counts: dict[str, float]) -> list[tuple[str, float, str, float]]:
    """Các lần ghép theo đúng thứ tự của huffman(): (nhóm nhận 1, trọng số, nhóm nhận 0, trọng số)."""
    order = sorted(counts, key=lambda s: -counts[s])
    nodes = [(counts[s], i, "".join([s])) for i, s in enumerate(order)]
    out, next_id = [], len(nodes)
    while len(nodes) > 1:
        nodes.sort(key=lambda n: (n[0], -n[1]))
        (w1, _, s1), (w2, _, s2) = nodes[0], nodes[1]
        out.append((s1, w1, s2, w2))
        nodes = nodes[2:] + [(w1 + w2, next_id, s1 + s2)]
        next_id += 1
    return out


def lavg(counts: dict, codes: dict) -> float:
    n = sum(counts.values())
    return sum(counts[s] * len(codes[s]) for s in counts) / n


# === SNIPPET: build | Dựng cây Huffman cho năm ký hiệu ===
C = {"a": 35, "b": 25, "c": 20, "d": 12, "e": 8}            # số lần xuất hiện trên 100
for k, (s1, w1, s2, w2) in enumerate(merges(C), 1):
    print(f"bước {k}: {s1} ({w1}) + {s2} ({w2}) = {w1 + w2}")
codes = huffman(C)
for s in C:
    print(f"  {s}: P = {C[s] / 100:.2f}  mã {codes[s]}")
print(f"L_avg = {lavg(C, codes):.2f} bit")
print(f"H = {entropy([v / 100 for v in C.values()]):.4f} bit")


# === SNIPPET: decode | Giải mã không cần dấu phân cách ===
msg = "badce"
bits = "".join(codes[s] for s in msg)
print(f"mã '{msg}': {bits}")
inverse = {v: k for k, v in codes.items()}
out, buf = [], ""
for bit in bits:
    buf += bit
    if buf in inverse:
        out.append(f"{buf}->{inverse[buf]}")
        buf = ""
print("đọc lần lượt:", " ".join(out))
prefix = any(a != b and b.startswith(a) for a in codes.values() for b in codes.values())
print("có mã nào là phần đầu của mã khác:", prefix)


# === SNIPPET: camera | Huffman trên ảnh camera ===
cam = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L"))
diff = np.concatenate([cam[:, :1].astype(int), cam[:, 1:].astype(int) - cam[:, :-1].astype(int)], axis=1)
for name, img in (("ảnh gốc", cam.astype(int)), ("ảnh hiệu", diff % 256)):   # hiệu lấy theo modulo 256
    cnt = dict(Counter(img.ravel().tolist()))
    code = huffman({str(k): v for k, v in cnt.items()})
    la = lavg({str(k): v for k, v in cnt.items()}, code)
    h = entropy([v / img.size for v in cnt.values()])
    longest = max(len(c) for c in code.values())
    print(f"{name}: {len(cnt)} giá trị, H = {h:.3f}")
    print(f"  Huffman L_avg = {la:.3f} bit, mã dài nhất {longest} bit")


# === SNIPPET: weak | Điểm yếu: mỗi ký hiệu ít nhất một bit ===
two = {"x": 9, "y": 1}
c2 = huffman(two)
print(f"P = 0,9 và 0,1: H = {entropy([0.9, 0.1]):.3f} bit, Huffman {lavg(two, c2):.0f} bit")
pairs = {a + b: two[a] * two[b] for a in two for b in two}
cp = huffman(pairs)
print(f"mã theo cặp: {lavg(pairs, cp) / 2:.3f} bit mỗi ký hiệu")


# === SNIPPET: book | Ví dụ 7.1 của giáo trình ===
ex71 = huffman({"a": 12, "b": 2, "c": 1, "d": 1})
print("ví dụ 7.1:", ", ".join(f"{s} -> {ex71[s]}" for s in "abcd"))


# === SNIPPET: check | Đáp án phần tự kiểm tra ===
Q = {"p": 40, "q": 30, "r": 15, "s": 10, "t": 5}
cq = huffman(Q)
print("câu 1:", " ".join(f"{s}:{cq[s]}" for s in Q))
print(f"  L_avg = {lavg(Q, cq):.2f}, H = {entropy([v / 100 for v in Q.values()]):.3f}")
