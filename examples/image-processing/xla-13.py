"""XLA-13: Mã loạt dài và mã dự đoán (giáo trình mục 7.2.3-7.2.4, tr.214-218).

Ảnh camera.png (Lav Varshney, CC0) nằm ở public/images/xla. Entropy tính theo (7.7) trên các giá trị
sai số; sai số lấy phần dư cho 256 như bài Độ đo thông tin và chất lượng ảnh, nên luôn nằm trong 0..255.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def entropy(values) -> float:
    c = Counter(np.asarray(values).ravel().tolist())
    n = sum(c.values())
    return -sum(v / n * math.log2(v / n) for v in c.values())


def runs(row) -> list[tuple[int, int]]:
    """Các cặp (giá trị, độ dài loạt) của một hàng."""
    out: list[tuple[int, int]] = []
    for v in row:
        v = int(v)
        if out and out[-1][0] == v:
            out[-1] = (v, out[-1][1] + 1)
        else:
            out.append((v, 1))
    return out


def binary_lengths(row) -> list[int]:
    """Chỉ ghi độ dài, loạt đầu luôn là loạt 0 (dài 0 nếu hàng bắt đầu bằng 1)."""
    pairs = runs(row)
    lengths = [n for _, n in pairs]
    return [0] + lengths if pairs and pairs[0][0] == 1 else lengths


# === SNIPPET: rle | Mã loạt dài bằng tay ===
row = [0] * 7 + [1] * 5 + [0] * 2 + [1] * 10
print("hàng:", "".join(map(str, row)))
print("cặp (giá trị, độ dài):")
print(" ", runs(row))
print("chỉ ghi độ dài:", binary_lengths(row))
gray = [118, 121, 121, 125, 130, 128, 131, 140]
print("hàng xám:", *gray)
print("  thành", len(runs(gray)), "cặp, tức", 2 * len(runs(gray)), "số")


# === SNIPPET: binary | Ảnh nhị phân: loạt 0 và loạt 1 ===
cam = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L")).astype(int)
bw = (cam > 100).astype(int)                       # 1 là sáng, 0 là tối
zero_runs, one_runs = [], []
for r in bw:
    lengths = binary_lengths(r)
    zero_runs += lengths[0::2]
    one_runs += lengths[1::2]
n_runs = len(zero_runs) + len(one_runs)
h_all = entropy(zero_runs + one_runs)
h0, h1 = entropy(zero_runs), entropy(one_runs)
print(f"ảnh nhị phân {bw.size} điểm = {bw.size} bit")
print(f"{n_runs} loạt, trung bình {bw.size / n_runs:.1f} điểm")
print(f"  9 bit mỗi loạt: {9 * n_runs} bit")
print(f"  entropy chung: {h_all:.3f} bit/loạt")
print(f"    tổng {n_runs * h_all:.0f} bit")
print(f"  loạt 0: {h0:.3f}, loạt 1: {h1:.3f} bit/loạt")
print(f"    tổng {len(zero_runs) * h0 + len(one_runs) * h1:.0f} bit")


# === SNIPPET: grayimg | Mã loạt dài trên ảnh xám ===
pairs = sum(len(runs(r)) for r in cam)
print(f"ảnh camera: {cam.size} điểm, {8 * cam.size} bit")
print(f"  {pairs} cặp, 16 bit mỗi cặp: {16 * pairs} bit")


# === SNIPPET: zigzag | Cặp (số số 0 đứng trước, giá trị) ===
seq = [5, 0, 0, -3, 1, 0, 0, 0, 2] + [0] * 7
pairs_z, zeros = [], 0
for v in seq:
    if v == 0:
        zeros += 1
    else:
        pairs_z.append((zeros, v))
        zeros = 0
print("dãy:", *seq)
print("cặp:", pairs_z)
print("rồi báo hết khối")


# === SNIPPET: predict1 | Dự đoán bằng điểm bên trái ===
line = [100, 102, 103, 103, 105, 110, 111, 111]
err = [line[0]] + [line[n] - line[n - 1] for n in range(1, len(line))]
print(f"{'hàng:':8}" + "".join(f"{v:4d}" for v in line))
print(f"{'sai số:':8}" + "".join(f"{v:4d}" for v in err))
back = []
for n, e in enumerate(err):
    back.append(e + (back[n - 1] if n else 0))      # (7.12) với f^_n = f_(n-1)
print(f"{'giải mã:':8}" + "".join(f"{v:4d}" for v in back))


# === SNIPPET: camera | Dự đoán một chiều và hai chiều trên ảnh camera ===
def round_half(a: np.ndarray) -> np.ndarray:
    return (np.sign(a) * np.floor(np.abs(a) + 0.5)).astype(int)


def predict2d(img: np.ndarray, k: tuple[float, float, float, float]) -> np.ndarray:
    """X^ = k1 A + k2 B + k3 C + k4 D (Hình 7.7). Hàng đầu dự đoán bằng A, cột đầu bằng C,
    điểm đầu tiên bằng 0; ở cột cuối không có D nên lấy D = C."""
    p = np.zeros_like(img)
    p[0, 1:] = img[0, :-1]
    p[1:, 0] = img[:-1, 0]
    A, B, C = img[1:, :-1], img[:-1, :-1], img[:-1, 1:]
    D = np.concatenate([img[:-1, 2:], img[:-1, -1:]], axis=1)
    p[1:, 1:] = round_half(k[0] * A + k[1] * B + k[2] * C + k[3] * D)
    return p


e1 = cam.copy()
e1[:, 1:] = cam[:, 1:] - cam[:, :-1]               # một chiều, đầu mỗi hàng giữ nguyên

A, B, C = cam[1:, :-1], cam[:-1, :-1], cam[:-1, 1:]
D = np.concatenate([cam[:-1, 2:], cam[:-1, -1:]], axis=1)
X = np.stack([A, B, C, D], axis=-1).reshape(-1, 4).astype(float)
fit = np.linalg.lstsq(X, cam[1:, 1:].ravel().astype(float), rcond=None)[0]
k_fit = tuple(round(float(v), 2) for v in fit)

predictors = {
    "X^ = C": (0, 0, 1, 0),
    "X^ = (A + C)/2": (0.5, 0, 0.5, 0),
    "X^ = A + C - B": (1, -1, 1, 0),
    "k khớp nhất": k_fit,
}
print(f"{'':18}{'H':>5}  độ lệch")                 # độ lệch chuẩn, tính từ hàng 2 cột 2
print(f"{'ảnh gốc:':18}{entropy(cam):.3f}  {cam.std():5.1f}")
print(f"{'X^ = A (1 chiều):':18}{entropy(e1 % 256):.3f}  {e1[1:, 1:].std():5.1f}")
errors = {}
for name, k in predictors.items():
    errors[name] = cam - predict2d(cam, k)
    print(f"{name + ':':18}{entropy(errors[name] % 256):.3f}  {errors[name][1:, 1:].std():5.1f}")
print("k1..k4 =", ", ".join(f"{v:.2f}" for v in k_fit))


# === SNIPPET: decode | Bộ giải mã dự đoán đúng như bộ mã ===
def decode(e: np.ndarray, k) -> np.ndarray:
    """Giải mã theo thứ tự quét mành: mỗi điểm dự đoán từ các điểm đã khôi phục, rồi cộng sai số (7.12)."""
    h, w = e.shape
    f = np.zeros((h, w), dtype=int)
    for y in range(h):
        for x in range(w):
            if y == 0:
                p = f[0, x - 1] if x else 0
            elif x == 0:
                p = f[y - 1, 0]
            else:
                d = f[y - 1, x + 1] if x + 1 < w else f[y - 1, x]
                s = k[0] * f[y, x - 1] + k[1] * f[y - 1, x - 1] + k[2] * f[y - 1, x] + k[3] * d
                p = int(math.copysign(math.floor(abs(s) + 0.5), s))
            f[y, x] = e[y, x] + p
    return f


k_best = predictors["k khớp nhất"]
same = np.array_equal(decode(errors["k khớp nhất"], k_best), cam)
print("giải mã lại đúng ảnh gốc:", same)


# === SNIPPET: check | Đáp án phần tự kiểm tra ===
q1 = [1, 1, 1, 0, 0, 0, 0, 0, 1, 1]
print("câu 1:", binary_lengths(q1))
q2 = [90, 2, -1, 0, 4]
out = []
for n, e in enumerate(q2):
    out.append(e + (out[n - 1] if n else 0))
print("câu 2:", out)
patch = np.array([[50, 54, 60], [52, 57, 0]])
Bq, Cq, Aq = patch[0, 0], patch[0, 1], patch[1, 0]
print(f"câu 3: X^ = {Aq + Cq - Bq}, e = {patch[1, 1] - (Aq + Cq - Bq)}")
