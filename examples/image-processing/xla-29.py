"""XLA-29: Làm đầy lỗ trống và làm mượt biên (giáo trình mục 4.1.4-4.1.5, tr.110-112).

Cấu tử B1 (4.16) và B2 (4.17) của sách; B3 in giống hệt B2 (điểm lưu ý 15), bài này chọn
hình thoi bán kính 3. Ở biên ảnh lặp lại điểm gần nhất (tr.62), để ảnh không đổi chỉ vì hết ảnh.
Đếm vùng và lỗ theo lân cận 4.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
ihc = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "samples" / "ihc.png").convert("L")).astype(float)


def diamond(r: int) -> np.ndarray:
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return np.abs(x) + np.abs(y) <= r


def dilate_rep(A: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Mở rộng, ở biên lặp lại điểm gần nhất (tr.62). Với cấu tử đối xứng, bằng bỏ qua phần ngoài ảnh."""
    p = se.shape[0] // 2
    return ndimage.binary_dilation(np.pad(A, p, mode="edge"), structure=se)[p:-p, p:-p]


def erode_rep(A: np.ndarray, se: np.ndarray) -> np.ndarray:
    p = se.shape[0] // 2
    return ndimage.binary_erosion(np.pad(A, p, mode="edge"), structure=se)[p:-p, p:-p]


def close_pad(A: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Closing: mở rộng rồi xói mòn, mỗi bước xử lý biên riêng như OpenCV."""
    return erode_rep(dilate_rep(A, se), se)


def open_pad(A: np.ndarray, se: np.ndarray) -> np.ndarray:
    return dilate_rep(erode_rep(A, se), se)


def holes(B: np.ndarray) -> list[int]:
    """Kích thước các lỗ: vùng nền không chạm mép ảnh."""
    lab, n = ndimage.label(~B)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())) - {0}
    sizes = ndimage.sum(np.ones(B.shape), lab, index=np.arange(1, n + 1))
    return [int(s) for i, s in enumerate(sizes, 1) if i not in border]


def perimeter(B: np.ndarray) -> int:
    """Số điểm 1 có ít nhất một lân cận 4 bằng 0."""
    return int((B & ~ndimage.binary_erosion(B, structure=diamond(1), border_value=1)).sum())


def report(name: str, B: np.ndarray) -> None:
    hs = holes(B)
    small = sum(s <= 5 for s in hs)
    mid = sum(5 < s <= 30 for s in hs)
    big = sum(s > 30 for s in hs)
    print(f"{name}: {ndimage.label(B)[1]} vùng, {len(hs)} lỗ (nhỏ {small}, vừa {mid}, to {big}), chu vi {perimeter(B)}")


def show(B: np.ndarray) -> None:
    for row in B.astype(int).tolist():
        print("  " + " ".join(str(v) for v in row))


# === SNIPPET: se | Ba cấu tử (4.16)-(4.18) ===
SE = {"B1": diamond(1), "B2": diamond(2), "B3": diamond(3)}
for k, se in SE.items():
    print(f"{k}: {se.shape[0]} x {se.shape[1]}, {int(se.sum())} điểm")

# === SNIPPET: hand | Lỗ 3 x 3: B1 chưa đủ, B2 lấp kín ===
E = np.ones((7, 7), dtype=bool)  # một mảng vật, ở giữa có lỗ 3 x 3
E[2:5, 2:5] = False
for k in ("B1", "B2"):
    print(f"closing với {k}:")
    show(close_pad(E, SE[k]))

# === SNIPPET: measure | Ảnh nhị phân từ ảnh mô nhuộm ===
A = ihc < 160  # mô bắt màu đậm thành 1
print(f"ảnh {A.shape[0]} x {A.shape[1]}, {int(A.sum())} điểm 1")
report("ảnh nhị phân", A)

# === SNIPPET: closing | Closing với ba cấu tử ===
filled_all = ndimage.binary_fill_holes(A)
for k, se in SE.items():
    C = close_pad(A, se)
    added = C & ~A
    in_holes = int((added & filled_all).sum())
    print(f"closing {k}: thêm {int(added.sum())} điểm, {in_holes} trong lỗ, {int(added.sum()) - in_holes} ở ngoài lỗ")
    report(f"  closing {k}", C)

# === SNIPPET: fill | Lấp mọi lỗ bất kể kích thước ===
report("binary_fill_holes", filled_all)
print("lỗ to (trên 30 điểm) trước khi lấp:", sum(s > 30 for s in holes(A)))

# === SNIPPET: order | Thứ tự opening và closing ===
gland = (slice(180, 300), slice(140, 260))  # khung quanh tuyến tròn


def gland_stats(B: np.ndarray) -> str:
    lab, n = ndimage.label(B[gland])
    sizes = sorted(ndimage.sum(B[gland], lab, range(1, n + 1)).astype(int).tolist(), reverse=True)
    return f"mảnh lớn nhất {sizes[0]} điểm, {len(holes(B[gland]))} lỗ"


B3 = SE["B3"]
oc = close_pad(open_pad(A, B3), B3)
co = open_pad(close_pad(A, B3), B3)
report("opening rồi closing", oc)
report("closing rồi opening", co)
print("khung tuyến tròn, ảnh nhị phân:", gland_stats(A))
print("khung tuyến tròn, opening rồi closing:", gland_stats(oc))
print("khung tuyến tròn, closing rồi opening:", gland_stats(co))

# === SNIPPET: library | OpenCV ===
k2 = SE["B2"].astype(np.uint8)
cv_close = cv2.morphologyEx((A * 255).astype(np.uint8), cv2.MORPH_CLOSE, k2) > 0
print("cv2.morphologyEx(MORPH_CLOSE) khớp với closing lặp mép:", bool(np.array_equal(cv_close, close_pad(A, SE["B2"]))))
print("cấu tử chữ thập của OpenCV là B1:", bool(np.array_equal(cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)) > 0, SE["B1"])))

# === SNIPPET: exercise | Bài tự kiểm tra ===
X = np.ones((8, 8), dtype=bool)
X[1:3, 1:3] = False  # lỗ 2 x 2
X[3:7, 3:7] = False  # lỗ 4 x 4
print("ảnh X:")
show(X)
for k in ("B1", "B2"):
    print(f"closing X với {k}:")
    show(close_pad(X, SE[k]))
