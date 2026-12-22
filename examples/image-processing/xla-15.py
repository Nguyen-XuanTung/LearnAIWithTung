"""XLA-15: Xử lý ảnh là gì (giáo trình mục 1.1-1.4, tr.17-24).

Ba mức xử lý của mục 1.1 (tr.18) đi qua hai lần: trên một ảnh 6 x 6 tính tay được, rồi trên ảnh đồng xu
(Brooklyn Museum, không có hạn chế bản quyền đã biết): mức thấp làm sạch ảnh, mức trung tách vùng, mức cao
trả lời câu hỏi "có bao nhiêu đồng xu".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]


def show(m: np.ndarray) -> None:
    for row in m:
        print("  " + " ".join(f"{int(v):3d}" for v in row))


def otsu(img: np.ndarray) -> int:
    """Ngưỡng A của bài Phân vùng ảnh: nhóm tối 0..A, nhóm sáng A+1..255, độ lệch nội nhóm nhỏ nhất."""
    p = np.bincount(img.astype(np.uint8).ravel(), minlength=256) / img.size
    i = np.arange(256)
    best, best_a = np.inf, 0
    for a in range(255):
        po, pb = p[:a + 1].sum(), p[a + 1:].sum()
        if po == 0 or pb == 0:
            continue
        mo, mb = (i[:a + 1] * p[:a + 1]).sum() / po, (i[a + 1:] * p[a + 1:]).sum() / pb
        w = ((i[:a + 1] - mo) ** 2 * p[:a + 1]).sum() + ((i[a + 1:] - mb) ** 2 * p[a + 1:]).sum()
        if w < best - 1e-12:
            best, best_a = w, a
    return best_a


# === SNIPPET: tiny | Ba mức trên một ảnh 6 x 6 ===
tiny = np.array([
    [10, 10, 10, 10, 10, 10],
    [10, 10, 80, 80, 10, 10],
    [10, 80, 80, 80, 80, 10],
    [10, 80, 80, 80, 80, 10],
    [10, 10, 80, 80, 10, 95],
    [10, 10, 10, 10, 10, 10],
])
clean = ndimage.median_filter(tiny, size=3, mode="nearest")      # mức thấp: ảnh vào, ảnh ra
print("mức thấp, lọc trung vị 3 x 3:")
show(clean)
mask = clean > 45                                                # mức trung: ảnh vào, vùng ra
labels, n = ndimage.label(mask)
rows, cols = np.nonzero(mask)
print(f"mức trung: {n} vùng, {mask.sum()} điểm,")
print(f"  hàng {rows.min()}..{rows.max()}, cột {cols.min()}..{cols.max()}")
print(f"mức cao: có {n} vật" + (", đủ lớn" if mask.sum() >= 8 else ", quá nhỏ"))


# === SNIPPET: coins | Đếm đồng xu, cách thứ nhất ===
coins = np.asarray(Image.open(ROOT / "public/images/xla/coins.png").convert("L")).astype(float)
smooth = ndimage.median_filter(coins, size=5)                    # mức thấp: bớt nhiễu


def regions(img: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Mức trung: tách ngưỡng, mở 3 x 3 để bỏ đốm lẻ, lấp lỗ bên trong, rồi đánh số các vùng."""
    b = ndimage.binary_fill_holes(ndimage.binary_opening(img > t, np.ones((3, 3))))
    lab, n = ndimage.label(b)
    return lab, ndimage.sum(b, lab, range(1, n + 1))


def touches_border(lab: np.ndarray) -> list[bool]:
    H, W = lab.shape
    return [sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W
            for sl in ndimage.find_objects(lab)]


T1 = otsu(smooth)
lab1, sizes1 = regions(smooth, T1)
big = int(np.argmax(sizes1))
print(f"ảnh {coins.shape[1]} x {coins.shape[0]}, ngưỡng Otsu {T1}")
print(f"số vùng: {len(sizes1)}")
print(f"lớn nhất: {int(sizes1[big])} điểm, chạm mép: {touches_border(lab1)[big]}")
print(f"nhỏ nhất: {int(sizes1.min())} điểm")
print(f"bỏ vùng chạm mép: còn {len(sizes1) - sum(touches_border(lab1))} vùng")


# === SNIPPET: coins2 | Cách thứ hai: trừ nền trước khi tách ngưỡng ===
background = ndimage.grey_opening(smooth, size=(61, 61))         # mức thấp: ước lượng nền
flat = smooth - background                                        # ảnh đã trừ nền
T2 = otsu(np.clip(flat, 0, 255))
lab2, sizes2 = regions(flat, T2)
keep = sizes2 >= 200                                              # mức cao: đồng xu không nhỏ hơn 200 điểm
print(f"ngưỡng Otsu sau khi trừ nền: {T2}")
print(f"số vùng: {len(sizes2)}, nhỏ nhất {int(sizes2.min())} điểm")
print(f"giữ vùng từ 200 điểm: {keep.sum()} đồng xu")
print(f"  diện tích {int(sizes2[keep].min())}..{int(sizes2[keep].max())} điểm")
for t in (T2 - 10, T2 + 10):
    print(f"ngưỡng {t}: {int((regions(flat, t)[1] >= 200).sum())} đồng xu")
coin_labels = np.where(np.isin(lab2, np.nonzero(keep)[0] + 1), lab2, 0)
