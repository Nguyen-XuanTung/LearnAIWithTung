"""XLA-05: Hình thái học (giáo trình tr.68-74, tr.110-112, bài tập 3.3 tr.85).

Xói mòn (3.16), giãn nở (3.17), mở (3.18), đóng (3.19) trên ảnh nhị phân,
và xói mòn, giãn nở ảnh đa cấp xám bằng cửa sổ 3 x 3 phẳng (lấy min, max).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

SQUARE = np.ones((3, 3), dtype=bool)
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)  # B1 trong (4.16)

# Ảnh nhị phân 7 x 7: khối 4 x 4, một chỗ lồi ở hàng 3 và một chấm lẻ ở góc.
A = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=bool,
)

# Ảnh nhị phân 7 x 7: khối có một lỗ và một khe hẹp.
C = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=bool,
)

BT32 = np.array(
    [
        [1, 2, 1, 2, 1, 1],
        [1, 3, 3, 2, 3, 1],
        [1, 5, 6, 5, 5, 1],
        [2, 5, 7, 7, 4, 2],
        [1, 3, 3, 2, 3, 1],
        [1, 2, 1, 1, 1, 2],
    ]
)


def show(m: np.ndarray) -> None:
    for row in m.astype(int):
        print("  " + " ".join(str(v) for v in row))


# === SNIPPET: binary | Xói mòn, giãn nở, mở, đóng ảnh nhị phân (ngoài ảnh coi là 0) ===
def erode(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ndimage.binary_erosion(a, structure=b, border_value=0)


def dilate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ndimage.binary_dilation(a, structure=b, border_value=0)


def opening(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return dilate(erode(a, b), b)


def closing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return erode(dilate(a, b), b)


# === SNIPPET: gray | Bài 3.3: xói mòn và giãn nở ảnh xám với cửa sổ 3 x 3 ===
def gray_erode(f: np.ndarray) -> np.ndarray:
    return ndimage.grey_erosion(f, size=(3, 3), mode="nearest")


def gray_dilate(f: np.ndarray) -> np.ndarray:
    return ndimage.grey_dilation(f, size=(3, 3), mode="nearest")


def main() -> None:
    print("=== 1. Ảnh A và cấu tử vuông 3 x 3 ===")
    show(A)
    print("Xói mòn A:")
    show(erode(A, SQUARE))
    print("Giãn nở A:")
    show(dilate(A, SQUARE))
    print("Mở A:")
    show(opening(A, SQUARE))
    print(f"Số điểm 1: A = {A.sum()}, xói mòn = {erode(A, SQUARE).sum()}, mở = {opening(A, SQUARE).sum()}")
    print("Mở A với cấu tử chữ thập B1:")
    show(opening(A, CROSS))

    print("=== 2. Ảnh C: lỗ và khe hẹp ===")
    print("Đóng C:")
    show(closing(C, SQUARE))
    print("Đóng C với cấu tử chữ thập B1:")
    show(closing(C, CROSS))

    print("=== 3. Tính chất ===")
    o = opening(A, SQUARE)
    c = closing(C, SQUARE)
    print(f"Mở hai lần = mở một lần: {np.array_equal(opening(o, SQUARE), o)}")
    print(f"Đóng hai lần = đóng một lần: {np.array_equal(closing(c, SQUARE), c)}")
    print(f"Mở nằm trong A: {not np.any(o & ~A)}; C nằm trong đóng: {not np.any(C & ~c)}")

    print(f"Bài 2, mở A bằng vuông 5 x 5 còn {opening(A, np.ones((5, 5), dtype=bool)).sum()} điểm 1")

    print("=== 4. Bài 3.3, biên sao chép ===")
    print("Xói mòn (min 3 x 3):")
    print(gray_erode(BT32))
    print("Giãn nở (max 3 x 3):")
    print(gray_dilate(BT32))
    zero_e = ndimage.grey_erosion(BT32, size=(3, 3), mode="constant", cval=0)
    zero_d = ndimage.grey_dilation(BT32, size=(3, 3), mode="constant", cval=0)
    print(f"Biên chèn 0: viền xói mòn toàn 0: {not zero_e[[0, -1], :].any() and not zero_e[:, [0, -1]].any()}, "
          f"giãn nở không đổi: {np.array_equal(zero_d, gray_dilate(BT32))}")


if __name__ == "__main__":
    main()
