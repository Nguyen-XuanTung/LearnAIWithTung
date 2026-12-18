"""XLA-07: Lọc nhiễu trong miền không gian (giáo trình tr.88-129, bài tập 4.1-4.3).

Trung bình số học, hình học, điều hòa, điều hòa nghịch (4.39)-(4.42), trung vị, cực đại,
điểm giữa (4.46) và trung bình alpha thu gọn (4.47) trên các vùng 3 x 3 của bài giảng.
"""

from __future__ import annotations

import numpy as np

SALT = np.array([[20, 22, 19], [21, 255, 20], [18, 23, 21]], dtype=float)
PEPPER = np.array([[120, 118, 0], [121, 119, 122], [0, 120, 117]], dtype=float)


def contraharmonic(g: np.ndarray, q: float) -> float:
    """(4.42). Điểm 0 với Q âm cho phép chia cho 0, nên chỉ lấy các điểm dương."""
    g = g[g > 0] if q < 0 else g
    den = (g ** q).sum()
    return 0.0 if den == 0 else float((g ** (q + 1)).sum() / den)


def alpha_trimmed(g: np.ndarray, d: int) -> float:
    v = np.sort(g.ravel())
    return float(v[d // 2: v.size - d // 2].mean())


# === SNIPPET: salt | Một hạt muối giữa nền xám ===
print("=== 1. Vùng 3 x 3 có hạt muối 255 ===")
print(f"trung bình số học: {SALT.sum():.0f}/9 = {SALT.mean():.2f}")
print("xếp thứ tự:", np.sort(SALT.ravel()).astype(int).tolist(), " trung vị =", int(np.median(SALT)))
print(f"điều hòa nghịch Q = -1,5: {contraharmonic(SALT, -1.5):.2f}")
print(f"điều hòa nghịch Q = 1,5: {contraharmonic(SALT, 1.5):.2f}")
print(f"điểm giữa (4.46): {(SALT.max() + SALT.min()) / 2:.1f}")
print(f"alpha thu gọn d = 2: {alpha_trimmed(SALT, 2):.2f},  d = 4: {alpha_trimmed(SALT, 4):.2f},  d = 8: {alpha_trimmed(SALT, 8):.2f}")


# === SNIPPET: stripes | Bài tập 4.1-4.3: sọc trắng rộng 7 cách nhau 15 ===
period = np.array([255] * 7 + [0] * 15, dtype=float)
print("\n=== 2. Một hàng ở giữa sọc, lặp lại: 7 cột trắng rồi 15 cột đen ===")


def slide(values: np.ndarray, k: int, fn) -> np.ndarray:
    """Cửa sổ trượt trên một chu kỳ, coi hàng lặp lại tuần hoàn như các sọc kế tiếp."""
    pad = k // 2
    v = np.pad(values, pad, mode="wrap")
    return np.array([fn(v[i:i + k]) for i in range(values.size)])


def describe(out: np.ndarray) -> str:
    white = int(np.isclose(out, 255).sum())
    black = int(np.isclose(out, 0).sum())
    return f"cột bằng 255: {white}, cột bằng 0: {black}, cột khác 0: {out.size - black}"


for k in (3, 7, 9):
    out = slide(period, k, np.mean)
    print(f"trung bình {k} x {k}: {describe(out)}, cột giữa sọc: {out[3]:.2f}")
print("hình học 3 x 3:", describe(slide(period, 3, lambda w: float(np.prod(w) ** (1 / w.size)))))
print("điều hòa 3 x 3:", describe(slide(period, 3, lambda w: 0.0 if (w == 0).any() else w.size / (1 / w).sum())))
print("điều hòa nghịch Q = 1:", describe(slide(period, 3, lambda w: contraharmonic(w, 1))))
print("điều hòa nghịch Q = -1:", describe(slide(period, 3, lambda w: contraharmonic(w, -1) if (w > 0).all() else 0.0)))


# === SNIPPET: pepper | Bài 4: hai hạt tiêu ===
print("\n=== 3. Bài 4: vùng có hai hạt tiêu ===")
print(f"trung bình số học: {PEPPER.sum():.0f}/9 = {PEPPER.mean():.2f}; bảy số còn lại: {PEPPER[PEPPER > 0].mean():.2f}")
print("trung vị:", int(np.median(PEPPER)), " cực đại:", int(PEPPER.max()))
print(f"điều hòa nghịch Q = 1: {(PEPPER ** 2).sum():.0f}/{PEPPER.sum():.0f} = {contraharmonic(PEPPER, 1):.2f}")
