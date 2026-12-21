"""XLA-07: Khôi phục ảnh khi chỉ có nhiễu (giáo trình mục 4.2.3.1-4.2.3.2, tr.123-132).

Các bộ lọc trung bình (4.39)-(4.42) và các bộ lọc thống kê thứ tự (4.43)-(4.47), trên vài cửa sổ
3 x 3 tính tay rồi trên ảnh camera. Ảnh camera được đưa về khoảng 50..230 để nhiễu xung (0, 255)
luôn là giá trị lạ, giống ảnh X quang mạch điện của sách. Biên ảnh lặp lại điểm gần nhất (tr.62).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
camera = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L")).astype(float)
f = 50 + camera * 180 / 255  # ảnh sạch, mức xám 50..230

SALT = np.array([[20, 22, 19], [21, 255, 20], [18, 23, 21]], dtype=float)
PEPPER = np.array([[120, 118, 0], [121, 119, 122], [0, 120, 117]], dtype=float)


# ---- bộ lọc trên một mảng giá trị (trục cuối là các điểm trong cửa sổ) ----
def arithmetic(v: np.ndarray) -> np.ndarray:  # (4.39)
    return v.mean(axis=-1)


def geometric(v: np.ndarray) -> np.ndarray:  # (4.40); có một điểm 0 thì kết quả là 0
    with np.errstate(divide="ignore"):
        return np.exp(np.log(v).mean(axis=-1))


def harmonic(v: np.ndarray) -> np.ndarray:  # (4.41); có một điểm 0 thì kết quả là 0
    with np.errstate(divide="ignore"):
        return v.shape[-1] / (1.0 / v).sum(axis=-1)


def contraharmonic(v: np.ndarray, Q: float) -> np.ndarray:  # (4.42)
    """Với Q < 0, một điểm 0 kéo kết quả về 0 (giới hạn khi g tiến về 0); cửa sổ toàn 0 cho 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        num, den = (v ** (Q + 1)).sum(axis=-1), (v**Q).sum(axis=-1)
        out = np.where(den > 0, num / den, 0.0)
    if Q < 0:
        out = np.where((v == 0).any(axis=-1), 0.0, out)
    return np.nan_to_num(out)


def median(v: np.ndarray) -> np.ndarray:  # (4.43)
    return np.median(v, axis=-1)


def midpoint(v: np.ndarray) -> np.ndarray:  # (4.46)
    return (v.max(axis=-1) + v.min(axis=-1)) / 2


def alpha_trimmed(v: np.ndarray, d: int) -> np.ndarray:  # (4.47): bỏ d/2 giá trị mỗi đầu, d chẵn
    s = np.sort(v, axis=-1)
    return s[..., d // 2 : v.shape[-1] - d // 2].mean(axis=-1)


def window(img: np.ndarray, n: int, fn) -> np.ndarray:
    p = n // 2
    v = sliding_window_view(np.pad(img, p, mode="edge"), (n, n))
    return fn(v.reshape(*img.shape, n * n))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a - b) ** 2).mean()))


def impulse(img: np.ndarray, Pa: float, Pb: float, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(img.shape)
    g = img.copy()
    g[u < Pa] = 0
    g[(u >= Pa) & (u < Pa + Pb)] = 255
    return g


# === SNIPPET: salt | Một hạt muối: bốn kiểu trung bình ===
w = SALT.ravel()
print(f"số học (4.39): {w.sum():.0f}/9 = {arithmetic(w):.2f}")
print(f"hình học (4.40): {geometric(w):.2f}")
print(f"điều hòa (4.41): {harmonic(w):.2f}")
for Q in (1.5, -1.5):
    print(f"điều hòa nghịch Q = {Q:+}: {contraharmonic(w, Q):.2f}")

# === SNIPPET: pepper | Hai hạt tiêu ===
w = PEPPER.ravel()
print("xếp thứ tự:", np.sort(w).astype(int).tolist())
print(f"số học: {arithmetic(w):.2f}, trung vị: {median(w):.0f}, cực đại: {w.max():.0f}")
print(f"hình học: {geometric(w):.2f}, điều hòa: {harmonic(w):.2f}")
print(f"điều hòa nghịch Q = +1: {contraharmonic(w, 1):.2f}, Q = -1: {contraharmonic(w, -1):.2f}")

# === SNIPPET: order | Bộ lọc thống kê thứ tự trên vùng có hạt muối ===
w = SALT.ravel()
print("xếp thứ tự:", np.sort(w).astype(int).tolist())
print(f"trung vị {median(w):.0f}, cực đại {w.max():.0f}, cực tiểu {w.min():.0f}, điểm giữa {midpoint(w):.1f}")
for d in (2, 4, 8):
    print(f"alpha thu gọn d = {d}: {alpha_trimmed(w, d):.2f}")

# === SNIPPET: lines | Nét tối và nét sáng mảnh: số học và hình học ===
dark_line = np.array([200, 60, 200], dtype=float)  # một hàng của cửa sổ 3 x 3 đặt giữa nét tối rộng 1 điểm
bright_line = np.array([60, 200, 60], dtype=float)
for name, row, bg in (("nét tối 60 trên nền 200", dark_line, 200), ("nét sáng 200 trên nền 60", bright_line, 60)):
    v = np.tile(row, 3)  # ba hàng giống nhau
    a, g = arithmetic(v), geometric(v)
    print(f"{name}: số học {a:.1f} (tương phản {abs(bg - a):.1f}), hình học {g:.1f} (tương phản {abs(bg - g):.1f})")

# === SNIPPET: gauss | Nhiễu Gaussian: số học và hình học 3 x 3 ===
rng = np.random.default_rng(7)
g_gauss = np.clip(f + rng.normal(0, 15, f.shape), 0, 255)
print(f"điểm bằng 0 sau khi thêm nhiễu: {int((g_gauss == 0).sum())}")
print(f"RMSE ảnh nhiễu: {rmse(g_gauss, f):.2f}")
A3 = window(g_gauss, 3, arithmetic)
G3 = window(g_gauss, 3, geometric)
print(f"số học 3 x 3: {rmse(A3, f):.2f}, hình học 3 x 3: {rmse(G3, f):.2f}")
print(f"trung bình cả ảnh: sạch {f.mean():.2f}, số học {A3.mean():.2f}, hình học {G3.mean():.2f}")

# === SNIPPET: contra | Điều hòa nghịch: đúng dấu và sai dấu ===
rng = np.random.default_rng(8)
g_pepper = impulse(f, 0.1, 0, rng)
g_salt = impulse(f, 0, 0.1, rng)
cases = [("tiêu", g_pepper, 1.5), ("tiêu", g_pepper, -1.5), ("muối", g_salt, -1.5), ("muối", g_salt, 1.5)]
print(f"RMSE ảnh nhiễu tiêu {rmse(g_pepper, f):.2f}, nhiễu muối {rmse(g_salt, f):.2f}")
for name, g, Q in cases:
    out = window(g, 3, lambda v, Q=Q: contraharmonic(v, Q))
    print(f"nhiễu {name}, Q = {Q:+}: RMSE {rmse(out, f):.2f}")

# === SNIPPET: repeat | Trung vị lặp ba lần ===
rng = np.random.default_rng(9)
g_sp = impulse(f, 0.1, 0.1, rng)
out = g_sp
print(f"nhiễu muối tiêu Pa = Pb = 0,1: còn {int(np.isin(out, (0, 255)).sum())} điểm 0 hoặc 255, RMSE {rmse(out, f):.2f}")
for k in range(1, 4):
    out = window(out, 3, median)
    print(f"trung vị 3 x 3 lần {k}: còn {int(np.isin(out, (0, 255)).sum())} điểm 0 hoặc 255, RMSE {rmse(out, f):.2f}")

# === SNIPPET: maxmin | Cực đại cho tiêu, cực tiểu cho muối ===
mx = window(g_pepper, 3, lambda v: v.max(axis=-1))
mn = window(g_salt, 3, lambda v: v.min(axis=-1))
print(f"cực đại trên ảnh nhiễu tiêu: RMSE {rmse(mx, f):.2f}, trung bình {mx.mean():.2f} (sạch {f.mean():.2f})")
print(f"cực tiểu trên ảnh nhiễu muối: RMSE {rmse(mn, f):.2f}, trung bình {mn.mean():.2f}")

# === SNIPPET: compare | So sánh như Hình 4.35: nhiễu uniform cộng nhiễu xung, cửa sổ 5 x 5 ===
rng = np.random.default_rng(10)
g_u = np.clip(f + rng.uniform(-30, 30, f.shape), 0, 255)
g_mix = impulse(g_u, 0.1, 0.1, rng)
print(f"RMSE: chỉ uniform {rmse(g_u, f):.2f}, thêm xung {rmse(g_mix, f):.2f}")
filters = {
    "số học": arithmetic,
    "hình học": geometric,
    "trung vị": median,
    "alpha thu gọn d = 6": lambda v: alpha_trimmed(v, 6),
    "alpha thu gọn d = 14": lambda v: alpha_trimmed(v, 14),
    "điểm giữa": midpoint,
}
results = {name: window(g_mix, 5, fn) for name, fn in filters.items()}
for name, out in results.items():
    print(f"{name}, 5 x 5: RMSE {rmse(out, f):.2f}")
print("alpha thu gọn d = 24 trùng trung vị:", bool(np.allclose(window(g_mix, 5, lambda v: alpha_trimmed(v, 24)), results["trung vị"])))

# === SNIPPET: midpoint | Điểm giữa: tốt trên vùng phẳng, kém ở biên ===
rng = np.random.default_rng(11)
flat = np.full((256, 256), 128.0)
g_flat = flat + rng.uniform(-30, 30, flat.shape)
for name, fn in (("số học", arithmetic), ("trung vị", median), ("điểm giữa", midpoint)):
    print(f"{name} 5 x 5: ảnh phẳng {rmse(window(g_flat, 5, fn), flat):.2f}, ảnh camera {rmse(window(g_u, 5, fn), f):.2f}")

# === SNIPPET: exercise | Bài tự kiểm tra ===
W = np.array([30, 32, 255, 31, 29, 30, 28, 33, 31], dtype=float)
print(f"câu 1: số học {arithmetic(W):.2f}, trung vị {median(W):.0f}, điều hòa {harmonic(W):.2f}, alpha d = 2: {alpha_trimmed(W, 2):.2f}")
v = np.tile(np.array([220, 40, 220], dtype=float), 3)
print(f"câu 2: số học {arithmetic(v):.2f}, hình học {geometric(v):.2f}")
