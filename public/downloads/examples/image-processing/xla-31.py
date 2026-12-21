"""XLA-31: Lọc thích nghi và nhiễu tuần hoàn (giáo trình mục 4.2.3.3-4.2.3.4, tr.132-140).

Bộ lọc giảm nhiễu thích nghi địa phương (4.48, tr.133), bộ lọc trung vị thích nghi (tr.134-136),
bộ lọc chặn dải (4.48)-(4.50) và bộ lọc dải hẹp (4.51)-(4.55) trong miền tần số.
Nhiễu tuần hoàn giống hệt mô phỏng freq-filter: 40 cos(2π(36x + 48y)/256), x là hàng, y là cột.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
camera = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L")).astype(float)
f = 50 + camera * 180 / 255  # ảnh sạch, mức 50..230, như bài Khôi phục ảnh khi chỉ có nhiễu


def windows(img: np.ndarray, n: int) -> np.ndarray:
    p = n // 2
    return sliding_window_view(np.pad(img, p, mode="edge"), (n, n)).reshape(*img.shape, n * n)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a - b) ** 2).mean()))


def local_adaptive(g: np.ndarray, n: int, var_noise: float) -> np.ndarray:
    """(4.48): f̂ = g - (σ_η² / σ_L²)(g - m_L), tỉ số kẹp về 1 khi σ_η² > σ_L²."""
    v = windows(g, n)
    m, var = v.mean(axis=-1), v.var(axis=-1)
    ratio = np.ones_like(var)
    np.divide(var_noise, var, out=ratio, where=var > var_noise)
    return g - ratio * (g - m)


def adaptive_median(g: np.ndarray, s_max: int) -> np.ndarray:
    """Hai trạng thái A, B của tr.135. Hết cỡ cửa sổ mà vẫn chưa sang B thì trả về z_xy như sách."""
    out = g.copy()
    done = np.zeros(g.shape, dtype=bool)
    for n in range(3, s_max + 1, 2):
        v = windows(g, n)
        zmin, zmed, zmax = v.min(axis=-1), np.median(v, axis=-1), v.max(axis=-1)
        to_b = ~done & (zmed - zmin > 0) & (zmed - zmax < 0)  # A1 > 0 và A2 < 0
        keep = to_b & (g - zmin > 0) & (g - zmax < 0)  # B1 > 0 và B2 < 0
        out[to_b & ~keep] = zmed[to_b & ~keep]
        done |= to_b
    return out  # điểm chưa xong giữ nguyên z_xy


def impulse(img: np.ndarray, Pa: float, Pb: float, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(img.shape)
    g = img.copy()
    g[u < Pa] = 0
    g[(u >= Pa) & (u < Pa + Pb)] = 255
    return g


def centred_distance(M: int, N: int, u0: float = 0, v0: float = 0) -> np.ndarray:
    u, v = np.mgrid[0:M, 0:N]
    return np.hypot(u - M / 2 - u0, v - N / 2 - v0)


def apply_H(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    F = np.fft.fftshift(np.fft.fft2(img))
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))


# === SNIPPET: local_hand | Bộ lọc thích nghi địa phương, làm tay ===
var_noise = 100.0  # σ_η² đã biết
for name, w in (
    ("vùng phẳng", [104, 96, 110, 92, 115, 99, 101, 95, 106]),
    ("vắt qua biên", [40, 45, 200, 38, 52, 205, 44, 41, 198]),
):
    w = np.array(w, dtype=float)
    m, var = w.mean(), w.var()
    ratio = min(var_noise / var, 1.0)
    z = w[4]
    print(f"{name}: g = {z:.0f}, m_L = {m:.2f}, σ_L² = {var:.2f}, tỉ số = {ratio:.4f}, f̂ = {z - ratio * (z - m):.2f}")

# === SNIPPET: local | Trên ảnh: thích nghi so với trung bình 7 x 7 ===
rng = np.random.default_rng(31)
sigma = 20.0
g = np.clip(f + rng.normal(0, sigma, f.shape), 0, 255)
v7 = windows(g, 7)
arith = v7.mean(axis=-1)
with np.errstate(divide="ignore"):
    geo = np.exp(np.log(v7).mean(axis=-1))
adapt = local_adaptive(g, 7, sigma**2)
detail = windows(f, 3).std(axis=-1)  # độ lệch chuẩn 3 x 3 của ảnh sạch
edge, flat = detail > 12, detail < 3
print(f"điểm biên {int(edge.sum())}, điểm phẳng {int(flat.sum())}, điểm bằng 0 trong ảnh nhiễu {int((g == 0).sum())}")
for name, out in (("ảnh nhiễu", g), ("số học 7 x 7", arith), ("hình học 7 x 7", geo), ("thích nghi 7 x 7", adapt)):
    print(f"{name}: RMSE {rmse(out, f):.2f}, ở biên {rmse(out[edge], f[edge]):.2f}, ở vùng phẳng {rmse(out[flat], f[flat]):.2f}")

# === SNIPPET: local_var | Đoán sai phương sai nhiễu ===
for k in (0.25, 0.5, 1, 2, 4):
    out = local_adaptive(g, 7, k * sigma**2)
    print(f"σ_η² = {k:g} x 400: RMSE {rmse(out, f):.2f}")

# === SNIPPET: amed_trace | Trung vị thích nghi tại một điểm ===
P = np.array(
    [
        [90, 0, 255, 92, 0, 94, 91],
        [255, 93, 0, 255, 95, 0, 92],
        [91, 255, 0, 255, 0, 96, 255],
        [0, 94, 255, 255, 0, 93, 90],
        [92, 0, 255, 0, 255, 95, 0],
        [93, 255, 91, 0, 94, 255, 92],
        [90, 92, 0, 93, 255, 91, 94],
    ],
    dtype=float,
)
zxy = P[3, 3]
for n in (3, 5, 7):
    r = n // 2
    win = P[3 - r : 3 + r + 1, 3 - r : 3 + r + 1].ravel()
    zmin, zmed, zmax = win.min(), np.median(win), win.max()
    A1, A2 = zmed - zmin, zmed - zmax
    print(f"{n} x {n}: z_min = {zmin:.0f}, z_med = {zmed:.0f}, z_max = {zmax:.0f}, A1 = {A1:.0f}, A2 = {A2:.0f}")
    if A1 > 0 and A2 < 0:
        B1, B2 = zxy - zmin, zxy - zmax
        print(f"  trạng thái B: z_xy = {zxy:.0f}, B1 = {B1:.0f}, B2 = {B2:.0f} -> trả về {zxy if B1 > 0 and B2 < 0 else zmed:.0f}")
        break
print("hàm adaptive_median cho:", adaptive_median(P, 7)[3, 3])

# === SNIPPET: amed | Trên ảnh: trung vị 7 x 7 và trung vị thích nghi, Pa = Pb = 0,25 ===
rng = np.random.default_rng(32)
g_sp = impulse(f, 0.25, 0.25, rng)
med7 = np.median(windows(g_sp, 7), axis=-1)
amed = adaptive_median(g_sp, 7)
med3 = np.median(windows(g_sp, 3), axis=-1)
for name, out in (("ảnh nhiễu", g_sp), ("trung vị 3 x 3", med3), ("trung vị 7 x 7", med7), ("thích nghi, S_max = 7", amed)):
    left = int(np.isin(out, (0, 255)).sum())
    print(f"{name}: RMSE {rmse(out, f):.2f}, còn {left} điểm 0 hoặc 255, RMSE ở biên {rmse(out[edge], f[edge]):.2f}")

# === SNIPPET: periodic | Phổ của ảnh có nhiễu tuần hoàn ===
M, N = camera.shape
x, y = np.mgrid[0:M, 0:N]
pn = camera + 40 * np.cos(2 * np.pi * (36 * x + 48 * y) / 256)
S = np.abs(np.fft.fftshift(np.fft.fft2(pn)))
D = centred_distance(M, N)
far = D > 10
top = np.argsort(np.where(far, S, 0), axis=None)[::-1][:2]
for i in sorted(top):
    r, c = divmod(int(i), N)
    print(f"điểm sáng tại ({r - M // 2}, {c - N // 2}), D = {D[r, c]:.0f}, |F| = {S[r, c]:.0f}")
print(f"RMSE ảnh nhiễu so với ảnh gốc: {rmse(pn, camera):.2f}")

# === SNIPPET: bandreject | Chặn dải (4.48)-(4.50), D0 = 60, W = 10 ===
D0, W, n_bw = 60.0, 10.0, 2
with np.errstate(divide="ignore", invalid="ignore"):
    H_ideal = np.where((D >= D0 - W / 2) & (D <= D0 + W / 2), 0.0, 1.0)
    H_bw = np.where(D == D0, 0.0, 1 / (1 + ((D * W) / (D**2 - D0**2)) ** (2 * n_bw)))
    H_gauss = np.where(D == 0, 1.0, 1 - np.exp(-0.5 * ((D**2 - D0**2) / (D * W)) ** 2))
for name, H in (("lý tưởng", H_ideal), ("Butterworth n = 2", H_bw), ("Gaussian", H_gauss)):
    out = apply_H(pn, H)
    print(f"{name}: H tại điểm nhiễu = {H[M // 2 + 36, N // 2 + 48]:.3f}, RMSE {rmse(out, camera):.2f}")

# === SNIPPET: notch | Dải hẹp (4.51)-(4.55) quanh (36, 48) ===
D1 = centred_distance(M, N, 36, 48)
D2 = centred_distance(M, N, -36, -48)
D0n = 4.0
notches = {
    "lý tưởng": np.where((D1 < D0n) | (D2 < D0n), 0.0, 1.0),
    "Butterworth n = 2": 1 / (1 + (D0n**2 / np.maximum(D1 * D2, 1e-12)) ** 2),
    "Gaussian": 1 - np.exp(-0.5 * D1 * D2 / D0n**2),
}
for name, H in notches.items():
    out = apply_H(pn, H)
    print(f"{name}, D0 = 4: H tại điểm nhiễu = {H[M // 2 + 36, N // 2 + 48]:.3f}, RMSE {rmse(out, camera):.2f}")
print(f"số hệ số có H < 0,5: chặn dải Gaussian {int((H_gauss < 0.5).sum())}, dải hẹp lý tưởng {int((notches['lý tưởng'] < 0.5).sum())}, dải hẹp Gaussian {int((notches['Gaussian'] < 0.5).sum())}")

# === SNIPPET: highpass | u0 = v0 = 0: dải hẹp thành thông cao ===
D10 = centred_distance(M, N)
hp_gauss = 1 - np.exp(-(D10**2) / (2 * 30.0**2))
notch0 = 1 - np.exp(-0.5 * D10 * D10 / 30.0**2)
print("dải hẹp Gaussian với u0 = v0 = 0 trùng thông cao Gaussian:", bool(np.allclose(notch0, hp_gauss)))

# === SNIPPET: exercise | Bài tự kiểm tra ===
w = np.array([60, 66, 58, 63, 70, 61, 59, 64, 62], dtype=float)
m, var = w.mean(), w.var()
print(f"câu 1: m_L = {m:.2f}, σ_L² = {var:.2f}; σ_η² = 9: f̂ = {70 - min(9 / var, 1) * (70 - m):.2f}; σ_η² = 25: f̂ = {70 - min(25 / var, 1) * (70 - m):.2f}")
Q = np.array([[50, 52, 255], [0, 53, 49], [48, 255, 51]], dtype=float)
qz = Q.ravel()
zmin, zmed, zmax = qz.min(), np.median(qz), qz.max()
print(f"câu 2: z_min = {zmin:.0f}, z_med = {zmed:.0f}, z_max = {zmax:.0f}, z_xy = {Q[1, 1]:.0f}")
print("câu 2: trung vị thường trả về", int(zmed), "| trung vị thích nghi trả về", int(adaptive_median(np.pad(Q, 2, mode="edge"), 3)[3, 3]))
