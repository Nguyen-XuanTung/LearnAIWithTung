"""XLA-32: Bài tập chương 4 (giáo trình tr.148-150).

Mỗi bài tập 4.1-4.13 của sách có một bài tương tự với số liệu riêng ở đây.
Biên: lặp lại điểm gần nhất như tr.62. Các bộ lọc theo đúng công thức của chương 4.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from scipy import integrate

ROOT = Path(__file__).resolve().parents[2]
camera = np.asarray(Image.open(ROOT / "public" / "images" / "xla" / "camera.png").convert("L")).astype(float)


def windows(img: np.ndarray, n: int) -> np.ndarray:
    p = n // 2
    return sliding_window_view(np.pad(img, p, mode="edge"), (n, n)).reshape(*img.shape, n * n)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a - b) ** 2).mean()))


def contraharmonic(v: np.ndarray, Q: float) -> np.ndarray:
    """(4.42). Quy ước: Q < 0 mà cửa sổ có điểm 0 thì cho 0 (giới hạn khi g về 0); cửa sổ toàn 0 cho 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        num, den = (v ** (Q + 1)).sum(axis=-1), (v**Q).sum(axis=-1)
        out = np.where(den > 0, num / den, 0.0)
    if Q < 0:
        out = np.where((v == 0).any(axis=-1), 0.0, out)
    return np.nan_to_num(out)


FILTERS = {
    "số học": lambda v: v.mean(axis=-1),
    "hình học": lambda v: np.exp(np.log(np.maximum(v, 1e-300)).mean(axis=-1)) * (v > 0).all(axis=-1),
    "điều hòa": lambda v: v.shape[-1] / (1.0 / np.maximum(v, 1e-300)).sum(axis=-1) * (v > 0).all(axis=-1),
    "Q = 1": lambda v: contraharmonic(v, 1.0),
    "Q = -1": lambda v: contraharmonic(v, -1.0),
    "trung vị": lambda v: np.median(v, axis=-1),
    "cực đại": lambda v: v.max(axis=-1),
    "cực tiểu": lambda v: v.min(axis=-1),
    "điểm giữa": lambda v: (v.max(axis=-1) + v.min(axis=-1)) / 2,
}

# Ảnh sọc của bài tương tự: nền đen, 6 sọc trắng rộng 5, khe 11, cao 60.
stripes = np.zeros((96, 110))
STARTS = [12 + 16 * i for i in range(6)]
for c in STARTS:
    stripes[18:78, c : c + 5] = 255
ROW, COL = 47, STARTS[2] + 2  # hàng giữa ảnh, cột giữa sọc thứ ba


def describe(name: str, out: np.ndarray) -> None:
    row = out[ROW]
    seg = row[STARTS[2] - 4 : STARTS[2] + 9]
    white = int((np.abs(row[STARTS[2] - 6 : STARTS[2] + 11] - 255) < 1e-9).sum())
    nonzero = int((row[STARTS[2] - 6 : STARTS[2] + 11] > 1e-9).sum())
    gap = int((row[STARTS[2] + 5 : STARTS[3]] < 1e-9).sum())
    col = out[:, COL]
    tall = int((np.abs(col - 255) < 1e-9).sum())
    print(f"{name}: {' '.join(f'{v:g}' for v in np.round(seg, 1))}")
    print(f"  bằng 255: {white} cột, khác 0: {nonzero} cột, khe đen: {gap}/11, cao 255: {tall} hàng")


# === SNIPPET: bt41 | BT 4.1: trung bình số học trên ảnh sọc ===
describe("ảnh gốc", stripes)
for n in (3, 5, 7):
    describe(f"số học {n} x {n}", FILTERS["số học"](windows(stripes, n)))

# === SNIPPET: bt42 | BT 4.2: trung bình hình học và điều hòa ===
for name in ("hình học", "điều hòa"):
    for n in (3, 5):
        describe(f"{name} {n} x {n}", FILTERS[name](windows(stripes, n)))

# === SNIPPET: bt43 | BT 4.3: điều hòa nghịch Q = 1 và Q = -1 ===
for name in ("Q = 1", "Q = -1"):
    describe(f"{name}, 3 x 3", FILTERS[name](windows(stripes, 3)))

# === SNIPPET: bt44 | BT 4.4: trung vị, cực đại, cực tiểu, điểm giữa ===
for n in (3, 7, 11):
    describe(f"trung vị {n} x {n}", FILTERS["trung vị"](windows(stripes, n)))
for name in ("cực đại", "cực tiểu", "điểm giữa"):
    describe(f"{name} 3 x 3", FILTERS[name](windows(stripes, 3)))
corner = FILTERS["trung vị"](windows(stripes, 3))
print("trung vị 3 x 3 ở góc trên trái của sọc:", corner[18, STARTS[2]], "| điểm kề trong sọc:", corner[19, STARTS[2]])

# === SNIPPET: bt45 | BT 4.5: điều hòa nghịch theo dấu của Q ===
pepper = np.array([80, 82, 0, 79, 81, 83, 0, 80, 78], dtype=float)
salt = np.array([80, 82, 255, 79, 81, 83, 78, 80, 255], dtype=float)
flat = np.full(9, 80.0)
for Q in (1.5, -1.5):
    print(f"Q = {Q:+}: cửa sổ có tiêu {contraharmonic(pepper, Q):.2f}, cửa sổ có muối {contraharmonic(salt, Q):.2f}")
print("Q = -1 là điều hòa:", bool(np.isclose(contraharmonic(salt, -1), FILTERS["điều hòa"](salt))))
print("ảnh hằng 80:", ", ".join(f"Q = {Q:g}: {contraharmonic(flat, Q):.2f}" for Q in (-2, -1, 0, 1, 3)))

# === SNIPPET: bt46 | BT 4.6: ước lượng nhiễu từ một vùng phẳng ===
rng = np.random.default_rng(46)
noisy46 = camera + rng.normal(0, 12, camera.shape)  # người học không biết con số 12
r0, r1, c0, c1 = 8, 40, 150, 230  # một mảng trời, gần như phẳng trong ảnh gốc
print(f"vùng S: hàng {r0}..{r1 - 1}, cột {c0}..{c1 - 1}, {(r1 - r0) * (c1 - c0)} điểm; "
      f"ảnh gốc ở đó có độ lệch chuẩn {camera[r0:r1, c0:c1].std():.2f}")
S = noisy46[r0:r1, c0:c1]
m, s = S.mean(), S.std()
inside1 = np.mean(np.abs(S - m) <= s) * 100
inside2 = np.mean(np.abs(S - m) <= 2 * s) * 100
print(f"trung bình {m:.2f}, độ lệch chuẩn {s:.2f}; trong 1σ: {inside1:.1f}%, trong 2σ: {inside2:.1f}%")

# === SNIPPET: bt47 | BT 4.7: một đường thẳng đi qua hệ làm nhòe Gaussian ===
b = 3.0


def g47(x: float, y: float) -> float:
    """g(x, y) = tích phân của h(x - α, y - β) f(α, β); f = δ(y - b) nên chỉ còn tích phân theo α."""
    val, _ = integrate.quad(lambda a: math.exp(-((x - a) ** 2 + (y - b) ** 2) / 2), -np.inf, np.inf)
    return val


for x, y in ((0.7, 4.2), (-5.0, 4.2), (0.7, 3.0)):
    print(f"g({x}, {y}): tích phân số {g47(x, y):.6f}, công thức {math.sqrt(2 * math.pi) * math.exp(-((y - b) ** 2) / 2):.6f}")


# === SNIPPET: bt489 | BT 4.8-4.9: mỗi bộ lọc thích nghi với một loại nhiễu ===
def local_adaptive(g: np.ndarray, n: int, var_noise: float) -> np.ndarray:
    v = windows(g, n)
    mL, varL = v.mean(axis=-1), v.var(axis=-1)
    ratio = np.ones_like(varL)
    np.divide(var_noise, varL, out=ratio, where=varL > var_noise)
    return g - ratio * (g - mL)


def adaptive_median(g: np.ndarray, s_max: int) -> np.ndarray:
    out, done = g.copy(), np.zeros(g.shape, dtype=bool)
    for n in range(3, s_max + 1, 2):
        v = windows(g, n)
        zmin, zmed, zmax = v.min(axis=-1), np.median(v, axis=-1), v.max(axis=-1)
        to_b = ~done & (zmed > zmin) & (zmed < zmax)
        keep = to_b & (g > zmin) & (g < zmax)
        out[to_b & ~keep] = zmed[to_b & ~keep]
        done |= to_b
    return out


f48 = 50 + camera * 180 / 255
rng = np.random.default_rng(48)
gauss = np.clip(f48 + rng.normal(0, 20, f48.shape), 0, 255)
u = rng.random(f48.shape)
sp = f48.copy()
sp[u < 0.1] = 0
sp[(u >= 0.1) & (u < 0.2)] = 255
for name, g in (("Gaussian σ = 20", gauss), ("muối tiêu 10% + 10%", sp)):
    var_est = float((g - f48).var())  # phương sai nhiễu coi như biết trước
    print(f"{name}: ảnh nhiễu {rmse(g, f48):.2f}")
    print(f"  thích nghi địa phương 7 x 7: {rmse(local_adaptive(g, 7, var_est), f48):.2f}")
    print(f"  trung vị thích nghi S_max = 7: {rmse(adaptive_median(g, 7), f48):.2f}")


# === SNIPPET: bt410 | BT 4.10: làm nét ảnh sao, PSF lấy từ chính một ngôi sao ===
def gauss_psf(shape: tuple[int, int], sigma: float) -> np.ndarray:
    """PSF Gaussian tổng bằng 1, tâm đặt ở góc (0, 0) theo kiểu của fft2."""
    r = np.minimum(np.arange(shape[0]), shape[0] - np.arange(shape[0]))[:, None]
    c = np.minimum(np.arange(shape[1]), shape[1] - np.arange(shape[1]))[None, :]
    p = np.exp(-(r**2 + c**2) / (2 * sigma**2))
    return p / p.sum()


rng = np.random.default_rng(410)
Ms = 128
sky = np.full((Ms, Ms), 20.0)
pos = rng.integers(10, Ms - 10, size=(14, 2))
flux = rng.uniform(300, 3000, size=14)
for (r, c), fl in zip(pos, flux):
    sky[r, c] += fl
sky[100, 40] += 1500  # một cặp sao gần nhau, cách 4 điểm ảnh
sky[100, 44] += 1500
H_true = np.fft.fft2(gauss_psf(sky.shape, 1.8))
blurred = np.fft.ifft2(np.fft.fft2(sky) * H_true).real
obs = blurred + rng.normal(0, 2.0, sky.shape)

bg = np.median(obs)  # nền trời: phần lớn ảnh
bg_std = obs[obs < bg + 6].std()  # độ lệch chuẩn của nền, coi là nhiễu
k = int(np.argmax(flux))
r, c = pos[k]
crop = obs[r - 8 : r + 9, c - 8 : c + 9] - bg
psf_est = np.zeros_like(obs)
psf_est[np.ix_(np.arange(-8, 9) % Ms, np.arange(-8, 9) % Ms)] = crop / crop.sum()
H_est = np.fft.fft2(psf_est)
print(f"nền ước lượng {bg:.2f}, nhiễu ước lượng σ = {bg_std:.2f}; sao sáng nhất tại ({r}, {c})")
print(f"PSF ước lượng lệch PSF thật nhiều nhất {np.abs(np.fft.ifft2(H_est).real - np.fft.ifft2(H_true).real).max():.5f}, "
      f"đỉnh PSF thật {np.fft.ifft2(H_true).real.max():.5f}")


j = int(np.argsort(flux)[3])  # một sao mờ
fr, fc = pos[j]
print(f"sao mờ tại ({fr}, {fc}), độ sáng thật {flux[j]:.0f}, đỉnh trong ảnh thu được {obs[fr, fc] - bg:.0f}")


def pair(img: np.ndarray) -> str:
    row = img[100, 40:45] - bg
    return f"{' '.join(f'{v:.0f}' for v in row)}, trũng / đỉnh = {row[2] / max(row[0], row[4]):.2f}"


print("cặp sao (hàng 100, cột 40..44):", pair(obs))
G = np.fft.fft2(obs)
for K in (1e-3, 1e-2, 1e-1):
    rest = np.fft.ifft2(G * np.conj(H_est) / (np.abs(H_est) ** 2 + K)).real
    print(f"Wiener K = {K:g}: đỉnh sao mờ {rest[fr, fc] - bg:.0f}, nhiễu nền σ = {rest[obs < bg + 6].std():.2f}")
    print(f"  cặp sao: {pair(rest)}")


# === SNIPPET: bt411 | BT 4.11: Gaussian thông thấp từ miền tần số về miền không gian ===
A, sig = 1.0, 0.5


def h_numeric(x: float, y: float) -> float:
    """h(x, y) = tích phân H(u, v) e^{j2π(ux + vy)}; H tách được nên bằng tích hai tích phân một chiều."""
    one = lambda t: integrate.quad(lambda w: math.exp(-(w**2) / (2 * sig**2)) * math.cos(2 * math.pi * w * t), -np.inf, np.inf)[0]
    return A * one(x) * one(y)


for x, y in ((0.0, 0.0), (0.3, 0.2), (0.5, -0.4)):
    formula = A * 2 * math.pi * sig**2 * math.exp(-2 * math.pi**2 * sig**2 * (x**2 + y**2))
    print(f"h({x}, {y}): tích phân số {h_numeric(x, y):.6f}, công thức {formula:.6f}")


# === SNIPPET: bt412 | BT 4.12: Gaussian thông cao trong miền điểm ảnh ===
n12, D0 = 64, 8.0
uu, vv = np.mgrid[0:n12, 0:n12]
D12 = np.hypot(np.minimum(uu, n12 - uu), np.minimum(vv, n12 - vv))
H_lp = np.exp(-(D12**2) / (2 * D0**2))
h_lp = np.fft.ifft2(H_lp).real
h_hp = np.fft.ifft2(1 - H_lp).real
delta = np.zeros((n12, n12))
delta[0, 0] = 1
print("h_hp = δ - h_lp:", bool(np.allclose(h_hp, delta - h_lp)))
print(f"h_hp tại tâm {h_hp[0, 0]:.4f}, tổng mọi hệ số {abs(h_hp.sum()):.4f}, tổng hệ số của h_lp {h_lp.sum():.4f}")


# === SNIPPET: bt413 | BT 4.13: lọc thông thấp nhiều lần ===
Mc, Nc = camera.shape
uu, vv = np.mgrid[0:Mc, 0:Nc]
Dc = np.hypot(np.minimum(uu, Mc - uu), np.minimum(vv, Nc - vv))


def lowpass(kind: str, d0: float, n: int = 2) -> np.ndarray:
    if kind == "ideal":
        return (Dc <= d0).astype(float)
    if kind == "butterworth":
        return 1 / (1 + (Dc / d0) ** (2 * n))
    return np.exp(-(Dc**2) / (2 * d0**2))


def apply(img: np.ndarray, H: np.ndarray, times: int) -> np.ndarray:
    F = np.fft.fft2(img)
    for _ in range(times):
        F = F * H
    return np.fft.ifft2(F).real


print("lý tưởng D0 = 40, lọc 4 lần = lọc 1 lần:", bool(np.allclose(apply(camera, lowpass("ideal", 40), 4), apply(camera, lowpass("ideal", 40), 1))))
diff = np.abs(apply(camera, lowpass("gauss", 40), 4) - apply(camera, lowpass("gauss", 20), 1)).max()
print(f"Gaussian D0 = 40 lọc 4 lần trùng Gaussian D0 = 20 lọc 1 lần: {bool(diff < 1e-9)}")
half = 40 * (2 ** (1 / 4) - 1) ** (1 / 4)
d = np.linspace(0, 128, 128001)
num = d[np.argmin(np.abs((1 / (1 + (d / 40) ** 4)) ** 4 - 0.5))]
print(f"Butterworth n = 2, D0 = 40, lọc 4 lần: H = 0,5 tại D = {half:.2f} (dò số: {num:.2f})")
for times in (1, 4):
    print(f"  ảnh camera, Butterworth lọc {times} lần: RMSE so với ảnh gốc {rmse(apply(camera, lowpass('butterworth', 40), times), camera):.2f}")
