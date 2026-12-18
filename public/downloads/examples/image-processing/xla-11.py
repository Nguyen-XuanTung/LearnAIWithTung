"""XLA-11: Tách cạnh (giáo trình tr.178-187, bài tập 6.1 tr.199).

Roberts (6.11)-(6.12), Prewitt (6.15)-(6.16), Sobel (6.19)-(6.20), độ lớn (6.7) và (6.21),
Laplace (6.28) và (6.30), Canny (tr.186-187).
Cửa sổ đặt lên ảnh bằng tương quan như (3.1); Gx là hiệu theo cột (trái sang phải),
Gy là hiệu theo hàng (trên xuống dưới), đúng như các cửa sổ in trong giáo trình.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]

KERNELS = {
    "roberts": (np.array([[-1, 0], [0, 1]]), np.array([[0, -1], [1, 0]])),
    "prewitt": (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]), np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])),
    "sobel": (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]), np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])),
}
LAPLACE4 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
LAPLACE8 = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])


def show(m: np.ndarray) -> None:
    for row in np.atleast_2d(m):
        print("  " + " ".join(f"{int(v):4d}" for v in row))


def correlate_valid(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Chỉ tính ở những điểm mà cả cửa sổ nằm trong ảnh. Cửa sổ 2 x 2 có tâm ở ô trên bên trái."""
    kh, kw = k.shape
    h, w = img.shape
    out = np.zeros((h - kh + 1, w - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (img[i:i + kh, j:j + kw] * k).sum()
    return out


# === SNIPPET: hand | Gradient trên một ma trận nhỏ ===
step = np.array([
    [10, 10, 10, 50, 50],
    [10, 10, 10, 50, 50],
    [10, 10, 50, 50, 50],
    [10, 10, 50, 50, 50],
], dtype=float)

print("=== 1. Ảnh nhỏ có một cạnh gãy khúc ===")
show(step)
for name in ("roberts", "prewitt", "sobel"):
    kx, ky = KERNELS[name]
    gx, gy = correlate_valid(step, kx), correlate_valid(step, ky)
    print(f"{name}: Gx")
    show(gx)
    print(f"{name}: Gy")
    show(gy)
kx, ky = KERNELS["sobel"]
gx, gy = correlate_valid(step, kx), correlate_valid(step, ky)
print("Sobel, điểm hàng 1 cột 2 của ảnh: Gx =", int(gx[0, 1]), " Gy =", int(gy[0, 1]))
print("  độ lớn (6.7) =", round(float(np.hypot(gx[0, 1], gy[0, 1])), 2),
      " xấp xỉ (6.21) =", int(abs(gx[0, 1]) + abs(gy[0, 1])),
      " hướng =", round(float(np.degrees(np.arctan2(gy[0, 1], gx[0, 1]))), 2), "độ")


# === SNIPPET: compass | Tám cửa sổ compa dựng từ Sobel ===
def compass_masks() -> list[np.ndarray]:
    """S0 là Sobel theo hàng; mỗi cửa sổ sau dịch vòng ngoài của cửa sổ trước đi một ô."""
    ring = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    base = [-1, -2, -1, 0, 1, 2, 1, 0]
    masks = []
    for k in range(8):
        m = np.zeros((3, 3), dtype=int)
        for pos, v in zip(ring, base[k:] + base[:k]):
            m[pos] = v
        masks.append(m)
    return masks


print("\n=== Compa tại điểm hàng 1 cột 2 ===")
patch = step[0:3, 1:4]
responses = [int((patch * m).sum()) for m in compass_masks()]
for k, m in enumerate(compass_masks()):
    print(f"S{k}: {m.tolist()}  ->  {responses[k]}")
top = max(abs(r) for r in responses)
print("|G| theo (6.24) =", top, " đạt ở", ", ".join(f"S{k}" for k, r in enumerate(responses) if abs(r) == top))


# === SNIPPET: noise | Vì sao cửa sổ 3 x 3 chịu nhiễu tốt hơn hiệu hai điểm ===
print("\n=== 2. Độ dốc đều 1 mức xám mỗi cột, cộng nhiễu sigma = 1 ===")
diff = np.array([[-1, 1]])
for name, k in (("hiệu hai điểm", diff), ("Prewitt Gx", KERNELS["prewitt"][0]), ("Sobel Gx", KERNELS["sobel"][0])):
    gain = float((k * np.arange(k.shape[1])[None, :]).sum())
    noise_std = float(np.sqrt((k.astype(float) ** 2).sum()))
    print(f"{name:14s} đáp ứng với dốc = {gain:.0f}, độ lệch chuẩn do nhiễu = {noise_std:.4f},"
          f" tỷ số = {gain / noise_std:.4f}")


# === SNIPPET: bt61 | Bài tập 6.1: Laplace trên ma trận 4 x 4 ===
I = np.array([[2, 2, 1, 1], [3, 3, 2, 2], [4, 3, 3, 2], [4, 4, 4, 1]], dtype=float)
print("\n=== 3. Bài tập 6.1 ===")
show(I)
print("Laplace 4 láng giềng (6.28), chỉ các điểm bên trong:")
show(correlate_valid(I, LAPLACE4))
print("Laplace 8 láng giềng (6.30), chỉ các điểm bên trong:")
show(correlate_valid(I, LAPLACE8))
print("Laplace 4 láng giềng, lặp lại giá trị biên:")
show(ndimage.correlate(I, LAPLACE4, mode="nearest"))
print("Laplace 4 láng giềng, coi ngoài ảnh bằng 0:")
show(ndimage.correlate(I, LAPLACE4, mode="constant", cval=0))


# === SNIPPET: camera | Sobel và Laplace trên ảnh camera ===
camera = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L"), dtype=float)


def gaussian_noise(shape: tuple[int, int], sigma: float, seed: int = 23) -> np.ndarray:
    """Cùng bộ sinh số (mulberry32 và Box-Muller) với hình tương tác, để hai bên ra cùng con số."""
    state = seed
    out = np.empty(shape[0] * shape[1])

    def rnd() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    for i in range(out.size):
        u1 = max(rnd(), 1e-12)
        out[i] = sigma * np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * rnd())
    return out.reshape(shape)


noisy = camera + gaussian_noise(camera.shape, 10)


def sobel_mag(img: np.ndarray) -> np.ndarray:
    kx, ky = KERNELS["sobel"]
    return np.hypot(ndimage.correlate(img, kx, mode="nearest"), ndimage.correlate(img, ky, mode="nearest"))


print("\n=== 4. Ảnh camera 256 x 256, ngưỡng bằng 20% độ lớn lớn nhất ===")
for label, img in (("ảnh gốc", camera), ("thêm nhiễu sigma = 10", noisy)):
    m = sobel_mag(img)
    lap = np.abs(ndimage.correlate(img, LAPLACE8, mode="nearest"))
    print(f"{label}: Sobel {100 * (m >= 0.2 * m.max()).mean():.2f}% điểm là cạnh,"
          f" Laplace 8 láng giềng {100 * (lap >= 0.2 * lap.max()).mean():.2f}%")


# === SNIPPET: canny | Năm bước của Canny ===
def gaussian5(sigma: float) -> np.ndarray:
    ax = np.arange(-2, 3)
    g = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def canny(img: np.ndarray, low: float, high: float, sigma: float = 1.4) -> dict:
    smooth = ndimage.correlate(img, gaussian5(sigma), mode="nearest")                 # bước 1
    kx, ky = KERNELS["sobel"]
    gx = ndimage.correlate(smooth, kx, mode="nearest")                                # bước 2
    gy = ndimage.correlate(smooth, ky, mode="nearest")
    mag = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180
    sector = np.round(angle / 45).astype(int) % 4                                     # 0, 45, 90, 135 độ
    steps = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}                             # (hàng, cột)
    h, w = img.shape
    thin = np.zeros_like(mag)                                                          # bước 3
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            dr, dc = steps[sector[r, c]]
            m = mag[r, c]
            if m >= mag[r + dr, c + dc] and m >= mag[r - dr, c - dc]:
                thin[r, c] = m
    strong = thin >= high                                                              # bước 4
    candidate = thin >= low
    labels, n = ndimage.label(candidate, structure=np.ones((3, 3)))                   # bước 5
    keep = np.zeros(n + 1, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    edges = keep[labels]
    return {"mag": mag, "thin": thin, "strong": strong, "edges": edges}


print("\n=== 5. Canny trên ảnh camera, sigma = 1,4, ngưỡng thấp 60, ngưỡng cao 150 ===")
for label, img in (("ảnh gốc", camera), ("thêm nhiễu sigma = 10", noisy)):
    out = canny(img, 60, 150)
    n = img.size
    print(f"{label}: sau bước 3 còn {100 * (out['thin'] > 0).mean():.2f}% điểm,"
          f" cạnh mạnh {out['strong'].sum()} điểm, cạnh cuối cùng {out['edges'].sum()} điểm"
          f" ({100 * out['edges'].sum() / n:.2f}%)")


# === SNIPPET: check | Kiểm tra đáp án các bài tự làm ===
print("\n=== 6. Đáp án bài tự làm ===")
patch = np.array([[20, 20, 20], [20, 20, 80], [20, 80, 80]])
gx = int((patch * KERNELS["sobel"][0]).sum())
gy = int((patch * KERNELS["sobel"][1]).sum())
print(f"Bài 2: Gx = {gx}, Gy = {gy}, độ lớn = {np.hypot(gx, gy):.2f}, xấp xỉ = {abs(gx) + abs(gy)},"
      f" hướng = {np.degrees(np.arctan2(gy, gx)):.0f} độ")
lap = int((patch * LAPLACE4).sum())
print(f"Bài 2: Laplace 4 láng giềng tại tâm = {lap}")
mag = np.array([[30, 50, 40], [60, 90, 70], [20, 80, 100]])
for name, (dr, dc) in (("0 độ", (0, 1)), ("45 độ", (1, 1)), ("90 độ", (1, 0))):
    a, b = mag[1 + dr, 1 + dc], mag[1 - dr, 1 - dc]
    print(f"Bài 3: hướng {name}, so với {a} và {b}: {'giữ' if mag[1, 1] >= a and mag[1, 1] >= b else 'bỏ'}")
