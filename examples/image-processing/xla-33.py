"""XLA-33: Màu sắc và mô hình RGB (giáo trình mục 5.1-5.2.1, tr.151-155).

Trộn màu cộng (ánh sáng) và trộn màu trừ (thuốc nhuộm), khối lập phương RGB,
ba kênh của một ảnh màu và độ sâu điểm ảnh. Giá trị màu chuẩn hóa về [0, 1] khi tính.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
astro = np.asarray(Image.open(ROOT / "public/images/xla/samples/astronaut.png").convert("RGB")).astype(float) / 255


def vn(n: int) -> str:
    """Số nguyên viết theo kiểu Việt Nam: dấu chấm ngăn hàng nghìn."""
    return f"{n:,}".replace(",", ".")


def circles(n: int = 240) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ba hình tròn chồng nhau như Hình 5.1: trên, dưới trái, dưới phải."""
    yy, xx = np.mgrid[0:n, 0:n]
    centres = [(0.36 * n, 0.5 * n), (0.62 * n, 0.35 * n), (0.62 * n, 0.65 * n)]
    return tuple(((yy - cy) ** 2 + (xx - cx) ** 2 < (0.27 * n) ** 2).astype(float) for cy, cx in centres)


# === SNIPPET: mix | Trộn màu cộng và trộn màu trừ ===
top, left, right = circles()
light = np.zeros((240, 240, 3))
light[..., 1] += top  # vòng trên phát lục
light[..., 0] += left  # vòng trái phát đỏ
light[..., 2] += right  # vòng phải phát lam
paper = np.ones((240, 240, 3))  # giấy trắng phản xạ cả ba màu
paper[..., 2] *= 1 - top  # mực vàng hút lam
paper[..., 1] *= 1 - left  # mực đỏ tươi (magenta) hút lục
paper[..., 0] *= 1 - right  # mực lục lam (cyan) hút đỏ
probes = {"trên": (40, 120), "trên+trái": (95, 70), "trên+phải": (95, 170),
          "trái+phải": (180, 120), "cả ba": (120, 120)}
show = lambda v: "(" + ",".join(str(int(x)) for x in v) + ")"
for name, (r, c) in probes.items():
    print(f"{name:10s} đèn {show(light[r, c])}  mực {show(paper[r, c])}")

# === SNIPPET: cube | Tám đỉnh của khối RGB và đường chéo xám ===
CORNERS = {"Black": (0, 0, 0), "Red": (1, 0, 0), "Green": (0, 1, 0), "Blue": (0, 0, 1),
           "Yellow": (1, 1, 0), "Cyan": (0, 1, 1), "Magenta": (1, 0, 1), "White": (1, 1, 1)}
for name, v in CORNERS.items():
    print(f"{name:8s} {v}  cách gốc {np.linalg.norm(v):.3f}")
for t in (0.25, 0.5, 0.75):
    print(f"({t}, {t}, {t}) -> mức xám {round(t * 255)}")

# === SNIPPET: channels | Ba kênh của một ảnh màu ===
print("ảnh:", astro.shape, "giá trị từ", astro.min(), "đến", astro.max())
for name, (r, c) in {"bộ đồ cam": (260, 60), "sọc đỏ": (120, 40), "ô lam": (40, 10), "nền xám": (60, 280)}.items():
    px = astro[r, c] * 255
    print(f"{name} ({r}, {c}): R {px[0]:.0f}, G {px[1]:.0f}, B {px[2]:.0f}")
PATCH = (140, 38)  # góc trên trái của khối 4 x 4 trên mép sọc đỏ và sọc trắng
patch = np.round(astro[PATCH[0]:PATCH[0] + 4, PATCH[1]:PATCH[1] + 4] * 255).astype(int)
for i, k in enumerate("RGB"):
    print(f"kênh {k}, hàng 1: {patch[0, :, i].tolist()}, hàng 4: {patch[3, :, i].tolist()}")
print("trung bình:", ", ".join(f"{k} {astro[..., i].mean() * 255:.1f}" for i, k in enumerate("RGB")))


# === SNIPPET: depth | Độ sâu điểm ảnh và số màu ===
def quantize(v: np.ndarray, levels: int, m: float = 255.0) -> np.ndarray:
    """Bộ lượng tử đều (2.5)-(2.6) của chương 2, áp lên từng kênh."""
    k = np.minimum(np.floor(v * levels / m) + 1, levels)
    return np.floor(m * k / levels - m / (2 * levels) + 0.5)


u8 = np.round(astro * 255)
print(f"ảnh {u8.shape[0]} x {u8.shape[1]} = {vn(u8.shape[0] * u8.shape[1])} điểm")
for bits in (8, 5, 2, 1):
    q = quantize(u8, 2**bits) if bits < 8 else u8
    used = len(np.unique(q.reshape(-1, 3), axis=0))
    print(f"{3 * bits} bit ({bits}/kênh): tối đa {vn((2**bits) ** 3)} màu")
    print(f"   ảnh dùng {vn(used)} màu, lệch tối đa {np.abs(q - u8).max():.0f}")

# === SNIPPET: exercise | Bài tự kiểm tra ===
print("câu 1:", [k for k, v in CORNERS.items() if sum(v) == 2])
print(f"câu 2: 2^5 * 2^6 * 2^5 = {vn(2**5 * 2**6 * 2**5)} màu")
gray = np.array([0.6, 0.6, 0.6])
print(f"câu 3: tới đen {np.linalg.norm(gray):.4f}, tới trắng {np.linalg.norm(1 - gray):.4f}")
cyan_ink = np.array([0, 1, 1])  # tỉ lệ phản xạ R, G, B của mực lục lam trên giấy trắng
for name, lamp in {"đèn đỏ": (1, 0, 0), "đèn lục": (0, 1, 0), "đèn trắng": (1, 1, 1)}.items():
    print(f"câu 4: {name} -> {tuple(int(v) for v in cyan_ink * lamp)}")
