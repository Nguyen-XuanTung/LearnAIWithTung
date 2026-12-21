"""XLA-37: Ảnh màu giả (giáo trình mục 5.3.5, tr.171-172).

Cảnh vệ tinh ở đây là cảnh MÔ PHỎNG: bản đồ các loại bề mặt do bài tự vẽ, và độ sáng của mỗi loại
bề mặt trên bốn ảnh phổ (Red, Green, Blue, hồng ngoại gần) là số GIẢ ĐỊNH, chọn cho gần với hiện
tượng sách mô tả. Đây không phải dữ liệu đo của vệ tinh nào. Giá trị chuẩn hóa về [0, 1].
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def fmt(v, d: int = 2) -> str:
    return "(" + ", ".join(f"{round(float(x), d) + 0.0:.{d}f}" for x in v) + ")"


# === SNIPPET: scene | Cảnh mô phỏng bốn ảnh phổ ===
N = 320
CLASSES = ["nước", "cây xanh", "cỏ nhân tạo", "bê tông", "đường nhựa"]
# Độ sáng giả định của mỗi loại bề mặt trên các ảnh phổ:  R     G     B    NIR
LEVELS = np.array([[0.10, 0.16, 0.22, 0.04],   # nước: hấp thụ gần hết hồng ngoại gần
                   [0.14, 0.34, 0.12, 0.80],   # cây xanh: phản xạ mạnh hồng ngoại gần
                   [0.16, 0.38, 0.14, 0.18],   # cỏ nhân tạo: xanh như cây nhưng là nhựa
                   [0.62, 0.62, 0.66, 0.55],   # bê tông, mái nhà
                   [0.22, 0.22, 0.24, 0.24]])  # đường nhựa
y, x = np.mgrid[0:N, 0:N] / N
labels = np.full((N, N), 3)                                        # mặc định: bê tông
labels[(y % 0.15 < 0.015) | (x % 0.15 < 0.015)] = 4                # lưới đường
rng = np.random.default_rng(37)
for cy, cx in rng.uniform(0.05, 0.95, (40, 2)):                    # cây rải rác trong phố
    labels[(y - cy) ** 2 + (x - cx) ** 2 < 0.012 ** 2] = 1
labels[((y - 0.70) / 0.16) ** 2 + ((x - 0.25) / 0.13) ** 2 < 1] = 1  # công viên
labels[(y > 0.12) & (y < 0.22) & (x > 0.80) & (x < 0.95)] = 2      # sân bóng cỏ nhân tạo
labels[(y > 0.62) & (y < 0.72) & (x > 0.16) & (x < 0.27)] = 2      # sân thứ hai, trong công viên
labels[((y - 0.25) / 0.09) ** 2 + ((x - 0.25) / 0.12) ** 2 < 1] = 0  # hồ
labels[np.abs(x - (0.62 + 0.10 * np.sin(2 * np.pi * 1.1 * y))) < 0.045] = 0  # sông
texture = ndimage.gaussian_filter(rng.normal(0, 1, (N, N)), 2)
texture /= texture.std()
bands = LEVELS[labels] * (1 + 0.06 * texture)[..., None]            # mỗi bề mặt không đều màu
bands = np.clip(bands + rng.normal(0, 0.01, bands.shape), 0, 1)
R, G, B, NIR = (bands[..., k] for k in range(4))
print("bề mặt       R     G     B    NIR")
for k, name in enumerate(CLASSES):
    print(f"{name:<11}", " ".join(f"{bands[labels == k, j].mean():.2f}" for j in range(4)))

# === SNIPPET: composite | Ghép ảnh RGB và ảnh màu giả ===
true_rgb = np.stack([R, G, B], axis=-1)     # ghép ba ảnh phổ nhìn thấy: ảnh RGB
false_rgb = np.stack([NIR, G, B], axis=-1)  # như sách: thay ảnh phổ Red bằng hồng ngoại gần
for name, img in (("RGB", true_rgb), ("màu giả", false_rgb)):
    tree = img[labels == 1].mean(0)
    turf = img[labels == 2].mean(0)
    print(f"{name}: cây {fmt(tree)}")
    print(f"  cỏ nhân tạo {fmt(turf)}")
    print(f"  khoảng cách {np.linalg.norm(tree - turf):.3f}")

# === SNIPPET: lut | Tô màu một ảnh xám bằng bảng màu ===
STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
COLORS = np.array([[0.05, 0.05, 0.45],   # lam thẫm
                   [0.00, 0.65, 0.90],   # lam nhạt
                   [0.20, 0.75, 0.25],   # lục
                   [0.95, 0.85, 0.10],   # vàng
                   [0.85, 0.10, 0.10]])  # đỏ


def apply_lut(gray: np.ndarray) -> np.ndarray:
    """Nội suy tuyến tính giữa các màu mốc: mỗi mức xám cho đúng một màu."""
    return np.stack([np.interp(gray, STOPS, COLORS[:, k]) for k in range(3)], axis=-1)


nir_color = apply_lut(NIR)
print("r = 0.60 ->", fmt(apply_lut(np.array(0.6)), 3))
for k in (0, 1, 3):
    print(f"{CLASSES[k]}: NIR {LEVELS[k, 3]:.2f} ->", fmt(apply_lut(LEVELS[k, 3])))

# === SNIPPET: exercise | Lời giải phần tự kiểm tra ===
cir = np.stack([NIR, R, G], axis=-1)        # câu 1: NIR vào R, R vào G, G vào B
print("câu 1: cây", fmt(LEVELS[1, [3, 0, 1]]))
print("  nước", fmt(LEVELS[0, [3, 0, 1]]))
print("  cỏ nhân tạo", fmt(LEVELS[2, [3, 0, 1]]))
print("câu 3:", fmt(apply_lut(np.array(0.3)), 3))
tree = labels == 1                          # câu 4: hai luật chọn cây xanh
print(f"câu 4: cây xanh chiếm {tree.mean() * 100:.1f}% ảnh")
for name, pick in (("NIR > 0,5", NIR > 0.5), ("NIR/R > 2", NIR > 2 * R)):
    print(f"  {name}: chọn {pick.mean() * 100:.1f}% ảnh")
    print(f"    đúng là cây {(pick & tree).sum() / pick.sum() * 100:.1f}%")
