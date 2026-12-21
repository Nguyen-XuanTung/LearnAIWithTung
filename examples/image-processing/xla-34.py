"""XLA-34: Mô hình màu CMY và CMYK (giáo trình mục 5.2.2, tr.155).

CMY = 1 - RGB theo (5.1); thêm kênh đen K; mô phỏng in bằng mực không tinh khiết.
Phần mực không tinh khiết dùng các hệ số hấp thụ GIẢ ĐỊNH để minh họa, không mô phỏng một máy in thật.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
coffee = np.asarray(Image.open(ROOT / "public/images/xla/samples/coffee.png").convert("RGB")).astype(float) / 255


def fmt(v) -> str:
    return "(" + ", ".join(f"{float(x):.2f}" for x in v) + ")"


# === SNIPPET: cmy | RGB sang CMY theo (5.1) ===
def rgb_to_cmy(rgb: np.ndarray) -> np.ndarray:
    return 1 - rgb


def cmy_to_rgb(cmy: np.ndarray) -> np.ndarray:
    return 1 - cmy


orange = np.array([0.8, 0.4, 0.2])
print("cam RGB", fmt(orange), "-> CMY", fmt(rgb_to_cmy(orange)))
print("ngược lại:", fmt(cmy_to_rgb(rgb_to_cmy(orange))))


# === SNIPPET: cmyk | Tách thêm kênh đen K ===
def cmy_to_cmyk(cmy: np.ndarray) -> np.ndarray:
    """Cách đơn giản hay gặp (không có trong giáo trình): K là phần chung của ba mực, rồi chia lại phần còn lại."""
    cmy = np.asarray(cmy, dtype=float)
    k = cmy.min(axis=-1, keepdims=True)
    rest = np.where(k < 1, (cmy - k) / np.where(k < 1, 1 - k, 1), 0.0)
    return np.concatenate([rest, k], axis=-1)


def cmyk_to_cmy(cmyk: np.ndarray) -> np.ndarray:
    c, k = cmyk[..., :3], cmyk[..., 3:]
    return c * (1 - k) + k


for name, rgb in {"cam": orange, "xám tối": np.array([0.3, 0.3, 0.3]), "nâu": np.array([0.4, 0.25, 0.1])}.items():
    cmy = rgb_to_cmy(rgb)
    cmyk = cmy_to_cmyk(cmy)
    print(f"{name}: CMY {fmt(cmy)}")
    print(f"  CMYK {fmt(cmyk)}")
    print(f"  về lại CMY {fmt(cmyk_to_cmy(cmyk))}")
    print(f"  tổng mực {cmy.sum():.2f} -> {cmyk.sum():.2f}")

# === SNIPPET: impure | Mực không tinh khiết (hệ số giả định) ===
# Mỗi hàng: phần ánh sáng R, G, B mà lớp mực phủ kín hút đi. Mực lý tưởng hút đúng một màu, mực thật hút lẫn.
IDEAL = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)  # C, M, Y, K
IMPURE = np.array([[0.85, 0.10, 0.00],  # C: hút đỏ, hút nhầm một ít lục
                   [0.05, 0.85, 0.15],  # M: hút lục, hút nhầm một ít lam
                   [0.00, 0.05, 0.90],  # Y: hút lam
                   [0.95, 0.95, 0.95]])  # K


def print_inks(amounts: np.ndarray, absorb: np.ndarray) -> np.ndarray:
    """Ánh sáng trắng phản xạ qua các lớp mực: mỗi lớp nhân từng kênh với (1 - hấp thụ x lượng mực)."""
    out = np.ones(amounts.shape[:-1] + (3,))
    for i in range(amounts.shape[-1]):
        out = out * (1 - amounts[..., i:i + 1] * absorb[i])
    return out


full_cmy = np.array([1.0, 1.0, 1.0])
print("3 mực lý tưởng ", fmt(print_inks(full_cmy, IDEAL[:3])))
print("3 mực giả định ", fmt(print_inks(full_cmy, IMPURE[:3])))
print("chỉ K giả định ", fmt(print_inks(np.array([0, 0, 0, 1.0]), IMPURE)))

# === SNIPPET: plates | Bốn bản in của một ảnh ===
cmy_img = rgb_to_cmy(coffee)
cmyk_img = cmy_to_cmyk(cmy_img)
print("lượng mực trung bình mỗi bản:")
print("  CMY: ", ", ".join(f"{k} {cmy_img[..., i].mean():.3f}" for i, k in enumerate("CMY")))
print("  CMYK:", ", ".join(f"{k} {cmyk_img[..., i].mean():.3f}" for i, k in enumerate("CMYK")))
print(f"tổng mực mỗi điểm: CMY {cmy_img.sum(-1).mean():.3f}, CMYK {cmyk_img.sum(-1).mean():.3f}")
dark = coffee.max(axis=-1) < 0.25  # vùng tối: mọi kênh dưới 0,25
cmy_print = print_inks(cmy_img, IMPURE[:3])
cmyk_print = print_inks(cmyk_img, IMPURE)
for name, img in (("CMY", cmy_print), ("CMYK", cmyk_print)):
    err = np.sqrt(((img - coffee) ** 2).mean(-1))
    print(f"in {name:4s}: lệch TB {err.mean():.3f}, vùng tối {err[dark].mean():.3f}")
print(f"vùng tối chiếm {dark.mean() * 100:.1f}% ảnh")

# === SNIPPET: exercise | Bài tự kiểm tra ===
print("câu 1:", fmt(cmy_to_rgb(np.array([0.0, 1.0, 1.0]))))
print("câu 1:", fmt(cmy_to_rgb(np.array([0.5, 0.5, 0.0]))))
print("câu 2:", fmt(cmy_to_cmyk(rgb_to_cmy(np.array([0.2, 0.5, 0.6])))))
print("câu 3:", fmt(print_inks(np.array([1.0, 1.0, 0.0]), IDEAL[:3])))
print("câu 3:", fmt(print_inks(np.array([1.0, 1.0, 0.0]), IMPURE[:3])))
