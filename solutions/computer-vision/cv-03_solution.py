"""Lời giải bài tập CV-03: Cài đặt lọc không gian 2D và lọc trung vị bằng NumPy."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _pad_2d(channel: np.ndarray, pad_h: int, pad_w: int, border: str) -> np.ndarray:
    """Đệm biên cho một kênh ảnh 2D (H, W) theo chuẩn zero, replicate hoặc reflect101."""
    if pad_h == 0 and pad_w == 0:
        return channel
    pad_width = ((pad_h, pad_h), (pad_w, pad_w))
    if border == "zero":
        return np.pad(channel, pad_width, mode="constant", constant_values=0.0)
    if border == "replicate":
        return np.pad(channel, pad_width, mode="edge")
    if border == "reflect101":
        return np.pad(channel, pad_width, mode="reflect")
    raise ValueError("border phải là 'zero', 'replicate' hoặc 'reflect101'.")


def spatial_conv2d(
    image: np.ndarray,
    kernel: np.ndarray,
    mode: str = "correlation",
    border: str = "replicate",
) -> np.ndarray:
    """Lọc tuyến tính 2D cho ảnh (H, W) hoặc (H, W, C) ở độ chính xác float64."""
    img = np.asarray(image, dtype=np.float64)
    ker = np.asarray(kernel, dtype=np.float64)

    if img.ndim not in {2, 3} or img.size == 0:
        raise ValueError("image phải là mảng 2D (H, W) hoặc 3D (H, W, C) khác rỗng.")
    if ker.ndim != 2 or ker.shape[0] <= 0 or ker.shape[1] <= 0:
        raise ValueError("kernel phải là ma trận 2D khác rỗng.")
    if ker.shape[0] % 2 == 0 or ker.shape[1] % 2 == 0:
        raise ValueError("Chiều cao và chiều rộng của kernel phải là số lẻ.")
    if mode not in {"correlation", "convolution"}:
        raise ValueError("mode phải là 'correlation' hoặc 'convolution'.")
    if border not in {"zero", "replicate", "reflect101"}:
        raise ValueError("border phải là 'zero', 'replicate' hoặc 'reflect101'.")

    eff_ker = np.flip(ker, axis=(0, 1)) if mode == "convolution" else ker
    k_h, k_w = eff_ker.shape
    pad_h, pad_w = k_h // 2, k_w // 2

    if img.ndim == 2:
        padded = _pad_2d(img, pad_h, pad_w, border)
        h_out, w_out = img.shape
        out = np.zeros((h_out, w_out), dtype=np.float64)
        for y in range(h_out):
            for x in range(w_out):
                out[y, x] = float(np.sum(padded[y : y + k_h, x : x + k_w] * eff_ker))
        return out

    channels = [
        spatial_conv2d(img[:, :, c], eff_ker, mode="correlation", border=border)
        for c in range(img.shape[2])
    ]
    return np.stack(channels, axis=2)


def median_filter_2d(
    image: np.ndarray,
    kernel_size: int = 3,
    border: str = "replicate",
) -> np.ndarray:
    """Bộ lọc trung vị phi tuyến cho ảnh (H, W) hoặc (H, W, C), giữ nguyên dtype đầu vào."""
    if not isinstance(kernel_size, int) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size phải là số nguyên dương lẻ.")
    if border not in {"zero", "replicate", "reflect101"}:
        raise ValueError("border phải là 'zero', 'replicate' hoặc 'reflect101'.")

    img = np.asarray(image)
    if img.ndim not in {2, 3} or img.size == 0:
        raise ValueError("image phải là mảng 2D (H, W) hoặc 3D (H, W, C) khác rỗng.")

    pad = kernel_size // 2
    if img.ndim == 2:
        padded = _pad_2d(img.astype(np.float64), pad, pad, border)
        h_out, w_out = img.shape
        out = np.zeros((h_out, w_out), dtype=np.float64)
        for y in range(h_out):
            for x in range(w_out):
                out[y, x] = float(np.median(padded[y : y + kernel_size, x : x + kernel_size]))
        return out.astype(img.dtype)

    channels = [
        median_filter_2d(img[:, :, c], kernel_size=kernel_size, border=border)
        for c in range(img.shape[2])
    ]
    return np.stack(channels, axis=2)


if __name__ == "__main__":
    img_5x5 = np.array(
        [
            [10, 10, 10, 80, 80],
            [10, 10, 10, 80, 80],
            [10, 10, 255, 80, 80],
            [10, 10, 10, 80, 80],
            [10, 10, 10, 80, 80],
        ],
        dtype=np.uint8,
    )
    box_3x3 = np.ones((3, 3), dtype=np.float64) / 9.0
    asym_ker = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)

    box_zero = spatial_conv2d(img_5x5, box_3x3, mode="correlation", border="zero")
    box_rep = spatial_conv2d(img_5x5, box_3x3, mode="correlation", border="replicate")
    med_rep = median_filter_2d(img_5x5, kernel_size=3, border="replicate")
    corr_out = spatial_conv2d(img_5x5, asym_ker, mode="correlation", border="replicate")
    conv_out = spatial_conv2d(img_5x5, asym_ker, mode="convolution", border="replicate")

    print("box_corner_zero:", round(float(box_zero[0, 0]), 2))
    print("box_center_rep:", round(float(box_rep[2, 2]), 2))
    print("median_row2:", med_rep[2].tolist())
    print("asym_corr_2_1:", int(corr_out[2, 1]), "asym_conv_2_1:", int(conv_out[2, 1]))


def verify_separable_gaussian_equivalence(
    image_2d: np.ndarray,
    ksize: int = 7,
    sigma: float = 1.5,
) -> dict[str, object]:
    """Đối chiếu phép lọc Gaussian tách rời 1D+1D với tích chập 2D OpenCV."""
    img = np.asarray(image_2d, dtype=np.float64)
    if img.ndim != 2 or img.size == 0:
        raise ValueError("image_2d phải là mảng 2D khác rỗng.")
    if ksize < 3 or ksize % 2 == 0 or sigma <= 0.0:
        raise ValueError("ksize phải là số lẻ >= 3 và sigma > 0.")
    radius = ksize // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    g1d = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / np.sum(g1d)
    g2d = np.outer(g1d, g1d)

    out_2d = cv2.filter2D(img, ddepth=cv2.CV_64F, kernel=g2d, borderType=cv2.BORDER_REFLECT_101)
    h, w = img.shape
    pad_h = np.pad(img, ((0, 0), (radius, radius)), mode="reflect")
    horiz = np.zeros((h, w), dtype=np.float64)
    for x in range(w):
        horiz[:, x] = pad_h[:, x : x + ksize] @ g1d
    pad_v = np.pad(horiz, ((radius, radius), (0, 0)), mode="reflect")
    out_sep = np.zeros((h, w), dtype=np.float64)
    for y in range(h):
        out_sep[y, :] = g1d @ pad_v[y : y + ksize, :]

    ops_2d = ksize * ksize
    ops_sep = 2 * ksize
    return {
        "ops_2d": ops_2d,
        "ops_sep": ops_sep,
        "ops_ratio": round(ops_2d / ops_sep, 2),
        "max_diff_le_1e10": bool(float(np.max(np.abs(out_2d - out_sep))) <= 1e-10),
    }


def safe_sharpen_and_pytorch_check(img_bgr: np.ndarray) -> dict[str, object]:
    """Làm nét ảnh an toàn trên float32 + clip và đối chiếu F.conv2d(groups=3)."""
    arr = np.asarray(img_bgr)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("img_bgr phải có shape (H, W, 3) kiểu uint8.")
    k_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharp_f32 = cv2.filter2D(
        arr.astype(np.float32), ddepth=cv2.CV_32F, kernel=k_sharp, borderType=cv2.BORDER_REFLECT_101
    )
    sharp_u8 = np.clip(np.rint(sharp_f32), 0, 255).astype(np.uint8)
    rgb_f32 = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor_nchw = torch.from_numpy(rgb_f32).permute(2, 0, 1).unsqueeze(0)
    w_pt = torch.from_numpy(k_sharp).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    pt_sharp = F.conv2d(F.pad(tensor_nchw, (1, 1, 1, 1), mode="reflect"), w_pt, groups=3)
    pt_hwc_255 = pt_sharp.squeeze(0).permute(1, 2, 0).numpy() * 255.0
    cv_rgb_f32 = cv2.cvtColor(sharp_f32, cv2.COLOR_BGR2RGB)
    max_diff = float(np.max(np.abs(cv_rgb_f32 - pt_hwc_255)))
    return {
        "raw_min": round(float(sharp_f32.min()), 1),
        "raw_max": round(float(sharp_f32.max()), 1),
        "safe_range": [int(sharp_u8.min()), int(sharp_u8.max())],
        "pt_shape": tuple(pt_sharp.shape),
        "match_cv_pt": bool(max_diff < 1e-4),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    img_32 = rng.uniform(0.0, 255.0, size=(32, 32))
    print("ex2:", verify_separable_gaussian_equivalence(img_32, ksize=7, sigma=1.5))

    box_bgr = np.full((16, 16, 3), 40, dtype=np.uint8)
    box_bgr[4:12, 4:12] = [30, 120, 220]
    print("ex3:", safe_sharpen_and_pytorch_check(box_bgr))
