"""Lời giải bài tập CV-05: Cài đặt phân ngưỡng Otsu và làm sạch mặt nạ nhị phân bằng NumPy."""

from __future__ import annotations

import numpy as np


def otsu_threshold_numpy(gray: np.ndarray) -> tuple[int, np.ndarray]:
    """Tìm ngưỡng Otsu t* trong [0, 255] và trả về (t*, binary_mask uint8 {0, 255})."""
    arr = np.asarray(gray)
    if arr.ndim != 2 or arr.size == 0 or arr.dtype != np.uint8:
        raise ValueError("gray phải là mảng 2D khác rỗng có kiểu np.uint8.")

    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    probs = hist / float(arr.size)
    levels = np.arange(256, dtype=np.float64)

    w0 = np.cumsum(probs)
    w1 = 1.0 - w0
    cum_mean = np.cumsum(probs * levels)
    mu_total = cum_mean[-1]

    valid = (w0 > 0.0) & (w1 > 0.0)
    sigma_b2 = np.zeros(256, dtype=np.float64)
    mu0 = np.zeros(256, dtype=np.float64)
    mu1 = np.zeros(256, dtype=np.float64)
    mu0[valid] = cum_mean[valid] / w0[valid]
    mu1[valid] = (mu_total - cum_mean[valid]) / w1[valid]
    sigma_b2[valid] = w0[valid] * w1[valid] * (mu0[valid] - mu1[valid]) ** 2

    best_t = int(np.argmax(sigma_b2))
    binary_mask = np.where(arr > best_t, np.uint8(255), np.uint8(0))
    return best_t, binary_mask


def _morph_step(mask_01: np.ndarray, kernel_size: int, is_dilation: bool) -> np.ndarray:
    """Thực hiện một bước Co (is_dilation=False) hoặc Giãn (is_dilation=True) với đệm 0."""
    pad = kernel_size // 2
    padded = np.pad(mask_01, pad_width=pad, mode="constant", constant_values=0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    out = np.any(windows == 1, axis=(-2, -1)) if is_dilation else np.all(windows == 1, axis=(-2, -1))
    return out.astype(np.uint8)


def binary_morph_clean(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Làm sạch mặt nạ nhị phân bằng Opening (xóa nhiễu) rồi Closing (lấp lỗ)."""
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("mask phải là mảng 2D khác rỗng.")
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size phải là số nguyên lẻ >= 3.")

    m01 = (arr > 0).astype(np.uint8)
    # Opening: Co rồi Giãn
    opened = _morph_step(_morph_step(m01, kernel_size, is_dilation=False), kernel_size, is_dilation=True)
    # Closing: Giãn rồi Co
    closed = _morph_step(_morph_step(opened, kernel_size, is_dilation=True), kernel_size, is_dilation=False)
    return closed * np.uint8(255)


if __name__ == "__main__":
    sample_gray = np.array(
        [
            [10, 10, 20, 20],
            [10, 20, 20, 10],
            [80, 80, 90, 90],
            [80, 90, 90, 80],
        ],
        dtype=np.uint8,
    )
    t_opt, otsu_mask = otsu_threshold_numpy(sample_gray)

    gt_9x9 = np.zeros((9, 9), dtype=np.uint8)
    gt_9x9[1:8, 1:8] = 255
    noisy_9x9 = gt_9x9.copy()
    noisy_9x9[0, 0] = 255
    noisy_9x9[8, 8] = 255
    noisy_9x9[4, 4] = 0

    cleaned_9x9 = binary_morph_clean(noisy_9x9, kernel_size=3)
    inter = int(np.logical_and(cleaned_9x9 > 0, gt_9x9 > 0).sum())
    union = int(np.logical_or(cleaned_9x9 > 0, gt_9x9 > 0).sum())
    iou = inter / union
    dice = (2.0 * inter) / (int((cleaned_9x9 > 0).sum()) + int((gt_9x9 > 0).sum()))

    print("otsu_t:", t_opt)
    print("otsu_fg_pixels:", int((otsu_mask > 0).sum()))
    print("cleaned_fg_pixels:", int((cleaned_9x9 > 0).sum()))
    print("iou_after_clean:", round(iou, 4))
    print("dice_after_clean:", round(dice, 4))
