"""Lời giải bài tập CV-05: Cài đặt phân ngưỡng Otsu và làm sạch mặt nạ nhị phân bằng NumPy."""

from __future__ import annotations

import cv2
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


def compare_threshold_methods(
    gray: np.ndarray,
    gt_mask: np.ndarray,
    block_size: int = 25,
    c_offset: int = -15,
) -> dict[str, dict[str, float]]:
    """Đo IoU và Dice của Global, Otsu và Adaptive Gaussian trên ảnh chiếu sáng lệch."""
    arr = np.asarray(gray)
    gt = np.asarray(gt_mask) > 0
    if arr.ndim != 2 or arr.dtype != np.uint8 or gt.shape != arr.shape:
        raise ValueError("gray phải là mảng 2D uint8 cùng kích thước với gt_mask.")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size phải là số nguyên lẻ >= 3.")
    _, m_global = cv2.threshold(arr, 127, 255, cv2.THRESH_BINARY)
    _, m_otsu = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_adapt = cv2.adaptiveThreshold(
        arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize=block_size, C=c_offset
    )
    res: dict[str, dict[str, float]] = {}
    for name, m in [("global", m_global), ("otsu", m_otsu), ("adaptive", m_adapt)]:
        p = m > 0
        inter = int(np.logical_and(p, gt).sum())
        union = int(np.logical_or(p, gt).sum())
        denom = int(p.sum() + gt.sum())
        res[name] = {
            "iou": round(1.0 if union == 0 else inter / union, 4),
            "dice": round(1.0 if denom == 0 else (2.0 * inter) / denom, 4),
        }
    return res


def fixed_closing_and_tensor_masks(img_bgr: np.ndarray, raw_mask: np.ndarray) -> dict[str, object]:
    """Đóng mặt nạ với borderValue=0 và tạo đúng định dạng ảnh NCHW + mask BCE/CE."""
    arr = np.asarray(img_bgr)
    mask = np.asarray(raw_mask)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("img_bgr phải có shape (H, W, 3) kiểu uint8.")
    if mask.shape != arr.shape[:2]:
        raise ValueError("raw_mask phải có shape (H, W) khớp với img_bgr.")
    k = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, k, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    img_nchw = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32) / 255.0
    bce_mask = (closed > 0).astype(np.float32)[np.newaxis, np.newaxis, ...]
    ce_mask = (closed > 0).astype(np.int64)[np.newaxis, ...]
    return {
        "fg_pixels": int((closed > 0).sum()),
        "img_shape": tuple(img_nchw.shape),
        "bce_shape": tuple(bce_mask.shape),
        "ce_dtype": str(ce_mask.dtype),
    }


if __name__ == "__main__":
    yy, xx = np.mgrid[0:64, 0:64]
    gt_64 = np.zeros((64, 64), dtype=np.uint8)
    gt_64[16:24, 10:54] = 255
    gt_64[40:48, 12:52] = 255
    illum = 30.0 + 150.0 * (xx / 63.0)
    gray_64 = np.clip(illum + np.where(gt_64 > 0, 65.0, 0.0), 0, 255).astype(np.uint8)
    print("ex2:", compare_threshold_methods(gray_64, gt_64, block_size=25, c_offset=-15))

    img_5_bgr = np.full((5, 5, 3), 120, dtype=np.uint8)
    hole_5x5 = np.zeros((5, 5), dtype=np.uint8)
    hole_5x5[1:4, 1:4] = 255
    hole_5x5[2, 2] = 0
    print("ex3:", fixed_closing_and_tensor_masks(img_5_bgr, hole_5x5))
