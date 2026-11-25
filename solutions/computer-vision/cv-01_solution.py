"""Lời giải bài tập CV-01: Chuyển đổi BGR uint8 sang tensor NCHW và cắt ROI an toàn kèm độ chói BT.601."""

from __future__ import annotations

import numpy as np


def bgr_uint8_to_nchw_tensor(
    img_bgr: np.ndarray,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Chuyển ảnh (H, W, 3) uint8 hệ BGR sang tensor (1, 3, H, W) float32 hệ RGB đã chuẩn hóa."""
    arr = np.asarray(img_bgr)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] != 3:
        raise ValueError("img_bgr phải là mảng 3 chiều có shape (H, W, 3) với H >= 1, W >= 1.")
    if arr.dtype != np.uint8:
        raise ValueError("img_bgr phải có kiểu dữ liệu np.uint8 trong đoạn [0, 255].")

    # Đảo thứ tự kênh từ BGR sang RGB rồi chuyển layout từ (H, W, C) sang (1, C, H, W)
    img_rgb = arr[:, :, ::-1]
    tensor = np.transpose(img_rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32) / 255.0

    if (mean is None) != (std is None):
        raise ValueError("Phải cung cấp đồng thời cả mean và std hoặc cùng để None.")
    if mean is not None and std is not None:
        mean_arr = np.asarray(mean, dtype=np.float32)
        std_arr = np.asarray(std, dtype=np.float32)
        if mean_arr.shape != (3,) or std_arr.shape != (3,) or np.any(std_arr <= 0.0):
            raise ValueError("mean và std phải có 3 phần tử và mọi giá trị std phải > 0.")
        tensor = (tensor - mean_arr.reshape(1, 3, 1, 1)) / std_arr.reshape(1, 3, 1, 1)

    return tensor.astype(np.float32, copy=False)


def extract_safe_roi_and_luma(
    img_rgb: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> tuple[np.ndarray, float]:
    """Cắt vùng ảnh ROI độc lập bộ nhớ theo (x1, y1, x2, y2) và tính độ chói trung bình BT.601."""
    arr = np.asarray(img_rgb)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] != 3:
        raise ValueError("img_rgb phải là mảng 3 chiều có shape (H, W, 3).")
    if arr.dtype != np.uint8:
        raise ValueError("img_rgb phải có kiểu dữ liệu np.uint8.")

    h, w, _ = arr.shape
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError("Tọa độ ROI phải thỏa 0 <= x1 < x2 <= W và 0 <= y1 < y2 <= H.")

    # Tạo bản sao độc lập để việc chỉnh sửa ROI không làm biến đổi ảnh gốc
    roi_copy = arr[y1:y2, x1:x2].copy()
    roi_f = roi_copy.astype(np.float64)
    luma = 0.299 * roi_f[:, :, 0] + 0.587 * roi_f[:, :, 1] + 0.114 * roi_f[:, :, 2]
    return roi_copy, float(np.mean(luma))


if __name__ == "__main__":
    img_bgr_sample = np.zeros((5, 5, 3), dtype=np.uint8)
    img_bgr_sample[:, :] = [200, 60, 20]
    img_bgr_sample[1:4, 1:4] = [20, 40, 220]

    tensor_01 = bgr_uint8_to_nchw_tensor(img_bgr_sample)
    ch_means = [round(float(m), 4) for m in tensor_01.mean(axis=(0, 2, 3))]
    print(f"Tensor shape={tensor_01.shape}, dtype={tensor_01.dtype}, RGB means={ch_means}")

    tensor_norm = bgr_uint8_to_nchw_tensor(
        img_bgr_sample,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    )
    print(f"Normalized range=[{float(tensor_norm.min()):.4f}, {float(tensor_norm.max()):.4f}]")

    img_rgb_sample = img_bgr_sample[:, :, ::-1].copy()
    roi, mean_luma = extract_safe_roi_and_luma(img_rgb_sample, x1=1, y1=1, x2=4, y2=4)
    print(
        f"ROI shape={roi.shape}, shares_memory={np.shares_memory(img_rgb_sample, roi)}, "
        f"mean_luma={mean_luma:.2f}"
    )
