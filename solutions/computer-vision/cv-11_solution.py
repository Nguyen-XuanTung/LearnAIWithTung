"""Lời giải bài tập CV-11: Lật ngang kèm bounding box và CutMix với soft Cross-Entropy."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision.transforms import v2


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Tính Intersection over Union (IoU) giữa hai bounding box dạng (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    if ax2 < ax1 or ay2 < ay1 or bx2 < bx1 or by2 < by1:
        raise ValueError("Bounding box phải thỏa mãn x1 <= x2 và y1 <= y2.")

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter_area
    return round(float(inter_area / union), 4) if union > 0.0 else 0.0


def horizontal_flip_with_bbox(
    image_hwc: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Lật ngang ảnh (H, W, C) và cập nhật tọa độ bounding box (x1, y1, x2, y2)."""
    arr = np.asarray(image_hwc)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0:
        raise ValueError("image_hwc phải là mảng 3 chiều (H, W, C) khác rỗng.")

    height, width, _ = arr.shape
    if len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy phải gồm đúng 4 giá trị (x1, y1, x2, y2).")
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    if not (0.0 <= x1 < x2 <= float(width)) or not (0.0 <= y1 < y2 <= float(height)):
        raise ValueError("Tọa độ bounding box nằm ngoài biên ảnh hoặc không hợp lệ.")

    flipped_img = arr[:, ::-1, :].copy()
    flipped_box = (float(width) - x2, y1, float(width) - x1, y2)
    return flipped_img, flipped_box


def cutmix_and_soft_ce(
    img_a: np.ndarray,
    y_a_onehot: np.ndarray,
    img_b: np.ndarray,
    y_b_onehot: np.ndarray,
    cut_box_xyxy: tuple[int, int, int, int],
    logits: np.ndarray,
) -> dict[str, object]:
    """Áp dụng CutMix trên hai tensor (C, H, W), tính lại lam_adj và soft Cross-Entropy từ logits."""
    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b, dtype=np.float32)
    ya = np.asarray(y_a_onehot, dtype=np.float64)
    yb = np.asarray(y_b_onehot, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)

    if a.ndim != 3 or b.shape != a.shape:
        raise ValueError("img_a và img_b phải có cùng dạng (C, H, W).")
    _, height, width = a.shape
    if height == 0 or width == 0:
        raise ValueError("Chiều cao và chiều rộng ảnh phải > 0.")
    if ya.ndim != 1 or yb.shape != ya.shape or z.shape != ya.shape:
        raise ValueError("y_a_onehot, y_b_onehot và logits phải là vector 1D cùng số lớp K.")
    if len(cut_box_xyxy) != 4:
        raise ValueError("cut_box_xyxy phải gồm 4 số nguyên (x1, y1, x2, y2).")

    x1, y1, x2, y2 = (int(v) for v in cut_box_xyxy)
    if x2 < x1 or y2 < y1:
        raise ValueError("Vùng cắt cut_box_xyxy không hợp lệ (x2 < x1 hoặc y2 < y1).")
    x1_c, x2_c = max(0, min(width, x1)), max(0, min(width, x2))
    y1_c, y2_c = max(0, min(height, y1)), max(0, min(height, y2))

    mixed_x = a.copy()
    mixed_x[:, y1_c:y2_c, x1_c:x2_c] = b[:, y1_c:y2_c, x1_c:x2_c]

    cut_area = (x2_c - x1_c) * (y2_c - y1_c)
    lam_adj = 1.0 - float(cut_area) / float(height * width)
    mixed_y = lam_adj * ya + (1.0 - lam_adj) * yb

    shifted = z - np.max(z)
    log_probs = shifted - np.log(np.sum(np.exp(shifted)))
    soft_ce = float(-np.sum(mixed_y * log_probs))

    return {
        "mixed_x": mixed_x,
        "lam_adj": round(lam_adj, 4),
        "mixed_y": [round(float(v), 4) for v in mixed_y],
        "soft_ce": round(soft_ce, 4),
    }


if __name__ == "__main__":
    patch_bgr = np.full((5, 5, 3), fill_value=[51, 102, 204], dtype=np.uint8)
    bbox_orig = (0.0, 1.0, 3.0, 4.0)
    patch_bgr[1:4, 0:3] = np.array([204, 51, 102], dtype=np.uint8)

    flipped_patch, bbox_flipped = horizontal_flip_with_bbox(patch_bgr, bbox_orig)
    iou_forgot = compute_iou(bbox_orig, bbox_flipped)
    iou_updated = compute_iou(bbox_flipped, (2.0, 1.0, 5.0, 4.0))

    img_a = np.broadcast_to(np.array([0.8, 0.4, 0.2], dtype=np.float32)[:, None, None], (3, 5, 5)).copy()
    img_b = np.broadcast_to(np.array([0.4, 0.2, 0.8], dtype=np.float32)[:, None, None], (3, 5, 5)).copy()
    ya = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    yb = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    logits = np.array([2.0, 1.0, 0.0], dtype=np.float64)

    res = cutmix_and_soft_ce(img_a, ya, img_b, yb, (1, 1, 4, 3), logits)
    print("bbox_flipped:", bbox_flipped)
    print("iou_forgot_vs_updated:", iou_forgot, iou_updated)
    print("flipped_pixel_2_4_bgr:", flipped_patch[2, 4].tolist())
    print("lam_adj:", res["lam_adj"])
    print("mixed_y:", res["mixed_y"])
    print("soft_ce:", res["soft_ce"])


def build_train_and_eval_v2_pipelines(
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    size: tuple[int, int] = (32, 32),
) -> tuple[v2.Compose, v2.Compose]:
    """Tạo train_tf (có tăng cường ngẫu nhiên) và eval_tf (tất định hoàn toàn)."""
    train_tf = v2.Compose(
        [
            v2.Resize(size, antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    eval_tf = v2.Compose(
        [
            v2.Resize(size, antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return train_tf, eval_tf


def sync_resize_image_and_mask(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    target_wh: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Chuyển BGR->RGB, resize ảnh bằng INTER_LINEAR nhưng bắt buộc resize mask bằng INTER_NEAREST."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, target_wh, interpolation=cv2.INTER_LINEAR)
    mask_resized = cv2.resize(mask.astype(np.uint8), target_wh, interpolation=cv2.INTER_NEAREST)
    return img_resized, mask_resized


if __name__ == "__main__":
    tr_tf, ev_tf = build_train_and_eval_v2_pipelines()
    sample_rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    e1, e2 = ev_tf(sample_rgb), ev_tf(sample_rgb)
    print("ex2_eval_deterministic:", bool(torch.equal(e1, e2)), "eval_shape:", tuple(e1.shape))

    m4 = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [0, 0, 2, 2], [0, 0, 2, 2]], dtype=np.uint8)
    b4 = np.zeros((4, 4, 3), dtype=np.uint8)
    r_img, r_mask = sync_resize_image_and_mask(b4, m4, (5, 5))
    print("ex3_mask_labels:", np.unique(r_mask).tolist(), "img_shape:", r_img.shape)
