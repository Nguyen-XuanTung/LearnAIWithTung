"""Lời giải bài tập CV-16: Chuẩn hóa ảnh BGR/RGB sang NCHW và tính IoU, Dice, BBox IoU."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn


def prepare_user_image_tensor(
    image_array: np.ndarray,
    is_bgr: bool = True,
    mean: tuple[float, float, float] | np.ndarray = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] | np.ndarray = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Chuyển ảnh (H, W, 3) uint8 (OpenCV BGR hoặc PIL RGB) sang tensor PyTorch (1, 3, H, W) float32."""
    arr = np.asarray(image_array)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] != 3:
        raise ValueError("image_array phải có dạng (H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError("image_array phải có kiểu uint8 trong đoạn [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    if mean_arr.shape != (3,) or std_arr.shape != (3,) or np.any(std_arr <= 0):
        raise ValueError("mean và std phải có dạng (3,) và mọi phần tử std > 0.")

    rgb = arr[..., ::-1] if is_bgr else arr
    rgb_float = rgb.astype(np.float32) / 255.0
    nchw = np.transpose(rgb_float, (2, 0, 1))[np.newaxis, ...]
    return (nchw - mean_arr.reshape(1, 3, 1, 1)) / std_arr.reshape(1, 3, 1, 1)


def _foreground_bbox(binary_mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(binary_mask)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _box_iou(box_a: tuple[int, int, int, int] | None, box_b: tuple[int, int, int, int] | None) -> float:
    if box_a is None and box_b is None:
        return 1.0
    if box_a is None or box_b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_segmentation_and_boxes(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    num_classes: int = 2,
) -> dict[str, object]:
    """Tính PixelAcc, IoU/Dice từng lớp, fg_mIoU, fg_mDice và Foreground BBox IoU."""
    pred = np.asarray(pred_mask)
    true = np.asarray(true_mask)
    if pred.ndim != 2 or pred.shape != true.shape or pred.size == 0:
        raise ValueError("pred_mask và true_mask phải là ma trận 2D cùng kích thước khác rỗng.")
    if not np.issubdtype(pred.dtype, np.integer) or not np.issubdtype(true.dtype, np.integer):
        raise ValueError("pred_mask và true_mask phải có kiểu số nguyên.")
    if isinstance(num_classes, bool) or not isinstance(num_classes, (int, np.integer)) or num_classes < 2:
        raise ValueError("num_classes phải >= 2.")
    if np.any(pred < 0) or np.any(pred >= num_classes) or np.any(true < 0) or np.any(true >= num_classes):
        raise ValueError("Giá trị nhãn trong mặt nạ phải nằm trong [0, num_classes - 1].")

    iou_per_class: list[float] = []
    dice_per_class: list[float] = []
    fg_ious: list[float] = []
    fg_dices: list[float] = []

    for c in range(num_classes):
        pred_c = pred == c
        true_c = true == c
        inter = int(np.logical_and(pred_c, true_c).sum())
        union = int(np.logical_or(pred_c, true_c).sum())
        denom_dice = int(pred_c.sum() + true_c.sum())
        iou = inter / union if union > 0 else 1.0
        dice = (2.0 * inter) / denom_dice if denom_dice > 0 else 1.0
        iou_per_class.append(round(float(iou), 4))
        dice_per_class.append(round(float(dice), 4))
        if c > 0 and union > 0:
            fg_ious.append(float(iou))
            fg_dices.append(float(dice))

    fg_miou = float(np.mean(fg_ious)) if fg_ious else 1.0
    fg_mdice = float(np.mean(fg_dices)) if fg_dices else 1.0
    pixel_acc = float(np.mean(pred == true))
    bbox_iou = _box_iou(_foreground_bbox(pred > 0), _foreground_bbox(true > 0))

    return {
        "pixel_acc": round(pixel_acc, 4),
        "iou_per_class": iou_per_class,
        "dice_per_class": dice_per_class,
        "fg_miou": round(fg_miou, 4),
        "fg_mdice": round(fg_mdice, 4),
        "fg_bbox_iou": round(bbox_iou, 4),
    }


if __name__ == "__main__":
    patch_bgr = np.full((5, 5, 3), fill_value=[80, 100, 120], dtype=np.uint8)
    patch_bgr[1:4, 1:4] = np.array([30, 180, 210], dtype=np.uint8)
    tensor_out = prepare_user_image_tensor(patch_bgr, is_bgr=True)

    gt = np.zeros((5, 5), dtype=np.int64)
    gt[1:4, 1:4] = 1
    pred = np.zeros((5, 5), dtype=np.int64)
    pred[2:5, 2:5] = 1
    metrics = evaluate_segmentation_and_boxes(pred, gt, num_classes=2)

    print("nchw_shape:", tensor_out.shape)
    print("center_rgb_norm:", [round(float(v), 4) for v in tensor_out[0, :, 2, 2]])
    print("metrics:", metrics)


def analyze_worst_confidence_and_cm(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    top_k: int = 2,
) -> dict[str, object]:
    """Lập Confusion Matrix bằng scikit-learn và lọc top_k mẫu dự đoán sai có độ tự tin cao nhất."""
    yt = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_pred_probs, dtype=np.float64)
    preds = np.argmax(probs, axis=1)
    cm = confusion_matrix(yt, preds, labels=list(range(probs.shape[1])))
    errors = []
    for i in range(len(yt)):
        if preds[i] != yt[i]:
            errors.append(
                {
                    "index": int(i),
                    "true": int(yt[i]),
                    "pred": int(preds[i]),
                    "conf": round(float(probs[i, preds[i]]), 4),
                }
            )
    errors.sort(key=lambda d: (-d["conf"], d["index"]))
    return {"confusion_matrix": cm.tolist(), "top_errors": errors[:top_k]}


def save_and_verify_state_dict(model: nn.Module, sample_x: torch.Tensor) -> dict[str, object]:
    """Lưu model.state_dict() bằng torch.save, nạp lại an toàn weights_only=True và đối chiếu đầu ra."""
    model.eval()
    with torch.no_grad():
        out_before = model(sample_x)
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt = Path(tmp_dir) / "weights.pt"
        torch.save(model.state_dict(), ckpt)
        clone = nn.Sequential(nn.Flatten(), nn.Linear(sample_x[0].numel(), out_before.shape[1]))
        clone.load_state_dict(torch.load(ckpt, weights_only=True))
        clone.eval()
        with torch.no_grad():
            out_after = clone(sample_x)
        max_diff = float(torch.max(torch.abs(out_before - out_after)).item())
        size_bytes = ckpt.stat().st_size
    return {"max_diff": max_diff, "ckpt_exists": size_bytes > 0}


if __name__ == "__main__":
    yt_ex2 = np.array([0, 1, 2, 1, 2], dtype=np.int64)
    pr_ex2 = np.array(
        [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8]]
    )
    print("ex2:", analyze_worst_confidence_and_cm(yt_ex2, pr_ex2, top_k=2))
    torch.manual_seed(42)
    toy = nn.Sequential(nn.Flatten(), nn.Linear(12, 3))
    print("ex3:", save_and_verify_state_dict(toy, torch.randn(2, 3, 2, 2)))
