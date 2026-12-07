"""Lời giải bài tập CV-14: Tính chỉ số IoU, Dice, Pixel Accuracy và Soft Dice Loss cho phân vùng nhị phân."""

from __future__ import annotations

import numpy as np
import torch
import torchvision.models.detection as tv_det_models
import torchvision.models.segmentation as tv_seg_models


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Tính hàm Sigmoid ổn định số học trên mảng NumPy."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos_mask = z_arr >= 0
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z_arr[pos_mask]))
    exp_neg = np.exp(z_arr[~pos_mask])
    out[~pos_mask] = exp_neg / (1.0 + exp_neg)
    return out


def compute_segmentation_metrics(
    pred_probs: np.ndarray,
    target_mask: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, float | int]:
    """Tính TP, FP, FN, TN, Pixel Accuracy, IoU, Dice và Soft Dice từ bản đồ xác suất."""
    p = np.asarray(pred_probs, dtype=np.float64)
    y = np.asarray(target_mask, dtype=np.float64)
    if p.size == 0 or p.shape != y.shape:
        raise ValueError("pred_probs và target_mask phải có cùng kích thước khác rỗng.")
    if np.any((p < 0.0) | (p > 1.0)) or not np.all(np.isfinite(p)):
        raise ValueError("pred_probs phải chứa các giá trị hữu hạn trong [0, 1].")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("target_mask chỉ được chứa giá trị nhị phân {0, 1}.")
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold phải nằm trong khoảng mở (0, 1).")
    if eps < 0.0:
        raise ValueError("eps phải >= 0.")

    pred_bin = p >= threshold
    true_bin = y == 1.0
    tp = int(np.sum(pred_bin & true_bin))
    fp = int(np.sum(pred_bin & (~true_bin)))
    fn = int(np.sum((~pred_bin) & true_bin))
    tn = int(np.sum((~pred_bin) & (~true_bin)))

    total = tp + fp + fn + tn
    pixel_acc = (tp + tn) / total
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0
    denom_soft = float(np.sum(p) + np.sum(y)) + eps
    soft_dice = (2.0 * float(np.sum(p * y)) + eps) / denom_soft if denom_soft > 0.0 else 1.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pixel_acc": round(float(pixel_acc), 4),
        "iou": round(float(iou), 4),
        "dice": round(float(dice), 4),
        "soft_dice": round(float(soft_dice), 4),
    }


def soft_dice_loss(
    logits: np.ndarray,
    target_mask: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Tính Soft Dice Loss trực tiếp từ ma trận raw logits và mặt nạ nhị phân {0, 1}."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(target_mask, dtype=np.float64)
    if z.size == 0 or z.shape != y.shape:
        raise ValueError("logits và target_mask phải có cùng kích thước khác rỗng.")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits phải chứa giá trị hữu hạn.")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("target_mask chỉ được chứa giá trị nhị phân {0, 1}.")
    if eps < 0.0:
        raise ValueError("eps phải >= 0.")

    probs = _stable_sigmoid(z)
    inter = float(np.sum(probs * y))
    denom = float(np.sum(probs) + np.sum(y)) + eps
    dice = (2.0 * inter + eps) / denom if denom > 0.0 else 1.0
    return round(float(1.0 - dice), 4)


if __name__ == "__main__":
    y_true = np.zeros((5, 5), dtype=np.int64)
    y_true[1:4, 1:4] = 1

    p_hat = np.full((5, 5), 0.1, dtype=np.float64)
    p_hat[1:4, 1:4] = 0.8
    p_hat[3, 3] = 0.4
    p_hat[0, 1] = 0.7
    p_hat[0, 2] = 0.7
    p_hat[1, 0] = 0.7

    logits_sample = np.log(p_hat / (1.0 - p_hat))
    metrics = compute_segmentation_metrics(p_hat, y_true, threshold=0.5, eps=1e-6)
    loss_val = soft_dice_loss(logits_sample, y_true, eps=1e-6)

    print("metrics:", metrics)
    print("soft_dice_loss:", loss_val)


def compare_semantic_vs_instance_outputs(img_tensor_64: torch.Tensor) -> dict[str, object]:
    """Đối chiếu đầu ra dense map của DeepLabV3 (Semantic) với instance masks của Mask R-CNN."""
    sem_model = tv_seg_models.deeplabv3_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=3
    ).eval()
    inst_model = tv_det_models.maskrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=3, min_size=64, max_size=64
    ).eval()
    with torch.no_grad():
        sem_out = sem_model(img_tensor_64)["out"]
        inst_out = inst_model([img_tensor_64[0]])[0]
    return {
        "semantic_out_shape": tuple(sem_out.shape),
        "instance_keys": sorted(inst_out.keys()),
        "instance_masks_ndim": int(inst_out["masks"].ndim),
    }


def fixed_multiclass_miou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    num_classes: int = 3,
) -> dict[str, object]:
    """Tính mIoU đa lớp bỏ qua các lớp có union == 0 để tránh thổi phồng ảo chỉ số."""
    pred = np.asarray(pred_mask, dtype=np.int64)
    gt = np.asarray(gt_mask, dtype=np.int64)
    per_cls: dict[int, float] = {}
    valid_ious: list[float] = []
    for c in range(num_classes):
        inter = int(np.logical_and(pred == c, gt == c).sum())
        union = int(np.logical_or(pred == c, gt == c).sum())
        if union > 0:
            iou_c = inter / union
            per_cls[c] = round(float(iou_c), 4)
            valid_ious.append(iou_c)
    miou = round(float(np.mean(valid_ious)) if valid_ious else 0.0, 4)
    return {"present_class_iou": per_cls, "miou": miou}


if __name__ == "__main__":
    torch.manual_seed(42)
    probe_64 = torch.zeros((2, 3, 64, 64), dtype=torch.float32)
    print("ex2:", compare_semantic_vs_instance_outputs(probe_64))
    gt3 = np.array([[0, 0, 1], [0, 1, 1], [0, 0, 0]], dtype=np.int64)
    pr3 = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]], dtype=np.int64)
    print("ex3:", fixed_multiclass_miou(pr3, gt3, num_classes=3))
