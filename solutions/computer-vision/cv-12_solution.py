"""Lời giải bài tập CV-12: Cài đặt ma trận IoU, Class-aware NMS và đánh giá mAP bằng NumPy."""

from __future__ import annotations

import numpy as np
import torch
import torchvision.ops as tv_ops


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU (M, K) giữa hai tập hộp giới hạn định dạng xyxy."""
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 4 or b.ndim != 2 or b.shape[1] != 4:
        raise ValueError("boxes_a và boxes_b phải có shape (M, 4) và (K, 4).")
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union_area = area_a[:, None] + area_b[None, :] - inter_area

    return np.where(union_area > 0.0, inter_area / np.maximum(union_area, 1e-12), 0.0)


def class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
) -> np.ndarray:
    """Thực hiện Greedy NMS độc lập theo từng lớp và trả về chỉ số giữ lại theo score giảm dần."""
    b = np.asarray(boxes, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError("boxes phải có shape (N, 4).")
    if s.shape != (b.shape[0],) or lbl.shape != (b.shape[0],):
        raise ValueError("scores và labels phải là vector 1 chiều cùng chiều dài với boxes.")
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("iou_threshold phải nằm trong đoạn [0, 1].")
    if score_threshold < 0.0:
        raise ValueError("score_threshold phải >= 0.")

    valid_idx = np.where(s >= score_threshold)[0]
    if valid_idx.size == 0:
        return np.empty((0,), dtype=np.int64)

    kept_all: list[int] = []
    for cls_id in np.unique(lbl[valid_idx]):
        cls_idx = valid_idx[lbl[valid_idx] == cls_id]
        order = cls_idx[np.argsort(-s[cls_idx], kind="mergesort")]
        while order.size > 0:
            best = int(order[0])
            kept_all.append(best)
            if order.size == 1:
                break
            rest = order[1:]
            ious = compute_iou_matrix(b[best : best + 1], b[rest])[0]
            order = rest[ious <= iou_threshold]

    kept_arr = np.array(kept_all, dtype=np.int64)
    return kept_arr[np.argsort(-s[kept_arr], kind="mergesort")]


def _compute_ap_all_point(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Tính Average Precision bằng đường bao Precision đơn điệu giảm."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_map_single_threshold(
    predictions: list[dict[str, np.ndarray]],
    ground_truths: list[dict[str, np.ndarray]],
    num_classes: int,
    iou_threshold: float = 0.5,
) -> dict[str, object]:
    """Tính AP từng lớp và mAP tại một ngưỡng IoU xác định."""
    if len(predictions) != len(ground_truths):
        raise ValueError("Số lượng ảnh trong predictions và ground_truths phải bằng nhau.")
    if num_classes < 1:
        raise ValueError("num_classes phải >= 1.")
    if not (0.0 < iou_threshold <= 1.0):
        raise ValueError("iou_threshold phải nằm trong (0, 1].")

    ap_per_class: dict[int, float] = {}
    raw_aps: list[float] = []
    for cls_id in range(num_classes):
        gt_by_img: dict[int, np.ndarray] = {}
        matched_by_img: dict[int, np.ndarray] = {}
        total_gt = 0

        for img_id, gt in enumerate(ground_truths):
            mask = np.asarray(gt["labels"], dtype=np.int64) == cls_id
            cls_boxes = np.asarray(gt["boxes"], dtype=np.float64)[mask]
            gt_by_img[img_id] = cls_boxes
            matched_by_img[img_id] = np.zeros(cls_boxes.shape[0], dtype=bool)
            total_gt += int(cls_boxes.shape[0])

        flat_preds: list[tuple[float, int, np.ndarray]] = []
        for img_id, pred in enumerate(predictions):
            mask = np.asarray(pred["labels"], dtype=np.int64) == cls_id
            p_boxes = np.asarray(pred["boxes"], dtype=np.float64)[mask]
            p_scores = np.asarray(pred["scores"], dtype=np.float64)[mask]
            for box, sc in zip(p_boxes, p_scores):
                flat_preds.append((float(sc), img_id, box))

        flat_preds.sort(key=lambda item: -item[0])

        if total_gt == 0:
            raw_aps.append(0.0)
            ap_per_class[cls_id] = 0.0
            continue

        tp = np.zeros(len(flat_preds), dtype=np.float64)
        fp = np.zeros(len(flat_preds), dtype=np.float64)
        for k_idx, (_, img_id, p_box) in enumerate(flat_preds):
            gt_boxes = gt_by_img[img_id]
            if gt_boxes.shape[0] == 0:
                fp[k_idx] = 1.0
                continue
            ious = compute_iou_matrix(p_box[np.newaxis, :], gt_boxes)[0]
            unmatched_ious = np.where(matched_by_img[img_id], -1.0, ious)
            best_gt = int(np.argmax(unmatched_ious))
            if unmatched_ious[best_gt] >= iou_threshold:
                tp[k_idx] = 1.0
                matched_by_img[img_id][best_gt] = True
            else:
                fp[k_idx] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / total_gt
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        raw_ap = _compute_ap_all_point(recalls, precisions)
        raw_aps.append(raw_ap)
        ap_per_class[cls_id] = round(raw_ap, 4)

    mean_ap = round(float(np.mean(raw_aps)), 4)
    return {"ap_per_class": ap_per_class, "map": mean_ap}


if __name__ == "__main__":
    boxes_nms = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 12.0, 52.0, 52.0],
            [14.0, 14.0, 54.0, 54.0],
            [30.0, 10.0, 70.0, 50.0],
            [32.0, 12.0, 72.0, 52.0],
        ],
        dtype=np.float64,
    )
    scores_nms = np.array([0.90, 0.75, 0.60, 0.55, 0.40], dtype=np.float64)
    labels_nms = np.array([0, 0, 1, 0, 0], dtype=np.int64)
    kept = class_aware_nms(boxes_nms, scores_nms, labels_nms, iou_threshold=0.5)
    print("kept_indices:", kept.tolist())

    gts_sample = [
        {"boxes": np.array([[10.0, 10.0, 30.0, 30.0], [40.0, 40.0, 60.0, 60.0]]), "labels": np.array([0, 1])},
        {"boxes": np.array([[15.0, 15.0, 35.0, 35.0], [35.0, 15.0, 55.0, 35.0]]), "labels": np.array([0, 0])},
        {"boxes": np.array([[20.0, 20.0, 40.0, 40.0]]), "labels": np.array([1])},
    ]
    preds_sample = [
        {
            "boxes": np.array([[10.0, 10.0, 30.0, 30.0], [12.0, 12.0, 32.0, 32.0], [42.0, 40.0, 62.0, 60.0]]),
            "scores": np.array([0.95, 0.80, 0.85]),
            "labels": np.array([0, 0, 1]),
        },
        {
            "boxes": np.array([[15.0, 15.0, 35.0, 35.0], [0.0, 0.0, 10.0, 10.0]]),
            "scores": np.array([0.60, 0.50]),
            "labels": np.array([0, 0]),
        },
        {
            "boxes": np.array([[22.0, 22.0, 42.0, 42.0], [20.0, 20.0, 40.0, 40.0]]),
            "scores": np.array([0.70, 0.40]),
            "labels": np.array([1, 0]),
        },
    ]
    report_50 = evaluate_map_single_threshold(preds_sample, gts_sample, num_classes=2, iou_threshold=0.5)
    report_75 = evaluate_map_single_threshold(preds_sample, gts_sample, num_classes=2, iou_threshold=0.75)
    print("mAP@0.50:", report_50)
    print("mAP@0.75:", report_75)


def verify_nms_with_torchvision(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict[str, list[int]]:
    """Đối chiếu trực tiếp torchvision.ops.nms (agnostic) với torchvision.ops.batched_nms (class-aware)."""
    bt = torch.tensor(boxes, dtype=torch.float32)
    st = torch.tensor(scores, dtype=torch.float32)
    lt = torch.tensor(labels, dtype=torch.int64)
    agnostic_keep = tv_ops.nms(bt, st, iou_threshold=iou_threshold).tolist()
    aware_keep = tv_ops.batched_nms(bt, st, lt, iou_threshold=iou_threshold).tolist()
    return {"agnostic_keep": agnostic_keep, "class_aware_keep": aware_keep}


def convert_yolo_cxcywh_to_pixel_xyxy(
    boxes_cxcywh: np.ndarray,
    img_w: float,
    img_h: float,
) -> np.ndarray:
    """Quy đổi hộp [cx, cy, w, h] chuẩn hóa [0, 1] sang pixel xyxy kẹp gọn trong [0, W] x [0, H]."""
    arr = np.asarray(boxes_cxcywh, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4 or img_w <= 0 or img_h <= 0:
        raise ValueError("boxes_cxcywh phải có shape (N, 4) và img_w, img_h > 0.")
    cx = arr[:, 0] * img_w
    cy = arr[:, 1] * img_h
    bw = arr[:, 2] * img_w
    bh = arr[:, 3] * img_h
    x1 = np.clip(cx - 0.5 * bw, 0.0, img_w)
    y1 = np.clip(cy - 0.5 * bh, 0.0, img_h)
    x2 = np.clip(cx + 0.5 * bw, 0.0, img_w)
    y2 = np.clip(cy + 0.5 * bh, 0.0, img_h)
    return np.round(np.stack([x1, y1, x2, y2], axis=1), 2)


if __name__ == "__main__":
    print("ex2:", verify_nms_with_torchvision(boxes_nms, scores_nms, labels_nms, iou_threshold=0.5))
    yolo_boxes = np.array([[0.5, 0.5, 0.4, 0.5], [0.1, 0.1, 0.3, 0.3]], dtype=np.float64)
    print("ex3:", convert_yolo_cxcywh_to_pixel_xyxy(yolo_boxes, 100.0, 80.0).tolist())
