"""Lời giải bài tập CV-13: Mã hóa Anchor Box và Khớp cặp song ánh DETR."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torchvision.models.detection as tv_det


def encode_anchor_targets(
    anchors_xyxy: np.ndarray,
    gt_xyxy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính IoU và mã hóa độ lệch (tx, ty, tw, th) từ tập Anchor tới hộp thật gt_xyxy."""
    anchors = np.asarray(anchors_xyxy, dtype=np.float64)
    gt = np.asarray(gt_xyxy, dtype=np.float64)

    if anchors.ndim == 1:
        anchors = anchors[np.newaxis, :]
    if anchors.ndim != 2 or anchors.shape[0] == 0 or anchors.shape[1] != 4:
        raise ValueError("anchors_xyxy phải có dạng (A, 4) với A >= 1.")
    if gt.shape != (4,):
        raise ValueError("gt_xyxy phải có dạng (4,).")

    wa = anchors[:, 2] - anchors[:, 0]
    ha = anchors[:, 3] - anchors[:, 1]
    wg = gt[2] - gt[0]
    hg = gt[3] - gt[1]
    if np.any(wa <= 0) or np.any(ha <= 0) or wg <= 0 or hg <= 0:
        raise ValueError("Mọi hộp phải thỏa mãn x2 > x1 và y2 > y1.")

    cxa = anchors[:, 0] + 0.5 * wa
    cya = anchors[:, 1] + 0.5 * ha
    cxg = gt[0] + 0.5 * wg
    cyg = gt[1] + 0.5 * hg

    tx = (cxg - cxa) / wa
    ty = (cyg - cya) / ha
    tw = np.log(wg / wa)
    th = np.log(hg / ha)
    deltas = np.stack([tx, ty, tw, th], axis=-1)

    ix1 = np.maximum(anchors[:, 0], gt[0])
    iy1 = np.maximum(anchors[:, 1], gt[1])
    ix2 = np.minimum(anchors[:, 2], gt[2])
    iy2 = np.minimum(anchors[:, 3], gt[3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    union = wa * ha + wg * hg - inter
    ious = np.where(union > 0.0, inter / union, 0.0)
    return deltas, ious


def _xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return np.stack([cx, cy, w, h], axis=-1)


def _giou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    n, m = boxes_a.shape[0], boxes_b.shape[0]
    giou = np.zeros((n, m), dtype=np.float64)
    for i in range(n):
        for j in range(m):
            ix1 = max(boxes_a[i, 0], boxes_b[j, 0])
            iy1 = max(boxes_a[i, 1], boxes_b[j, 1])
            ix2 = min(boxes_a[i, 2], boxes_b[j, 2])
            iy2 = min(boxes_a[i, 3], boxes_b[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = max(0.0, boxes_a[i, 2] - boxes_a[i, 0]) * max(0.0, boxes_a[i, 3] - boxes_a[i, 1])
            area_b = max(0.0, boxes_b[j, 2] - boxes_b[j, 0]) * max(0.0, boxes_b[j, 3] - boxes_b[j, 1])
            union = area_a + area_b - inter
            iou = inter / union if union > 0.0 else 0.0

            cx1 = min(boxes_a[i, 0], boxes_b[j, 0])
            cy1 = min(boxes_a[i, 1], boxes_b[j, 1])
            cx2 = max(boxes_a[i, 2], boxes_b[j, 2])
            cy2 = max(boxes_a[i, 3], boxes_b[j, 3])
            area_c = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
            giou[i, j] = iou - ((area_c - union) / area_c if area_c > 0.0 else 0.0)
    return giou


def detr_bipartite_match(
    pred_probs: np.ndarray,
    pred_boxes_xyxy: np.ndarray,
    gt_labels: np.ndarray,
    gt_boxes_xyxy: np.ndarray,
    lambda_cls: float = 1.0,
    lambda_l1: float = 5.0,
    lambda_giou: float = 2.0,
) -> dict[str, object]:
    """Khớp cặp song ánh tối ưu giữa N_q Object Queries và M hộp thật bằng thuật toán Hungary."""
    probs = np.asarray(pred_probs, dtype=np.float64)
    pb = np.asarray(pred_boxes_xyxy, dtype=np.float64)
    gl = np.asarray(gt_labels, dtype=np.int64)
    gb = np.asarray(gt_boxes_xyxy, dtype=np.float64)

    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] < 2:
        raise ValueError("pred_probs phải có dạng (N_q, K + 1) với N_q >= 1 và K >= 1.")
    n_q, n_cls_total = probs.shape
    if pb.shape != (n_q, 4):
        raise ValueError("pred_boxes_xyxy phải có dạng (N_q, 4).")
    if gl.ndim != 1 or gb.ndim != 2 or gb.shape != (gl.shape[0], 4):
        raise ValueError("gt_labels phải có dạng (M,) và gt_boxes_xyxy phải có dạng (M, 4).")
    if gl.shape[0] > n_q:
        raise ValueError("Số lượng vật thể thật M không được vượt quá số lượng queries N_q.")
    if np.any(gl < 0) or np.any(gl >= n_cls_total - 1):
        raise ValueError("gt_labels phải nằm trong [0, K - 1] (không gồm lớp no-object).")
    if np.any(pb[:, 2] <= pb[:, 0]) or np.any(pb[:, 3] <= pb[:, 1]):
        raise ValueError("pred_boxes_xyxy phải thỏa mãn x2 > x1 và y2 > y1.")
    if np.any(gb[:, 2] <= gb[:, 0]) or np.any(gb[:, 3] <= gb[:, 1]):
        raise ValueError("gt_boxes_xyxy phải thỏa mãn x2 > x1 và y2 > y1.")

    if gl.shape[0] == 0:
        return {"pairs": [], "unmatched_queries": list(range(n_q)), "total_cost": 0.0}

    pb_cxcywh = _xyxy_to_cxcywh(pb)
    gb_cxcywh = _xyxy_to_cxcywh(gb)
    cost_cls = -probs[:, gl]
    cost_l1 = np.sum(np.abs(pb_cxcywh[:, np.newaxis, :] - gb_cxcywh[np.newaxis, :, :]), axis=-1)
    giou_mat = _giou_matrix(pb, gb)
    cost_matrix = lambda_cls * cost_cls + lambda_l1 * cost_l1 + lambda_giou * (1.0 - giou_mat)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched = set(row_ind.tolist())
    unmatched = [q for q in range(n_q) if q not in matched]
    total_cost = float(cost_matrix[row_ind, col_ind].sum())

    return {
        "pairs": [(int(r), int(c)) for r, c in zip(row_ind, col_ind)],
        "unmatched_queries": unmatched,
        "total_cost": round(total_cost, 4),
    }


if __name__ == "__main__":
    anchors_sample = np.array([[24.0, 24.0, 56.0, 56.0], [8.0, 8.0, 40.0, 40.0]], dtype=np.float64)
    gt_sample = np.array([28.0, 20.0, 60.0, 52.0], dtype=np.float64)
    deltas_out, ious_out = encode_anchor_targets(anchors_sample, gt_sample)

    probs_sample = np.array([[0.70, 0.20, 0.10], [0.15, 0.75, 0.10], [0.10, 0.10, 0.80]], dtype=np.float64)
    pboxes_sample = np.array([[0.22, 0.20, 0.42, 0.40], [0.50, 0.50, 0.80, 0.80], [0.10, 0.10, 0.20, 0.20]], dtype=np.float64)
    glabels_sample = np.array([0, 1], dtype=np.int64)
    gboxes_sample = np.array([[0.20, 0.20, 0.40, 0.40], [0.55, 0.50, 0.85, 0.80]], dtype=np.float64)
    match_out = detr_bipartite_match(probs_sample, pboxes_sample, glabels_sample, gboxes_sample)

    print("ious:", [round(float(v), 4) for v in ious_out])
    print("anchor0_deltas:", [round(float(v), 4) for v in deltas_out[0]])
    print("match_pairs:", match_out["pairs"])
    print("unmatched_queries:", match_out["unmatched_queries"])
    print("total_cost:", match_out["total_cost"])


def inspect_fasterrcnn_offline(img_bgr: np.ndarray, score_thresh: float = 0.5) -> dict[str, object]:
    """Chuyển BGR->RGB [0, 1] và kiểm tra cấu trúc dict boxes/labels/scores của Faster R-CNN (weights=None)."""
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
        raise ValueError("img_bgr phải có dạng (H, W, 3) kiểu uint8.")
    rgb_chw = np.transpose(img_bgr[..., ::-1].astype(np.float32) / 255.0, (2, 0, 1))
    tensor_img = torch.from_numpy(rgb_chw)
    model = tv_det.fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=3, min_size=128, max_size=128
    ).eval()
    with torch.no_grad():
        out = model([tensor_img])[0]
    keep = out["scores"] >= score_thresh
    return {
        "keys": sorted(out.keys()),
        "boxes_shape": tuple(out["boxes"].shape),
        "n_above_thresh": int(keep.sum().item()),
    }


def decode_yolo_grid_cell(
    gx: int,
    gy: int,
    stride: float,
    raw_tx: float,
    raw_ty: float,
    raw_tw: float,
    raw_th: float,
) -> list[float]:
    """Sửa lỗi giải mã YOLO: áp sigmoid cho offset tâm trong ô (gx, gy) và exp cho chiều rộng/cao."""
    dx = 1.0 / (1.0 + float(np.exp(-raw_tx)))
    dy = 1.0 / (1.0 + float(np.exp(-raw_ty)))
    cx = (gx + dx) * stride
    cy = (gy + dy) * stride
    bw = float(np.exp(raw_tw)) * stride
    bh = float(np.exp(raw_th)) * stride
    return [round(v, 3) for v in (cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh)]


if __name__ == "__main__":
    dummy_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    print("ex2:", inspect_fasterrcnn_offline(dummy_bgr, score_thresh=0.5))
    print("ex3_xyxy:", decode_yolo_grid_cell(2, 2, 16.0, 0.0, 0.0, 0.0, 0.0))
