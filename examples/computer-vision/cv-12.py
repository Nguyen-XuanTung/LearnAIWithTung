"""CV-12: Nền tảng Object Detection: IoU, NMS và mAP."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.ops as tv_ops

SEED = 42
CLASS_NAMES = ["red_circle", "green_square"]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: bbox_bgr_rgb_prep | Chuẩn hóa ảnh OpenCV BGR sang PyTorch RGB và chuyển đổi Bounding Box ===
def bgr_uint8_to_nchw_float32(
    images_bgr: np.ndarray,
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0),
    std: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang tensor PyTorch RGB (N, 3, H, W) float32."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0 or arr.shape[-1] != 3:
        raise ValueError("images_bgr phải có shape (H, W, 3) hoặc (N, H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError("images_bgr phải có kiểu uint8 trong đoạn [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    if mean_arr.shape != (1, 3, 1, 1) or std_arr.shape != (1, 3, 1, 1) or np.any(std_arr <= 0):
        raise ValueError("mean và std phải có 3 phần tử và mọi giá trị std > 0.")

    rgb_batch = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in arr], axis=0)
    rgb_float = rgb_batch.astype(np.float32) / 255.0
    nchw = np.transpose(rgb_float, (0, 3, 1, 2))
    return (nchw - mean_arr) / std_arr


def convert_bbox_format(
    boxes: np.ndarray,
    src_fmt: str,
    dst_fmt: str,
    img_width: float | None = None,
    img_height: float | None = None,
    normalized: bool = False,
) -> np.ndarray:
    """Chuyển đổi tọa độ hộp giữa 'xyxy', 'xywh' và 'cxcywh' (normalized=True áp dụng cho 'cxcywh')."""
    arr = np.asarray(boxes, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("boxes phải có dạng (4,) hoặc (N, 4).")

    valid_fmts = {"xyxy", "xywh", "cxcywh"}
    if src_fmt not in valid_fmts or dst_fmt not in valid_fmts:
        raise ValueError("Định dạng phải thuộc {'xyxy', 'xywh', 'cxcywh'}.")

    work = arr.copy()
    if normalized:
        if img_width is None or img_height is None or img_width <= 0 or img_height <= 0:
            raise ValueError("Cần cung cấp img_width > 0 và img_height > 0 khi normalized=True.")
        if src_fmt == "cxcywh":
            work[:, [0, 2]] *= img_width
            work[:, [1, 3]] *= img_height

    if src_fmt == "xyxy":
        xyxy = work
    elif src_fmt == "xywh":
        xyxy = np.column_stack([work[:, 0], work[:, 1], work[:, 0] + work[:, 2], work[:, 1] + work[:, 3]])
    else:  # cxcywh
        half_w = work[:, 2] / 2.0
        half_h = work[:, 3] / 2.0
        xyxy = np.column_stack([work[:, 0] - half_w, work[:, 1] - half_h, work[:, 0] + half_w, work[:, 1] + half_h])

    if dst_fmt == "xyxy":
        out = xyxy
    elif dst_fmt == "xywh":
        out = np.column_stack([xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]])
    else:  # cxcywh
        w = xyxy[:, 2] - xyxy[:, 0]
        h = xyxy[:, 3] - xyxy[:, 1]
        cx = xyxy[:, 0] + w / 2.0
        cy = xyxy[:, 1] + h / 2.0
        out = np.column_stack([cx, cy, w, h])
        if normalized:
            out[:, [0, 2]] /= img_width
            out[:, [1, 3]] /= img_height

    return out[0] if single else out


def demo_5x5_and_bbox_coords() -> None:
    """Minh họa ảnh 5x5 OpenCV BGR -> PyTorch RGB, cắt ROI theo xyxy và tính IoU/Dice."""
    print("=== 1. Ảnh 5x5 BGR->RGB, chuyển đổi Bounding Box và IoU cơ bản ===")
    patch_bgr = np.full((5, 5, 3), fill_value=[180, 70, 30], dtype=np.uint8)
    # Vật thể đỏ (BGR=[20, 40, 220]) nằm trong hộp xyxy=[1, 1, 4, 4] (hàng 1..3, cột 1..3)
    gt_box = np.array([1.0, 1.0, 4.0, 4.0], dtype=np.float64)
    x1, y1, x2, y2 = [int(v) for v in gt_box]
    patch_bgr[y1:y2, x1:x2] = np.array([20, 40, 220], dtype=np.uint8)

    roi_bgr = patch_bgr[y1:y2, x1:x2]
    tensor_01 = bgr_uint8_to_nchw_float32(patch_bgr)
    tensor_imgnet = bgr_uint8_to_nchw_float32(
        patch_bgr, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )

    print(
        f"5x5 BGR shape={patch_bgr.shape}, dtype={patch_bgr.dtype} | "
        f"ROI [y1:y2, x1:x2] shape={roi_bgr.shape} | pixel(2,2) BGR={patch_bgr[2, 2].tolist()}"
    )
    print(
        f"PyTorch RGB shape={tensor_01.shape}, dtype={tensor_01.dtype} | "
        f"pixel(2,2) [0,1]={[round(float(v), 4) for v in tensor_01[0, :, 2, 2]]} | "
        f"ImageNet norm={[round(float(v), 4) for v in tensor_imgnet[0, :, 2, 2]]}"
    )

    xywh_box = convert_bbox_format(gt_box, "xyxy", "xywh")
    cxcywh_norm = convert_bbox_format(gt_box, "xyxy", "cxcywh", img_width=5.0, img_height=5.0, normalized=True)
    print(f"Box xyxy={gt_box.tolist()} -> xywh={xywh_box.tolist()} -> cxcywh_norm={cxcywh_norm.tolist()}")

    # Đối chiếu IoU trên hộp 5x5 và trên cấu hình mặc định của Playground (boxA, boxB)
    pred_box = np.array([2.0, 1.0, 5.0, 4.0], dtype=np.float64)
    iou_5x5 = float(compute_iou_matrix(gt_box[np.newaxis, :], pred_box[np.newaxis, :])[0, 0])
    gt_mask = np.zeros((5, 5), dtype=bool)
    pred_mask = np.zeros((5, 5), dtype=bool)
    gt_mask[1:4, 1:4] = True
    pred_mask[1:4, 2:5] = True
    inter_px = int(np.sum(gt_mask & pred_mask))
    union_px = int(np.sum(gt_mask | pred_mask))
    dice_5x5 = 2.0 * inter_px / (int(np.sum(gt_mask)) + int(np.sum(pred_mask)))

    pg_a = np.array([[30.0, 30.0, 130.0, 130.0]])
    pg_b = np.array([[55.0, 55.0, 155.0, 155.0]])
    iou_pg = float(compute_iou_matrix(pg_a, pg_b)[0, 0])
    print(f"5x5 IoU={iou_5x5:.4f} (mask {inter_px}/{union_px}), Dice={dice_5x5:.4f} | Playground default IoU={iou_pg:.4f}")


# === SNIPPET: iou_and_nms_from_scratch | Cài đặt ma trận IoU và thuật toán Greedy NMS theo lớp ===
def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU (M, K) giữa M hộp boxes_a và K hộp boxes_b định dạng xyxy."""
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


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """Thuật toán Greedy NMS chuẩn (loại bỏ hộp có IoU > iou_threshold)."""
    b = np.asarray(boxes, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError("boxes phải có shape (N, 4).")
    if s.shape != (b.shape[0],):
        raise ValueError("scores phải là vector 1 chiều cùng số lượng hộp với boxes.")
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("iou_threshold phải nằm trong [0, 1].")
    if b.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    order = np.argsort(-s, kind="mergesort")
    kept: list[int] = []
    while order.size > 0:
        best_idx = int(order[0])
        kept.append(best_idx)
        if order.size == 1:
            break
        rest = order[1:]
        ious = compute_iou_matrix(b[best_idx : best_idx + 1], b[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.array(kept, dtype=np.int64)


def class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
) -> np.ndarray:
    """Chạy NMS độc lập cho từng lớp và trả về chỉ số giữ lại theo score giảm dần."""
    b = np.asarray(boxes, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)
    if b.ndim != 2 or b.shape[1] != 4 or s.shape != (b.shape[0],) or lbl.shape != (b.shape[0],):
        raise ValueError("boxes (N, 4), scores (N,), labels (N,) phải khớp kích thước.")

    valid_mask = s >= score_threshold
    valid_indices = np.where(valid_mask)[0]
    if valid_indices.size == 0:
        return np.empty((0,), dtype=np.int64)

    kept_all: list[int] = []
    for cls_id in np.unique(lbl[valid_indices]):
        cls_idx = valid_indices[lbl[valid_indices] == cls_id]
        keep_local = nms_numpy(b[cls_idx], s[cls_idx], iou_threshold=iou_threshold)
        kept_all.extend(cls_idx[keep_local].tolist())

    kept_arr = np.array(kept_all, dtype=np.int64)
    return kept_arr[np.argsort(-s[kept_arr], kind="mergesort")]


def verify_hand_worked_nms() -> None:
    """Đối chiếu ví dụ tính tay NMS 5 hộp với torchvision.ops.box_iou và batched_nms."""
    print("\n=== 2. Kiểm chứng ví dụ tính tay IoU và Class-aware NMS (5 hộp) ===")
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],  # Box 0: cls 0, score 0.90
            [12.0, 12.0, 52.0, 52.0],  # Box 1: cls 0, score 0.75 (trùng mạnh Box 0)
            [14.0, 14.0, 54.0, 54.0],  # Box 2: cls 1, score 0.60 (gần Box 0 nhưng khác lớp)
            [30.0, 10.0, 70.0, 50.0],  # Box 3: cls 0, score 0.55 (giao vừa Box 0)
            [32.0, 12.0, 72.0, 52.0],  # Box 4: cls 0, score 0.40 (trùng mạnh Box 3)
        ],
        dtype=np.float64,
    )
    scores = np.array([0.90, 0.75, 0.60, 0.55, 0.40], dtype=np.float64)
    labels = np.array([0, 0, 1, 0, 0], dtype=np.int64)

    iou_mat = compute_iou_matrix(boxes, boxes)
    tv_iou = tv_ops.box_iou(torch.from_numpy(boxes), torch.from_numpy(boxes)).numpy()
    max_diff = float(np.max(np.abs(iou_mat - tv_iou)))

    kept_agnostic = nms_numpy(boxes, scores, iou_threshold=0.5)
    kept_aware = class_aware_nms(boxes, scores, labels, iou_threshold=0.5)
    tv_kept = tv_ops.batched_nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(scores).float(),
        torch.from_numpy(labels),
        iou_threshold=0.5,
    ).numpy()

    print(f"IoU(Box0, Box1)={iou_mat[0, 1]:.4f}, IoU(Box0, Box2)={iou_mat[0, 2]:.4f}, IoU(Box0, Box3)={iou_mat[0, 3]:.4f}, IoU(Box3, Box4)={iou_mat[3, 4]:.4f}")
    print(f"Class-agnostic NMS giữ: {kept_agnostic.tolist()} | Class-aware NMS giữ: {kept_aware.tolist()}")
    print(f"Đối chiếu torchvision.ops: IoU max_diff={max_diff:.1e}, batched_nms khớp={np.array_equal(kept_aware, tv_kept)}")


# === SNIPPET: map_evaluation_handworked | Tính đường cong Precision-Recall, AP và mAP ===
def compute_ap_all_point(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Tính Average Precision theo đường bao đơn điệu giảm (VOC 2010+ / COCO)."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_map(
    predictions: list[dict[str, np.ndarray]],
    ground_truths: list[dict[str, np.ndarray]],
    num_classes: int,
    iou_thresholds: tuple[float, ...] = (0.5,),
) -> dict[str, object]:
    """Đánh giá AP từng lớp và mAP trên danh sách ảnh theo các ngưỡng IoU."""
    if len(predictions) != len(ground_truths):
        raise ValueError("Số lượng ảnh giữa predictions và ground_truths phải bằng nhau.")
    if num_classes < 1:
        raise ValueError("num_classes phải >= 1.")

    map_by_thresh: dict[float, float] = {}
    ap_table: dict[float, dict[int, float]] = {}
    logs_at_first_thresh: dict[int, list[dict[str, object]]] = {}

    for t_idx, iou_thr in enumerate(iou_thresholds):
        ap_per_class: dict[int, float] = {}
        for cls_id in range(num_classes):
            gt_by_img: dict[int, np.ndarray] = {}
            matched_by_img: dict[int, np.ndarray] = {}
            total_gt = 0

            for img_id, gt in enumerate(ground_truths):
                cls_mask = gt["labels"] == cls_id
                cls_boxes = np.asarray(gt["boxes"][cls_mask], dtype=np.float64)
                gt_by_img[img_id] = cls_boxes
                matched_by_img[img_id] = np.zeros(cls_boxes.shape[0], dtype=bool)
                total_gt += int(cls_boxes.shape[0])

            flat_preds: list[tuple[float, int, np.ndarray]] = []
            for img_id, pred in enumerate(predictions):
                cls_mask = pred["labels"] == cls_id
                p_boxes = np.asarray(pred["boxes"][cls_mask], dtype=np.float64)
                p_scores = np.asarray(pred["scores"][cls_mask], dtype=np.float64)
                for box, sc in zip(p_boxes, p_scores):
                    flat_preds.append((float(sc), img_id, box))

            flat_preds.sort(key=lambda item: -item[0])

            if total_gt == 0:
                ap_per_class[cls_id] = 0.0
                if t_idx == 0:
                    logs_at_first_thresh[cls_id] = []
                continue

            tp = np.zeros(len(flat_preds), dtype=np.float64)
            fp = np.zeros(len(flat_preds), dtype=np.float64)
            cls_logs: list[dict[str, object]] = []

            for k_idx, (sc, img_id, p_box) in enumerate(flat_preds):
                gt_boxes = gt_by_img[img_id]
                if gt_boxes.shape[0] == 0:
                    fp[k_idx] = 1.0
                    best_iou, status = 0.0, "FP (không có GT)"
                else:
                    ious = compute_iou_matrix(p_box[np.newaxis, :], gt_boxes)[0]
                    unmatched_ious = np.where(matched_by_img[img_id], -1.0, ious)
                    best_gt = int(np.argmax(unmatched_ious))
                    best_iou = float(unmatched_ious[best_gt])
                    if best_iou >= iou_thr:
                        tp[k_idx] = 1.0
                        matched_by_img[img_id][best_gt] = True
                        status = f"TP (GT#{best_gt})"
                    else:
                        fp[k_idx] = 1.0
                        best_any_gt = int(np.argmax(ious))
                        if ious[best_any_gt] >= iou_thr:
                            best_iou = float(ious[best_any_gt])
                            status = f"FP (trùng GT#{best_any_gt})"
                        else:
                            best_iou = float(ious[best_any_gt])
                            status = "FP (IoU thấp)"
                if t_idx == 0:
                    cls_logs.append({"img": img_id, "score": round(sc, 2), "best_iou": round(best_iou, 4), "status": status})

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recalls = cum_tp / total_gt
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            ap_per_class[cls_id] = compute_ap_all_point(recalls, precisions)

            if t_idx == 0:
                for idx_log, entry in enumerate(cls_logs):
                    entry["P"] = round(float(precisions[idx_log]), 4)
                    entry["R"] = round(float(recalls[idx_log]), 4)
                logs_at_first_thresh[cls_id] = cls_logs

        ap_table[float(iou_thr)] = ap_per_class
        map_by_thresh[float(iou_thr)] = float(np.mean(list(ap_per_class.values())))

    return {
        "map_by_thresh": map_by_thresh,
        "mean_map": float(np.mean(list(map_by_thresh.values()))),
        "ap_table": ap_table,
        "logs": logs_at_first_thresh,
    }


def verify_hand_worked_map() -> None:
    """Kiểm chứng ví dụ tính tay AP và mAP trên 3 ảnh, 2 lớp."""
    print("\n=== 3. Kiểm chứng ví dụ tính tay mAP trên 3 ảnh x 2 lớp ===")
    gts = [
        {"boxes": np.array([[10.0, 10.0, 30.0, 30.0], [40.0, 40.0, 60.0, 60.0]]), "labels": np.array([0, 1])},
        {"boxes": np.array([[15.0, 15.0, 35.0, 35.0], [35.0, 15.0, 55.0, 35.0]]), "labels": np.array([0, 0])},
        {"boxes": np.array([[20.0, 20.0, 40.0, 40.0]]), "labels": np.array([1])},
    ]
    preds = [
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

    res = evaluate_map(preds, gts, num_classes=2, iou_thresholds=(0.5, 0.75))
    for cls_id in (0, 1):
        print(f"Lớp {cls_id} ({CLASS_NAMES[cls_id]}) tại IoU=0.50 -> AP={res['ap_table'][0.5][cls_id]:.4f}:")
        for row in res["logs"][cls_id]:
            print(f"  img={row['img']} score={row['score']:.2f} iou={row['best_iou']:.4f} -> {row['status']} | P={row['P']:.4f}, R={row['R']:.4f}")
    print(f"mAP@0.50 = {res['map_by_thresh'][0.5]:.4f} | mAP@0.75 = {res['map_by_thresh'][0.75]:.4f}")


# === SNIPPET: synthetic_detector_pipeline | Benchmark đề xuất hộp dao động đa ảnh với NMS, mAP và bẫy BGR->RGB ===
def generate_detection_dataset(
    n_images: int = 40,
    img_size: int = 48,
    grid_size: int = 4,
    seed: int = SEED,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """Sinh tập 40 ảnh OpenCV BGR (N, 48, 48, 3) chứa 1..3 vật thể cùng Ground Truth xyxy."""
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    gts: list[dict[str, np.ndarray]] = []
    cell = img_size // grid_size

    for _ in range(n_images):
        bg = rng.integers(22, 48, size=(3,), dtype=np.uint8)
        canvas = np.full((img_size, img_size, 3), bg, dtype=np.float32) + np.linspace(
            -8.0, 8.0, img_size, dtype=np.float32
        ).reshape(1, img_size, 1)

        n_obj = int(rng.integers(1, 4))
        boxes, labels = [], []
        used_cells: set[tuple[int, int]] = set()
        for _ in range(n_obj * 3):
            if len(boxes) >= n_obj:
                break
            gy, gx = int(rng.integers(0, grid_size)), int(rng.integers(0, grid_size))
            if (gy, gx) in used_cells:
                continue
            used_cells.add((gy, gx))

            cx = gx * cell + int(rng.integers(4, cell - 3))
            cy = gy * cell + int(rng.integers(4, cell - 3))
            radius = int(rng.integers(4, 7))
            x1, y1 = max(1, cx - radius), max(1, cy - radius)
            x2, y2 = min(img_size - 1, cx + radius), min(img_size - 1, cy + radius)
            cls_id = int(rng.integers(0, len(CLASS_NAMES)))
            intensity = int(rng.integers(160, 245))

            if cls_id == 0:  # red_circle (BGR)
                color_bgr = (int(rng.integers(15, 40)), int(rng.integers(20, 45)), intensity)
                cv2.circle(canvas, (cx, cy), radius, color_bgr, thickness=-1, lineType=cv2.LINE_AA)
            else:  # green_square (BGR)
                color_bgr = (int(rng.integers(20, 45)), intensity, int(rng.integers(20, 45)))
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, thickness=-1)

            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            labels.append(cls_id)

        if rng.random() < 0.35:
            canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.7)
        noise = rng.normal(0.0, 12.0, size=canvas.shape).astype(np.float32)
        images.append(np.clip(canvas + noise, 0, 255).astype(np.uint8))
        gts.append({"boxes": np.array(boxes, dtype=np.float64), "labels": np.array(labels, dtype=np.int64)})

    return np.stack(images, axis=0), gts


def generate_jittered_proposals(
    imgs_bgr: np.ndarray,
    gts: list[dict[str, np.ndarray]],
    seed: int = SEED + 7,
    swap_bgr_to_rgb: bool = True,
) -> list[dict[str, np.ndarray]]:
    """Tạo các hộp ứng viên có dao động vị trí + trùng lặp lân cận và phân loại theo kênh màu RGB/BGR."""
    rng = np.random.default_rng(seed)
    img_size = imgs_bgr.shape[1]
    nchw = (
        bgr_uint8_to_nchw_float32(imgs_bgr)
        if swap_bgr_to_rgb
        else np.transpose(imgs_bgr.astype(np.float32) / 255.0, (0, 3, 1, 2))
    )

    proposals: list[dict[str, np.ndarray]] = []
    for i, gt in enumerate(gts):
        b_list, s_list, l_list = [], [], []
        for x1, y1, x2, y2 in gt["boxes"]:
            # Đo trung bình kênh R (index 0) và G (index 1) bên trong hộp (nếu quên BGR->RGB, kênh 0 chứa B)
            ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(img_size, int(x2)), min(img_size, int(y2))
            patch = nchw[i, :, iy1:iy2, ix1:ix2]
            r_mean, g_mean = float(patch[0].mean()), float(patch[1].mean())
            pred_cls = 0 if r_mean >= g_mean else 1

            base_sc = float(rng.uniform(0.72, 0.96))
            for dx, dy, dw, sc_mult in (
                (float(rng.uniform(-1.2, 1.2)), float(rng.uniform(-1.2, 1.2)), float(rng.uniform(-0.8, 0.8)), 1.0),
                (1.6, -1.3, 0.4, 0.90),
                (-1.7, 1.4, -0.4, 0.84),
            ):
                bx1 = max(0.0, min(float(img_size - 2), float(x1) + dx - dw))
                by1 = max(0.0, min(float(img_size - 2), float(y1) + dy - dw))
                bx2 = max(bx1 + 2.0, min(float(img_size), float(x2) + dx + dw))
                by2 = max(by1 + 2.0, min(float(img_size), float(y2) + dy + dw))
                b_list.append([bx1, by1, bx2, by2])
                s_list.append(base_sc * sc_mult)
                l_list.append(pred_cls)

        if rng.random() < 0.35:
            fx = float(rng.uniform(2.0, img_size - 14.0))
            fy = float(rng.uniform(2.0, img_size - 14.0))
            b_list.append([fx, fy, fx + 10.0, fy + 10.0])
            s_list.append(float(rng.uniform(0.32, 0.52)))
            l_list.append(int(rng.integers(0, len(CLASS_NAMES))))

        proposals.append(
            {
                "boxes": np.array(b_list, dtype=np.float64),
                "scores": np.array(s_list, dtype=np.float64),
                "labels": np.array(l_list, dtype=np.int64),
            }
        )
    return proposals


def apply_class_aware_nms_batch(
    proposals: list[dict[str, np.ndarray]],
    iou_threshold: float = 0.45,
) -> list[dict[str, np.ndarray]]:
    """Áp dụng Class-aware NMS trên từng ảnh trong danh sách dự đoán."""
    filtered: list[dict[str, np.ndarray]] = []
    for p in proposals:
        keep = class_aware_nms(p["boxes"], p["scores"], p["labels"], iou_threshold=iou_threshold)
        filtered.append({"boxes": p["boxes"][keep], "scores": p["scores"][keep], "labels": p["labels"][keep]})
    return filtered


def run_synthetic_detector_pipeline() -> None:
    """Benchmark đa ảnh với hộp đề xuất dao động: đối chiếu trước/sau Class-aware NMS và bẫy BGR->RGB."""
    print("\n=== 4. Benchmark đề xuất hộp dao động đa ảnh (NMS, mAP và bẫy BGR->RGB) ===")
    imgs_bgr, gts = generate_detection_dataset(n_images=40, img_size=48, grid_size=4, seed=SEED)
    coco_thresholds = tuple(round(0.5 + 0.05 * k, 2) for k in range(10))

    preds_no_nms = generate_jittered_proposals(imgs_bgr, gts, seed=SEED + 7, swap_bgr_to_rgb=True)
    preds_nms = apply_class_aware_nms_batch(preds_no_nms, iou_threshold=0.45)

    rep_before = evaluate_map(preds_no_nms, gts, num_classes=len(CLASS_NAMES), iou_thresholds=coco_thresholds)
    rep_after = evaluate_map(preds_nms, gts, num_classes=len(CLASS_NAMES), iou_thresholds=coco_thresholds)

    total_gt = sum(len(g["boxes"]) for g in gts)
    n_before = sum(len(p["boxes"]) for p in preds_no_nms)
    n_after = sum(len(p["boxes"]) for p in preds_nms)
    print(
        f"Benchmark (40 ảnh, {total_gt} GT) | Trước NMS: {n_before} hộp, mAP@0.50={rep_before['map_by_thresh'][0.5]:.4f}, "
        f"mAP@[0.50:0.95]={rep_before['mean_map']:.4f}"
    )
    print(
        f"Sau Class-aware NMS: {n_after} hộp, mAP@0.50={rep_after['map_by_thresh'][0.5]:.4f}, "
        f"mAP@0.75={rep_after['map_by_thresh'][0.75]:.4f}, mAP@[0.50:0.95]={rep_after['mean_map']:.4f}"
    )
    print(
        f"AP@0.50 từng lớp sau NMS: red_circle={rep_after['ap_table'][0.5][0]:.4f}, "
        f"green_square={rep_after['ap_table'][0.5][1]:.4f}"
    )

    preds_bgr_wrong = apply_class_aware_nms_batch(
        generate_jittered_proposals(imgs_bgr, gts, seed=SEED + 7, swap_bgr_to_rgb=False),
        iou_threshold=0.45,
    )
    rep_wrong = evaluate_map(preds_bgr_wrong, gts, num_classes=len(CLASS_NAMES), iou_thresholds=coco_thresholds)
    print(
        f"Khi QUÊN đổi BGR->RGB: mAP@0.50={rep_wrong['map_by_thresh'][0.5]:.4f}, "
        f"mAP@[0.50:0.95]={rep_wrong['mean_map']:.4f}"
    )


def main() -> None:
    demo_5x5_and_bbox_coords()
    verify_hand_worked_nms()
    verify_hand_worked_map()
    run_synthetic_detector_pipeline()


if __name__ == "__main__":
    main()
