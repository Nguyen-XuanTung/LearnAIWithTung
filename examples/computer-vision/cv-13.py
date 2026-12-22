"""CV-13: Kiến trúc Object Detection: Faster R-CNN, YOLO và DETR."""

from __future__ import annotations

from itertools import permutations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.detection as tv_det
from torchvision.models.detection._utils import BoxCoder
import torchvision.ops as tv_ops

SEED = 42
CLASS_NAMES = ["red_square", "blue_circle"]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: bgr_rgb_box_prep | Ảnh OpenCV BGR sang tensor RGB và hộp xyxy sang cxcywh ===
def bgr_uint8_to_nchw_float32(images_bgr: np.ndarray) -> np.ndarray:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang PyTorch RGB (N, 3, H, W) float32 trong [0, 1]."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0 or arr.shape[-1] != 3:
        raise ValueError("images_bgr phải có dạng (H, W, 3) hoặc (N, H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError("images_bgr phải có kiểu uint8 trong đoạn [0, 255].")
    rgb_batch = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in arr], axis=0)
    rgb_float = rgb_batch.astype(np.float32) / 255.0
    return np.transpose(rgb_float, (0, 3, 1, 2))


def xyxy_to_cxcywh_norm(boxes_xyxy: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Chuyển box (x1, y1, x2, y2) theo pixel sang (cx, cy, w, h) chuẩn hóa về [0, 1]."""
    b = np.asarray(boxes_xyxy, dtype=np.float64)
    if b.ndim == 1:
        b = b[np.newaxis, :]
    if b.ndim != 2 or b.shape[1] != 4 or img_w <= 0 or img_h <= 0:
        raise ValueError("boxes_xyxy phải có dạng (M, 4) và img_w, img_h > 0.")
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    cx = 0.5 * (x1 + x2) / img_w
    cy = 0.5 * (y1 + y2) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return np.stack([cx, cy, bw, bh], axis=-1)


def demo_5x5_bgr_and_box() -> dict[str, list[float]]:
    """Ảnh 5x5 OpenCV BGR sang tensor (1, 3, 5, 5) RGB và hộp xyxy sang cxcywh chuẩn hóa."""
    print("=== 1. Ảnh BGR 5x5 sang tensor RGB ===")
    patch_bgr = np.full((5, 5, 3), fill_value=[100, 50, 20], dtype=np.uint8)
    patch_bgr[1:4, 1:4] = np.array([30, 80, 220], dtype=np.uint8)

    tensor_nchw = bgr_uint8_to_nchw_float32(patch_bgr)
    center_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)[2, 2].tolist()
    center_01 = [round(float(v), 4) for v in tensor_nchw[0, :, 2, 2]]
    box_norm = xyxy_to_cxcywh_norm(np.array([1.0, 1.0, 4.0, 4.0]), img_w=5, img_h=5)[0]
    box_norm = [round(float(v), 4) for v in box_norm]

    print(f"Pixel (2,2) BGR: {patch_bgr[2, 2].tolist()}")
    print(f"Sau BGR->RGB: {center_rgb}")
    print(f"Tensor {tensor_nchw.shape}, pixel (2,2):")
    print(f"{center_01}")
    print(f"Hộp xyxy [1, 1, 4, 4] -> cxcywh {box_norm}")
    return {"rgb_01": center_01, "cxcywh": box_norm}


# === SNIPPET: anchor_iou_smooth_l1 | Anchor trên lưới 5x5: IoU, mã hóa độ lệch và Smooth L1 ===
def compute_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Tính IoU giữa hai hộp (x1, y1, x2, y2)."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def encode_box_deltas(gt_xyxy: np.ndarray, anchor_xyxy: np.ndarray) -> np.ndarray:
    """Mã hóa hộp thật theo anchor thành (tx, ty, tw, th)."""
    wa = float(anchor_xyxy[2] - anchor_xyxy[0])
    ha = float(anchor_xyxy[3] - anchor_xyxy[1])
    cxa = float(anchor_xyxy[0]) + 0.5 * wa
    cya = float(anchor_xyxy[1]) + 0.5 * ha

    wg = float(gt_xyxy[2] - gt_xyxy[0])
    hg = float(gt_xyxy[3] - gt_xyxy[1])
    if wa <= 0.0 or ha <= 0.0 or wg <= 0.0 or hg <= 0.0:
        raise ValueError("Hộp anchor và hộp ground-truth phải có chiều rộng và chiều cao > 0.")
    cxg = float(gt_xyxy[0]) + 0.5 * wg
    cyg = float(gt_xyxy[1]) + 0.5 * hg

    tx = (cxg - cxa) / wa
    ty = (cyg - cya) / ha
    tw = float(np.log(wg / wa))
    th = float(np.log(hg / ha))
    return np.array([tx, ty, tw, th], dtype=np.float64)


def decode_box_deltas(deltas: np.ndarray, anchor_xyxy: np.ndarray) -> np.ndarray:
    """Giải mã độ lệch (tx, ty, tw, th) về hộp (x1, y1, x2, y2)."""
    wa = float(anchor_xyxy[2] - anchor_xyxy[0])
    ha = float(anchor_xyxy[3] - anchor_xyxy[1])
    cxa = float(anchor_xyxy[0]) + 0.5 * wa
    cya = float(anchor_xyxy[1]) + 0.5 * ha

    cx = float(deltas[0]) * wa + cxa
    cy = float(deltas[1]) * ha + cya
    w = wa * float(np.exp(deltas[2]))
    h = ha * float(np.exp(deltas[3]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


def smooth_l1_loss_np(pred: np.ndarray, target: np.ndarray, beta: float = 1.0) -> tuple[float, float]:
    """Tính tổng và trung bình Smooth L1 Loss giữa vector độ lệch dự đoán và mục tiêu."""
    diff = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64))
    loss_elems = np.where(diff < beta, 0.5 * (diff ** 2) / beta, diff - 0.5 * beta)
    return float(np.sum(loss_elems)), float(np.mean(loss_elems))


def verify_5x5_anchor_hand_worked() -> dict[str, object]:
    """Ví dụ tính tay trên lưới 5x5 (stride 16, ảnh 80x80), đối chiếu BoxCoder của torchvision."""
    print("\n=== 2. Anchor ô (2,2), stride 16 ===")
    stride = 16.0
    row, col = 2, 2
    cx_a = (col + 0.5) * stride
    cy_a = (row + 0.5) * stride
    w_a, h_a = 32.0, 32.0
    anchor = np.array([cx_a - 0.5 * w_a, cy_a - 0.5 * h_a, cx_a + 0.5 * w_a, cy_a + 0.5 * h_a])
    gt = np.array([28.0, 20.0, 60.0, 52.0])

    iou_val = compute_iou_xyxy(anchor, gt)
    t_star = encode_box_deltas(gt, anchor)
    t_pred = np.array([0.25, -0.05, 0.10, -0.10], dtype=np.float64)
    decoded_pred = decode_box_deltas(t_pred, anchor)
    l1_sum, l1_mean = smooth_l1_loss_np(t_pred, t_star, beta=1.0)

    # RPN của torchvision mã hóa hộp bằng BoxCoder với trọng số (1, 1, 1, 1)
    coder = BoxCoder(weights=(1.0, 1.0, 1.0, 1.0))
    a_t = torch.tensor(anchor[None], dtype=torch.float64)
    tv_t = coder.encode_single(torch.tensor(gt[None], dtype=torch.float64), a_t)
    tv_box = coder.decode_single(torch.tensor(t_pred[None], dtype=torch.float64), a_t)
    tv_l1 = F.smooth_l1_loss(torch.tensor(t_pred), torch.tensor(t_star), beta=1.0, reduction="sum")
    same = (
        np.allclose(tv_t.numpy()[0], t_star)
        and np.allclose(tv_box.numpy()[0], decoded_pred)
        and abs(float(tv_l1) - l1_sum) < 1e-12
    )

    print(f"Anchor: {anchor.tolist()}")
    print(f"GT: {gt.tolist()}")
    print(f"IoU(anchor, GT) = {iou_val:.4f}")
    print(f"t* = {[round(float(v), 4) for v in t_star]}")
    print(f"t dự đoán = {t_pred.tolist()}")
    print(f"Hộp giải mã: {[round(float(v), 2) for v in decoded_pred]}")
    print(f"Smooth L1: tổng {l1_sum:.4f}, TB {l1_mean:.4f}")
    print(f"Khớp BoxCoder và F.smooth_l1_loss: {same}")
    return {
        "stride": stride,
        "cell": (row, col),
        "anchor": anchor,
        "gt": gt,
        "decoded": decoded_pred,
        "iou": iou_val,
        "t_star": t_star,
        "smooth_l1": l1_sum,
    }


# === SNIPPET: detr_bipartite_matching | DETR: GIoU, ma trận chi phí và khớp cặp Hungary ===
def compute_giou_matrix_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận Generalized IoU kích thước (N, M) giữa hai tập hộp xyxy bằng vector hóa NumPy."""
    a = np.asarray(boxes_a, dtype=np.float64)[:, np.newaxis, :]
    b = np.asarray(boxes_b, dtype=np.float64)[np.newaxis, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    iou = np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)

    cx1 = np.minimum(a[..., 0], b[..., 0])
    cy1 = np.minimum(a[..., 1], b[..., 1])
    cx2 = np.maximum(a[..., 2], b[..., 2])
    cy2 = np.maximum(a[..., 3], b[..., 3])
    area_c = np.maximum(0.0, cx2 - cx1) * np.maximum(0.0, cy2 - cy1)
    return iou - np.where(area_c > 0.0, (area_c - union) / np.where(area_c > 0.0, area_c, 1.0), 0.0)


def detr_hungarian_match(
    pred_probs: np.ndarray,
    pred_boxes_xyxy: np.ndarray,
    gt_labels: np.ndarray,
    gt_boxes_xyxy: np.ndarray,
    lambda_cls: float = 1.0,
    lambda_l1: float = 5.0,
    lambda_giou: float = 2.0,
) -> dict[str, object]:
    """Tính ma trận chi phí khớp cặp DETR và giải bài toán gán tối ưu bằng thuật toán Hungary."""
    probs = np.asarray(pred_probs, dtype=np.float64)
    pb_xyxy = np.asarray(pred_boxes_xyxy, dtype=np.float64)
    gl = np.asarray(gt_labels, dtype=np.int64)
    gb_xyxy = np.asarray(gt_boxes_xyxy, dtype=np.float64)

    n_queries = probs.shape[0]
    pb_cxcywh = xyxy_to_cxcywh_norm(pb_xyxy, img_w=1, img_h=1)
    gb_cxcywh = xyxy_to_cxcywh_norm(gb_xyxy, img_w=1, img_h=1)

    cost_cls = -probs[:, gl]
    cost_l1 = np.sum(np.abs(pb_cxcywh[:, np.newaxis, :] - gb_cxcywh[np.newaxis, :, :]), axis=-1)
    giou_mat = compute_giou_matrix_np(pb_xyxy, gb_xyxy)
    cost_giou = 1.0 - giou_mat

    cost_matrix = lambda_cls * cost_cls + lambda_l1 * cost_l1 + lambda_giou * cost_giou
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_set = set(row_ind.tolist())
    unmatched_queries = [q for q in range(n_queries) if q not in matched_set]
    total_cost = float(cost_matrix[row_ind, col_ind].sum())

    return {
        "cost_matrix": cost_matrix,
        "giou_matrix": giou_mat,
        "pairs": list(zip(row_ind.tolist(), col_ind.tolist())),
        "unmatched_queries": unmatched_queries,
        "total_cost": total_cost,
    }


def verify_detr_matching_hand_worked() -> dict[str, object]:
    """Ví dụ tính tay khớp cặp với N_q=3 query và M=2 hộp thật, đối chiếu vét cạn và torchvision."""
    print("\n=== 3. DETR: 3 query, 2 hộp thật ===")
    pred_probs = np.array(
        [
            [0.70, 0.20, 0.10],
            [0.15, 0.75, 0.10],
            [0.10, 0.10, 0.80],
        ],
        dtype=np.float64,
    )
    pred_boxes = np.array(
        [
            [0.22, 0.20, 0.42, 0.40],
            [0.50, 0.50, 0.80, 0.80],
            [0.10, 0.10, 0.20, 0.20],
        ],
        dtype=np.float64,
    )
    gt_labels = np.array([0, 1], dtype=np.int64)
    gt_boxes = np.array(
        [
            [0.20, 0.20, 0.40, 0.40],
            [0.55, 0.50, 0.85, 0.80],
        ],
        dtype=np.float64,
    )

    res = detr_hungarian_match(pred_probs, pred_boxes, gt_labels, gt_boxes)
    cost = res["cost_matrix"]
    print("GIoU (hàng: query, cột: hộp thật):")
    print(np.round(res["giou_matrix"], 4))
    print("Chi phí C = -p + 5*L1 + 2*(1 - GIoU):")
    print(np.round(cost, 4))

    print("Sáu cách gán, tổng chi phí:")
    totals = {}
    for qa, qb in permutations(range(3), 2):
        totals[(qa, qb)] = float(cost[qa, 0] + cost[qb, 1])
        print(f"q{qa}->g0, q{qb}->g1: {totals[(qa, qb)]:.4f}")
    best = min(totals, key=totals.get)
    tv_giou = tv_ops.generalized_box_iou(torch.tensor(pred_boxes), torch.tensor(gt_boxes)).numpy()

    print(f"Hungary: {res['pairs']}, no-object: q{res['unmatched_queries'][0]}")
    print(f"Trùng cách gán rẻ nhất: {[(best[0], 0), (best[1], 1)] == res['pairs']}")
    print(f"GIoU khớp torchvision: {np.allclose(tv_giou, res['giou_matrix'])}")
    res.update({"pred_boxes": pred_boxes, "gt_boxes": gt_boxes, "totals": totals})
    return res


# === SNIPPET: torchvision_detectors | Detector dựng sẵn của torchvision và dict đầu ra ===
def verify_torchvision_detectors(sample_list: list[torch.Tensor]) -> dict[str, tuple[int, ...]]:
    """Kiểm tra dict đầu ra (boxes, labels, scores) của Faster R-CNN và SSDLite (weights=None)."""
    # Thực tế dùng weights="DEFAULT" (ví dụ FasterRCNN_ResNet50_FPN_Weights.DEFAULT) để có trọng số đã học
    frcnn_r50 = tv_det.fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=3, min_size=128, max_size=128
    ).eval()
    frcnn_mob = tv_det.fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None, num_classes=3
    ).eval()
    ssd = tv_det.ssdlite320_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=3
    ).eval()
    with torch.no_grad():
        out_r50 = frcnn_r50(sample_list)
        out_mob = frcnn_mob(sample_list)
        out_ssd = ssd(sample_list)
    r50 = out_r50[0]
    print(f"Faster R-CNN R50: {len(sample_list)} ảnh vào, {len(out_r50)} dict ra")
    print(f"Khóa: {sorted(r50.keys())}")
    print(f"boxes {tuple(r50['boxes'].shape)}, scores {tuple(r50['scores'].shape)}")
    print(f"labels {tuple(r50['labels'].shape)}, kiểu {r50['labels'].dtype}")
    print(f"scores giảm dần: {bool((r50['scores'].diff() <= 0).all())}")
    print(f"Faster R-CNN MobileNetV3: boxes {tuple(out_mob[0]['boxes'].shape)}")
    ssd_ok = sorted(out_ssd[0].keys()) == ["boxes", "labels", "scores"] and out_ssd[0]["boxes"].shape[1] == 4
    print(f"SSDLite cùng ba khóa, boxes (M, 4): {ssd_ok}")
    return {"r50_boxes": tuple(r50["boxes"].shape)}


# === SNIPPET: architectures_cpu_demo | TinyGridYOLO và TinyDETR trên 160 ảnh tổng hợp ===
def generate_synthetic_detection_dataset(
    n_samples: int = 160,
    img_size: int = 80,
    seed: int = SEED,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """Sinh ảnh 80x80 BGR uint8 chứa 1-2 vật thể (red_square, blue_circle) không chồng lấn."""
    rng = np.random.default_rng(seed)
    images = []
    targets: list[dict[str, np.ndarray]] = []
    for _ in range(n_samples):
        bg = rng.integers(25, 60, size=(3,), dtype=np.int32)
        canvas = np.zeros((img_size, img_size, 3), dtype=np.float32) + bg
        n_obj = int(rng.integers(1, 3))
        boxes, labels, centers = [], [], []
        for _ in range(n_obj):
            for _try in range(20):
                half = int(rng.integers(7, 13))
                cx = int(rng.integers(half + 4, img_size - half - 4))
                cy = int(rng.integers(half + 4, img_size - half - 4))
                if all(abs(cx - px) > 24 or abs(cy - py) > 24 for px, py in centers):
                    centers.append((cx, cy))
                    cls_id = int(rng.integers(0, 2))
                    if cls_id == 0:  # red_square theo BGR
                        col = (int(rng.integers(20, 55)), int(rng.integers(20, 55)), int(rng.integers(190, 245)))
                        cv2.rectangle(canvas, (cx - half, cy - half), (cx + half, cy + half), col, -1)
                    else:  # blue_circle theo BGR
                        col = (int(rng.integers(190, 245)), int(rng.integers(50, 95)), int(rng.integers(20, 55)))
                        cv2.circle(canvas, (cx, cy), half, col, -1, lineType=cv2.LINE_AA)
                    boxes.append([cx - half, cy - half, cx + half, cy + half])
                    labels.append(cls_id)
                    break
        noise = rng.normal(0.0, 12.0, size=canvas.shape).astype(np.float32)
        images.append(np.clip(canvas + noise, 0, 255).astype(np.uint8))
        targets.append({"boxes": np.array(boxes, dtype=np.float32), "labels": np.array(labels, dtype=np.int64)})
    return np.stack(images, axis=0), targets


class TinyGridYOLO(nn.Module):
    """Mạng phát hiện một giai đoạn theo lưới 5x5 (stride=16) cho ảnh 80x80 RGB."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(12, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(24, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(48, 5 + num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).permute(0, 2, 3, 1)


class TinyDETR(nn.Module):
    """Mô hình DETR tối giản: CNN + Positional Embedding 2D + Self/Cross-Attention + N_q Object Queries."""

    def __init__(self, d_model: int = 24, n_queries: int = 4, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(4, 4),
            nn.Conv2d(12, d_model, 3, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(4, 4),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 25, d_model) * 0.1)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 48), nn.ReLU(inplace=True), nn.Linear(48, d_model))
        self.norm3 = nn.LayerNorm(d_model)
        self.query_embed = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.1)
        self.cls_head = nn.Linear(d_model, num_classes + 1)
        self.box_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, 4))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        n = feat.size(0)
        mem = feat.flatten(2).transpose(1, 2) + self.pos_embed
        q = self.query_embed.expand(n, -1, -1)
        q2, _ = self.self_attn(q, q, q)
        q = self.norm1(q + q2)
        q3, _ = self.cross_attn(q, mem, mem)
        q = self.norm2(q + q3)
        q = self.norm3(q + self.ffn(q))
        return self.cls_head(q), torch.sigmoid(self.box_head(q))


def _encode_yolo_grid(targs: list[dict[str, np.ndarray]], grid_s: int = 5, stride: int = 16) -> torch.Tensor:
    """Mã hóa danh sách ground truth hộp thành tensor lưới YOLO (N, S, S, 7)."""
    y_grid = torch.zeros((len(targs), grid_s, grid_s, 7), dtype=torch.float32)
    for i, tg in enumerate(targs):
        for box, lbl in zip(tg["boxes"], tg["labels"]):
            x1, y1, x2, y2 = [float(v) for v in box]
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            bw, bh = x2 - x1, y2 - y1
            gx, gy = min(grid_s - 1, int(cx // stride)), min(grid_s - 1, int(cy // stride))
            y_grid[i, gy, gx, 0] = 1.0
            y_grid[i, gy, gx, 1] = (cx / stride) - gx
            y_grid[i, gy, gx, 2] = (cy / stride) - gy
            y_grid[i, gy, gx, 3] = float(np.log(bw / stride))
            y_grid[i, gy, gx, 4] = float(np.log(bh / stride))
            y_grid[i, gy, gx, 5 + int(lbl)] = 1.0
    return y_grid


def decode_yolo_grid(
    yolo: TinyGridYOLO,
    x_split: torch.Tensor,
    grid_s: int = 5,
    stride: int = 16,
    obj_thresh: float = 0.45,
) -> list[dict[str, object]]:
    """Giải mã lưới thành hộp cho từng ảnh, rồi chạy batched_nms theo lớp."""
    yolo.eval()
    results = []
    with torch.no_grad():
        pred = yolo(x_split)
        obj_prob = torch.sigmoid(pred[..., 0])
        cls_prob = torch.softmax(pred[..., 5:7], dim=-1)
        for b in range(x_split.size(0)):
            boxes_b, scores_b, labels_b = [], [], []
            for gy in range(grid_s):
                for gx in range(grid_s):
                    sc = float(obj_prob[b, gy, gx])
                    if sc > obj_thresh:
                        dx = float(torch.sigmoid(pred[b, gy, gx, 1]))
                        dy = float(torch.sigmoid(pred[b, gy, gx, 2]))
                        bw = float(torch.exp(pred[b, gy, gx, 3].clamp(-2, 2)) * stride)
                        bh = float(torch.exp(pred[b, gy, gx, 4].clamp(-2, 2)) * stride)
                        cx, cy = (gx + dx) * stride, (gy + dy) * stride
                        boxes_b.append([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh])
                        lbl = int(cls_prob[b, gy, gx].argmax())
                        scores_b.append(sc * float(cls_prob[b, gy, gx, lbl]))
                        labels_b.append(lbl)
            if boxes_b:
                bt = torch.tensor(boxes_b, dtype=torch.float32)
                st = torch.tensor(scores_b, dtype=torch.float32)
                lt_t = torch.tensor(labels_b, dtype=torch.int64)
                keep = tv_ops.batched_nms(bt, st, lt_t, iou_threshold=0.45).tolist()
            else:
                bt, keep = torch.zeros((0, 4)), []
            results.append({"boxes": bt, "scores": scores_b, "labels": labels_b, "keep": keep})
    return results


def _eval_yolo_split(
    yolo: TinyGridYOLO,
    x_split: torch.Tensor,
    targs_split: list[dict[str, np.ndarray]],
) -> dict[str, float]:
    """Đánh giá TinyGridYOLO sau NMS: mỗi hộp thật nhận hộp dự đoán có IoU lớn nhất chưa dùng."""
    ious: list[float] = []
    correct_cls, total_gt, raw_total, kept_total = 0, 0, 0, 0
    for det, tg in zip(decode_yolo_grid(yolo, x_split), targs_split):
        raw_total += len(det["labels"])
        kept_total += len(det["keep"])
        bt = det["boxes"][det["keep"]] if det["keep"] else torch.zeros((0, 4))
        lt = [det["labels"][k] for k in det["keep"]]
        gt_b = torch.tensor(tg["boxes"], dtype=torch.float32)
        gt_l = tg["labels"]
        total_gt += len(gt_l)
        if len(bt) > 0 and len(gt_b) > 0:
            iou_mat = tv_ops.box_iou(gt_b, bt)
            used_preds: set[int] = set()
            for gi in range(len(gt_l)):
                row_scores = iou_mat[gi].clone()
                for pj in used_preds:
                    row_scores[pj] = -1.0
                best_iou, best_j = row_scores.max(dim=0)
                best_val = max(0.0, float(best_iou))
                ious.append(best_val)
                if best_val >= 0.5 and lt[int(best_j)] == int(gt_l[gi]):
                    correct_cls += 1
                    used_preds.add(int(best_j))
        else:
            ious.extend([0.0] * len(gt_l))
    return {
        "mean_iou": float(np.mean(ious)),
        "correct": correct_cls,
        "total_gt": total_gt,
        "raw_boxes": raw_total,
        "kept_boxes": kept_total,
    }


def train_eval_tiny_yolo(
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    x_te: torch.Tensor,
    targs_tr: list[dict[str, np.ndarray]],
    targs_va: list[dict[str, np.ndarray]],
    targs_te: list[dict[str, np.ndarray]],
) -> dict[str, object]:
    """Huấn luyện TinyGridYOLO (lưới 5x5, stride 16) 20 epoch, rồi đo trên Val và Test."""
    set_seed(SEED)
    y_grid = _encode_yolo_grid(targs_tr)
    yolo = TinyGridYOLO(num_classes=2)
    opt_y = torch.optim.AdamW(yolo.parameters(), lr=6e-3, weight_decay=1e-4)
    for _epoch in range(20):
        yolo.train()
        perm = torch.randperm(x_tr.size(0))
        for s in range(0, x_tr.size(0), 25):
            idx = perm[s : s + 25]
            pred = yolo(x_tr[idx])
            gt = y_grid[idx]
            obj_mask = gt[..., 0] > 0.5
            loss_obj = F.binary_cross_entropy_with_logits(pred[..., 0], gt[..., 0], pos_weight=torch.tensor([6.0]))
            p_xy = torch.sigmoid(pred[..., 1:3][obj_mask])
            p_wh = pred[..., 3:5][obj_mask]
            loss_box = F.smooth_l1_loss(p_xy, gt[..., 1:3][obj_mask]) + F.smooth_l1_loss(p_wh, gt[..., 3:5][obj_mask])
            gt_cls = gt[..., 5:7][obj_mask].argmax(dim=-1)
            loss_cls = F.cross_entropy(pred[..., 5:7][obj_mask], gt_cls)
            loss = loss_obj + 5.0 * loss_box + loss_cls
            opt_y.zero_grad()
            loss.backward()
            opt_y.step()

    va = _eval_yolo_split(yolo, x_va, targs_va)
    te = _eval_yolo_split(yolo, x_te, targs_te)
    print(f"YOLO val: {va['correct']}/{va['total_gt']} vật đúng lớp, IoU >= 0.5")
    print(f"YOLO test: {te['correct']}/{te['total_gt']} vật đúng lớp, IoU >= 0.5")
    print(f"YOLO test: IoU TB khoảng {te['mean_iou']:.1f}")
    print(f"Sau NMS: {te['kept_boxes']} hộp cho {te['total_gt']} vật")
    return {"model": yolo, "val": va, "test": te}


def train_eval_tiny_detr(
    x_tr: torch.Tensor,
    x_te: torch.Tensor,
    targs_tr: list[dict[str, np.ndarray]],
) -> dict[str, object]:
    """TinyDETR tối ưu set loss 10 bước trên 12 ảnh, không dùng NMS."""
    detr = TinyDETR(d_model=24, n_queries=4, num_classes=2)
    opt_d = torch.optim.AdamW(detr.parameters(), lr=8e-3, weight_decay=1e-4)
    cls_w = torch.tensor([1.0, 1.0, 0.35])
    losses_detr: list[float] = []
    batch_x = x_tr[:12]
    batch_targs = targs_tr[:12]

    for _step in range(10):
        detr.train()
        c_logits, b_cxcywh = detr(batch_x)
        step_loss = torch.tensor(0.0)
        for bi in range(batch_x.size(0)):
            gb_xyxy = torch.tensor(batch_targs[bi]["boxes"], dtype=torch.float32) / 80.0
            gl = torch.tensor(batch_targs[bi]["labels"], dtype=torch.long)
            gb_cxcywh = torch.stack(
                [
                    0.5 * (gb_xyxy[:, 0] + gb_xyxy[:, 2]),
                    0.5 * (gb_xyxy[:, 1] + gb_xyxy[:, 3]),
                    gb_xyxy[:, 2] - gb_xyxy[:, 0],
                    gb_xyxy[:, 3] - gb_xyxy[:, 1],
                ],
                dim=-1,
            )
            with torch.no_grad():
                p_probs = torch.softmax(c_logits[bi], dim=-1)
                cost_cls = -p_probs[:, gl]
                cost_l1 = torch.cdist(b_cxcywh[bi], gb_cxcywh, p=1)
                pb_xyxy = torch.stack(
                    [
                        b_cxcywh[bi, :, 0] - 0.5 * b_cxcywh[bi, :, 2],
                        b_cxcywh[bi, :, 1] - 0.5 * b_cxcywh[bi, :, 3],
                        b_cxcywh[bi, :, 0] + 0.5 * b_cxcywh[bi, :, 2],
                        b_cxcywh[bi, :, 1] + 0.5 * b_cxcywh[bi, :, 3],
                    ],
                    dim=-1,
                )
                giou = tv_ops.generalized_box_iou(pb_xyxy, gb_xyxy)
                cost = cost_cls + 5.0 * cost_l1 + 2.0 * (1.0 - giou)
                row_ind, col_ind = linear_sum_assignment(cost.numpy())
            t_cls = torch.full((4,), 2, dtype=torch.long)
            t_cls[row_ind] = gl[col_ind]
            l_cls = F.cross_entropy(c_logits[bi], t_cls, weight=cls_w)
            l_l1 = F.l1_loss(b_cxcywh[bi, row_ind], gb_cxcywh[col_ind], reduction="sum") / max(1, len(row_ind))
            pb_m_xyxy = torch.stack(
                [
                    b_cxcywh[bi, row_ind, 0] - 0.5 * b_cxcywh[bi, row_ind, 2],
                    b_cxcywh[bi, row_ind, 1] - 0.5 * b_cxcywh[bi, row_ind, 3],
                    b_cxcywh[bi, row_ind, 0] + 0.5 * b_cxcywh[bi, row_ind, 2],
                    b_cxcywh[bi, row_ind, 1] + 0.5 * b_cxcywh[bi, row_ind, 3],
                ],
                dim=-1,
            )
            l_giou = (1.0 - torch.diag(tv_ops.generalized_box_iou(pb_m_xyxy, gb_xyxy[col_ind]))).mean()
            step_loss = step_loss + l_cls + 5.0 * l_l1 + 2.0 * l_giou
        step_loss = step_loss / batch_x.size(0)
        opt_d.zero_grad()
        step_loss.backward()
        opt_d.step()
        losses_detr.append(float(step_loss.detach()))

    detr.eval()
    with torch.no_grad():
        c_out, b_out = detr(x_te[:2])
    n_obj = sum(len(t["labels"]) for t in batch_targs)
    n_q = 4 * len(batch_targs)
    print(f"DETR ra: lớp {tuple(c_out.shape)}, hộp {tuple(b_out.shape)}")
    print(f"Query nhận no-object: {n_q - n_obj}/{n_q}")
    print(f"Set loss bước 1: {losses_detr[0]:.4f}")
    print(f"Set loss bước 10: {losses_detr[-1]:.2f}")
    return {"losses": losses_detr, "no_object": n_q - n_obj, "queries": n_q}


def run_architectures_demo() -> dict[str, object]:
    """Detector torchvision (weights=None), rồi TinyGridYOLO và TinyDETR trên 160 ảnh 80x80."""
    print("\n=== 4. Detector torchvision (weights=None) ===")
    set_seed(SEED)

    imgs_bgr, targets = generate_synthetic_detection_dataset(n_samples=160, img_size=80, seed=SEED)
    x_t = torch.from_numpy(bgr_uint8_to_nchw_float32(imgs_bgr))
    x_tr, x_va, x_te = x_t[:100], x_t[100:120], x_t[120:]
    targs_tr, targs_va, targs_te = targets[:100], targets[100:120], targets[120:]

    verify_torchvision_detectors([x_tr[0], x_tr[1]])
    print("\n=== 5. TinyGridYOLO và TinyDETR ===")
    print("160 ảnh 80x80: train 100, val 20, test 40")
    yolo = train_eval_tiny_yolo(x_tr, x_va, x_te, targs_tr, targs_va, targs_te)
    detr = train_eval_tiny_detr(x_tr, x_te, targs_tr)
    return {"images_bgr": imgs_bgr, "targets": targets, "x_te": x_te, "yolo": yolo, "detr": detr}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    demo_5x5_bgr_and_box()
    verify_5x5_anchor_hand_worked()
    verify_detr_matching_hand_worked()
    run_architectures_demo()


if __name__ == "__main__":
    main()
