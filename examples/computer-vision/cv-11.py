"""CV-11: Tăng cường dữ liệu ảnh (Data Augmentation), Mixup và CutMix."""

from __future__ import annotations

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torchvision.transforms import v2

SEED = 42
CLASS_NAMES = [
    "red_triangle_up",
    "red_square",
    "blue_triangle_up",
    "blue_square",
]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: bgr_flip_bbox_5x5 | Chuẩn hóa BGR->RGB, lật ngang ảnh 5x5 kèm bounding box và tính IoU ===
def bgr_uint8_to_nchw_float32(images_bgr: np.ndarray) -> np.ndarray:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang tensor PyTorch RGB (N, 3, H, W) float32 trong [0, 1]."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0 or arr.shape[-1] != 3:
        raise ValueError("images_bgr phải có dạng (H, W, 3) hoặc (N, H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError("images_bgr phải có kiểu uint8 trong [0, 255].")

    rgb_batch = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in arr], axis=0)
    rgb_float = rgb_batch.astype(np.float32) / 255.0
    return np.transpose(rgb_float, (0, 3, 1, 2))


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Tính Intersection over Union (IoU) giữa hai bounding box dạng (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0.0 else 0.0


def horizontal_flip_with_bbox(
    image_hwc: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Lật ngang ảnh (H, W, C) và cập nhật tọa độ bounding box (x1, y1, x2, y2)."""
    if image_hwc.ndim != 3:
        raise ValueError("image_hwc phải có dạng (H, W, C).")
    height, width, _ = image_hwc.shape
    x1, y1, x2, y2 = bbox_xyxy
    if not (0.0 <= x1 < x2 <= float(width)) or not (0.0 <= y1 < y2 <= float(height)):
        raise ValueError("Tọa độ của bounding box không hợp lệ hoặc vượt biên ảnh.")
    flipped_img = image_hwc[:, ::-1, :].copy()
    flipped_box = (float(width) - x2, float(y1), float(width) - x1, float(y2))
    return flipped_img, flipped_box


def demo_5x5_bgr_and_flip_bbox() -> None:
    """Kiểm chứng chuyển đổi BGR->RGB và cập nhật bounding box khi lật ngang trên ảnh 5x5."""
    print("=== 1. Chuyển đổi 5x5 BGR->RGB và lật ngang kèm bounding box ===")
    patch_bgr = np.full((5, 5, 3), fill_value=[51, 102, 204], dtype=np.uint8)  # RGB=[204,102,51] -> [0.8,0.4,0.2]
    # Đặt vật thể hình chữ nhật tại cột x in [0, 3) và hàng y in [1, 4) với màu BGR=[204, 51, 102]
    bbox_orig = (0.0, 1.0, 3.0, 4.0)
    patch_bgr[1:4, 0:3] = np.array([204, 51, 102], dtype=np.uint8)

    tensor_nchw = bgr_uint8_to_nchw_float32(patch_bgr)
    flipped_bgr, bbox_flipped = horizontal_flip_with_bbox(patch_bgr, bbox_orig)
    iou_if_forgot_update = compute_iou(bbox_orig, bbox_flipped)
    iou_after_update = compute_iou(bbox_flipped, (2.0, 1.0, 5.0, 4.0))

    print(
        f"Input OpenCV shape={patch_bgr.shape}, dtype={patch_bgr.dtype}, "
        f"pixel (2,1) BGR={patch_bgr[2, 1].tolist()}"
    )
    print(
        f"Tensor PyTorch shape={tensor_nchw.shape}, dtype={tensor_nchw.dtype}, "
        f"pixel (2,1) RGB={[round(float(v), 4) for v in tensor_nchw[0, :, 2, 1]]}"
    )
    print(f"BBox gốc={bbox_orig} -> BBox sau lật ngang={bbox_flipped}")
    print(
        f"IoU nếu quên cập nhật box={iou_if_forgot_update:.4f} | "
        f"IoU khi cập nhật đúng={iou_after_update:.4f}"
    )
    print(f"Vị trí vật thể sau lật tại cột 4 hàng 2 BGR={flipped_bgr[2, 4].tolist()}")


# === SNIPPET: mixup_cutmix_5x5 | Tính tay và kiểm chứng Mixup, CutMix trên lưới 5x5 với soft Cross-Entropy ===
def soft_cross_entropy_from_logits(logits: np.ndarray, soft_targets: np.ndarray) -> float:
    """Tính Cross-Entropy loss cho nhãn mềm từ raw logits ổn định số học."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(soft_targets, dtype=np.float64)
    if z.ndim == 1:
        z = z[np.newaxis, :]
    if y.ndim == 1:
        y = y[np.newaxis, :]
    shifted = z - np.max(z, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return float(-np.mean(np.sum(y * log_probs, axis=1)))


def mixup_pair(
    img_a: np.ndarray,
    label_a_onehot: np.ndarray,
    img_b: np.ndarray,
    label_b_onehot: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Trộn tuyến tính hai ảnh (C, H, W) và vector nhãn one-hot theo hệ số lam."""
    if not (0.0 <= lam <= 1.0):
        raise ValueError("lam phải nằm trong đoạn [0, 1].")
    mixed_x = lam * img_a + (1.0 - lam) * img_b
    mixed_y = lam * label_a_onehot + (1.0 - lam) * label_b_onehot
    return mixed_x.astype(np.float32), mixed_y.astype(np.float64)


def cutmix_pair(
    img_a: np.ndarray,
    label_a_onehot: np.ndarray,
    img_b: np.ndarray,
    label_b_onehot: np.ndarray,
    cut_box_xyxy: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cắt vùng chữ nhật từ img_b dán lên img_a và tính lại tỷ lệ nhãn theo diện tích thực."""
    _, height, width = img_a.shape
    x1, y1, x2, y2 = cut_box_xyxy
    if x2 < x1 or y2 < y1:
        raise ValueError("Vùng cắt không hợp lệ.")
    x1_c, x2_c = max(0, min(width, x1)), max(0, min(width, x2))
    y1_c, y2_c = max(0, min(height, y1)), max(0, min(height, y2))

    mixed_x = img_a.copy()
    mixed_x[:, y1_c:y2_c, x1_c:x2_c] = img_b[:, y1_c:y2_c, x1_c:x2_c]
    cut_area = (x2_c - x1_c) * (y2_c - y1_c)
    lam_adj = 1.0 - float(cut_area) / float(height * width)
    mixed_y = lam_adj * label_a_onehot + (1.0 - lam_adj) * label_b_onehot
    return mixed_x.astype(np.float32), mixed_y.astype(np.float64), lam_adj


def demo_5x5_mixup_cutmix() -> None:
    """Đối chiếu ví dụ tính tay Mixup và CutMix trên lưới 5x5 với raw logits [2.0, 1.0, 0.0]."""
    print("\n=== 2. Kiểm chứng ví dụ tính tay Mixup và CutMix trên lưới 5x5 ===")
    bgr_a = np.full((5, 5, 3), fill_value=[51, 102, 204], dtype=np.uint8)
    bgr_b = np.full((5, 5, 3), fill_value=[204, 51, 102], dtype=np.uint8)
    img_a = bgr_uint8_to_nchw_float32(bgr_a)[0]  # (3, 5, 5) toàn [0.8, 0.4, 0.2]
    img_b = bgr_uint8_to_nchw_float32(bgr_b)[0]  # (3, 5, 5) toàn [0.4, 0.2, 0.8]
    y_a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y_b = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    logits_hand = np.array([2.0, 1.0, 0.0], dtype=np.float64)

    mix_x, mix_y = mixup_pair(img_a, y_a, img_b, y_b, lam=0.6)
    mix_loss = soft_cross_entropy_from_logits(logits_hand, mix_y)

    cut_x, cut_y, lam_adj = cutmix_pair(img_a, y_a, img_b, y_b, cut_box_xyxy=(1, 1, 4, 3))
    cut_loss = soft_cross_entropy_from_logits(logits_hand, cut_y)

    print(
        f"Mixup (lam=0.60): pixel RGB={[round(float(v), 4) for v in mix_x[:, 0, 0]]}, "
        f"y_tilde={np.round(mix_y, 4).tolist()}, SoftCE={mix_loss:.4f}"
    )
    print(
        f"CutMix box=(1,1,4,3) (6/25 px -> lam_adj={lam_adj:.4f}): "
        f"outside RGB={[round(float(v), 4) for v in cut_x[:, 0, 0]]}, "
        f"inside RGB={[round(float(v), 4) for v in cut_x[:, 1, 1]]}, "
        f"y_tilde={np.round(cut_y, 4).tolist()}, SoftCE={cut_loss:.4f}"
    )


# === SNIPPET: augmentation_pipeline_train | So sánh Baseline, Geometric+Color Augmentation và Mixup/CutMix trên CNN 32x32 ===
def generate_shift_lighting_dataset(
    n_train_per_class: int = 24,
    n_val_per_class: int = 30,
    n_test_per_class: int = 40,
    img_size: int = 32,
    seed: int = SEED,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Sinh tập ảnh BGR (N, 32, 32, 3) uint8 với 2 cặp lớp chung tông màu, Train hẹp và Val/Test biến thiên rộng."""
    rng = np.random.default_rng(seed)

    def render_split(n_per_class: int, wide_domain: bool) -> tuple[np.ndarray, np.ndarray]:
        images: list[np.ndarray] = []
        labels: list[int] = []
        for cls_idx in range(len(CLASS_NAMES)):
            for _ in range(n_per_class):
                if not wide_domain:
                    # Tập Train: nền tối cố định, vật thể nằm gần góc trên-trái (12..14) để Baseline học vẹt vị trí
                    bg_bgr = np.array([26.0, 30.0, 34.0], dtype=np.float32)
                    cx = int(rng.integers(12, 15))
                    cy = int(rng.integers(12, 15))
                    radius = 8
                    angle = float(rng.uniform(-3.0, 3.0))
                    scale = 1.0
                else:
                    # Tập Val/Test: nền đa dạng, vật thể dịch chuyển toàn khung (9..23), xoay, co giãn, đổi sáng
                    bg_bgr = rng.integers(15, 100, size=(3,), dtype=np.int32).astype(np.float32)
                    cx = int(rng.integers(9, 24))
                    cy = int(rng.integers(9, 24))
                    radius = int(rng.integers(7, 10))
                    angle = float(rng.uniform(-18.0, 18.0))
                    scale = float(rng.uniform(0.85, 1.15))

                canvas = np.broadcast_to(bg_bgr, (img_size, img_size, 3)).copy()
                fg_layer = np.zeros((img_size, img_size, 3), dtype=np.float32)
                mask_layer = np.zeros((img_size, img_size), dtype=np.uint8)

                if cls_idx == 0:  # red_triangle_up (BGR: R cao)
                    color_bgr = (28.0, 42.0, float(rng.integers(185, 240)))
                    pts = np.array(
                        [[cx, cy - radius], [cx - radius, cy + radius], [cx + radius, cy + radius]],
                        dtype=np.int32,
                    )
                    cv2.fillPoly(fg_layer, [pts], color_bgr)
                    cv2.fillPoly(mask_layer, [pts], 255)
                elif cls_idx == 1:  # red_square (cùng màu đỏ với lớp 0, khác hình dạng)
                    color_bgr = (28.0, 42.0, float(rng.integers(185, 240)))
                    half = max(4, radius - 1)
                    cv2.rectangle(fg_layer, (cx - half, cy - half), (cx + half, cy + half), color_bgr, thickness=-1)
                    cv2.rectangle(mask_layer, (cx - half, cy - half), (cx + half, cy + half), 255, thickness=-1)
                elif cls_idx == 2:  # blue_triangle_up (BGR: B cao)
                    color_bgr = (float(rng.integers(185, 240)), 65.0, 32.0)
                    pts = np.array(
                        [[cx, cy - radius], [cx - radius, cy + radius], [cx + radius, cy + radius]],
                        dtype=np.int32,
                    )
                    cv2.fillPoly(fg_layer, [pts], color_bgr)
                    cv2.fillPoly(mask_layer, [pts], 255)
                else:  # blue_square (cùng màu xanh dương với lớp 2, khác hình dạng)
                    color_bgr = (float(rng.integers(185, 240)), 65.0, 32.0)
                    half = max(4, radius - 1)
                    cv2.rectangle(fg_layer, (cx - half, cy - half), (cx + half, cy + half), color_bgr, thickness=-1)
                    cv2.rectangle(mask_layer, (cx - half, cy - half), (cx + half, cy + half), 255, thickness=-1)

                rot_mat = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, scale)
                fg_rot = cv2.warpAffine(fg_layer, rot_mat, (img_size, img_size), flags=cv2.INTER_LINEAR)
                mask_rot = cv2.warpAffine(mask_layer, rot_mat, (img_size, img_size), flags=cv2.INTER_NEAREST) > 0
                canvas[mask_rot] = fg_rot[mask_rot]

                if wide_domain:
                    alpha_c = float(rng.uniform(0.70, 1.30))
                    beta_b = float(rng.uniform(-28.0, 28.0))
                    canvas = canvas * alpha_c + beta_b
                    # Thêm che khuất cục bộ nhẹ trên 30% mẫu Val/Test
                    if rng.random() < 0.30:
                        ox = int(rng.integers(4, 22))
                        oy = int(rng.integers(4, 22))
                        canvas[oy : oy + 7, ox : ox + 7] = float(rng.integers(60, 180))
                    noise_std = 20.0
                else:
                    noise_std = 5.0

                noise = rng.normal(0.0, noise_std, size=canvas.shape).astype(np.float32)
                img_uint8 = np.clip(canvas + noise, 0, 255).astype(np.uint8)
                images.append(img_uint8)
                labels.append(cls_idx)

        perm = rng.permutation(len(images))
        return np.stack(images, axis=0)[perm], np.array(labels, dtype=np.int64)[perm]

    train_set = render_split(n_train_per_class, wide_domain=False)
    val_set = render_split(n_val_per_class, wide_domain=True)
    test_set = render_split(n_test_per_class, wide_domain=True)
    return train_set, val_set, test_set


class CompactAugCNN(nn.Module):
    """Mạng CNN nhỏ gọn phân loại ảnh RGB 32x32 trên CPU."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Linear(32 * 16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(x), 1))


def apply_batch_geo_color_aug(x_batch: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Áp dụng tăng cường hình học (lật ngang, dịch chuyển/xoay/co giãn) và đổi sáng/tương phản theo batch."""
    n, _, _, _ = x_batch.shape
    out = x_batch.clone()

    # 1. Lật ngang ngẫu nhiên với p = 0.5 cho từng ảnh trong batch
    flip_mask = rng.random(n) < 0.5
    if np.any(flip_mask):
        idx = torch.from_numpy(np.where(flip_mask)[0]).long()
        out[idx] = torch.flip(out[idx], dims=[3])

    # 2. Biến đổi Affine ngẫu nhiên (xoay +-20 độ, co giãn 0.85..1.15, dịch +-18%) bằng grid_sample
    angles = np.deg2rad(rng.uniform(-20.0, 20.0, size=n))
    scales = rng.uniform(0.85, 1.15, size=n)
    tx = rng.uniform(-0.18, 0.18, size=n)
    ty = rng.uniform(-0.18, 0.18, size=n)
    cos_a = np.cos(angles) / scales
    sin_a = np.sin(angles) / scales
    theta = np.zeros((n, 2, 3), dtype=np.float32)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(torch.from_numpy(theta), size=out.size(), align_corners=False)
    out = F.grid_sample(out, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # 3. Color jitter (tương phản và độ sáng) giữ trong [0, 1]
    contrast = torch.from_numpy(rng.uniform(0.75, 1.25, size=(n, 1, 1, 1)).astype(np.float32))
    brightness = torch.from_numpy(rng.uniform(-0.12, 0.12, size=(n, 1, 1, 1)).astype(np.float32))
    return torch.clamp(out * contrast + brightness, 0.0, 1.0)


def sample_cutmix_or_mixup_batch(
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    num_classes: int,
    rng: np.random.Generator,
    alpha: float = 0.4,
    cutmix_prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tạo mini-batch tăng cường bằng Mixup hoặc CutMix cùng nhãn mềm (N, K)."""
    batch_size, _, height, width = x_batch.shape
    y_onehot = F.one_hot(y_batch, num_classes=num_classes).float()
    perm = torch.from_numpy(rng.permutation(batch_size)).long()
    x_shuffled = x_batch[perm]
    y_shuffled = y_onehot[perm]

    lam = float(rng.beta(alpha, alpha))
    if rng.random() >= cutmix_prob:
        # Mixup trên toàn batch
        mixed_x = lam * x_batch + (1.0 - lam) * x_shuffled
        mixed_y = lam * y_onehot + (1.0 - lam) * y_shuffled
        return mixed_x, mixed_y

    # CutMix: chọn tâm ngẫu nhiên và kích thước tỷ lệ với sqrt(1 - lam)
    cut_ratio = float(np.sqrt(1.0 - lam))
    cut_w = max(1, int(round(width * cut_ratio)))
    cut_h = max(1, int(round(height * cut_ratio)))
    cx = int(rng.integers(0, width))
    cy = int(rng.integers(0, height))
    x1 = max(0, cx - cut_w // 2)
    x2 = min(width, cx + (cut_w - cut_w // 2))
    y1 = max(0, cy - cut_h // 2)
    y2 = min(height, cy + (cut_h - cut_h // 2))

    mixed_x = x_batch.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x_shuffled[:, :, y1:y2, x1:x2]
    lam_adj = 1.0 - float((x2 - x1) * (y2 - y1)) / float(width * height)
    mixed_y = lam_adj * y_onehot + (1.0 - lam_adj) * y_shuffled
    return mixed_x, mixed_y


def evaluate_model(
    model: nn.Module,
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
) -> tuple[float, float, float]:
    """Đánh giá loss, accuracy và độ tự tin trung bình trên các mẫu dự đoán sai."""
    model.eval()
    with torch.no_grad():
        logits = model(x_tensor)
        loss = float(F.cross_entropy(logits, y_tensor).item())
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        acc = float((preds == y_tensor).float().mean().item())
        wrong_mask = preds != y_tensor
        if bool(wrong_mask.any()):
            wrong_conf = float(probs[wrong_mask].max(dim=1).values.mean().item())
        else:
            wrong_conf = 0.0
    return loss, acc, wrong_conf


def train_strategy(
    mode: str,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    init_state: dict[str, torch.Tensor],
    train_mean: torch.Tensor,
    train_std: torch.Tensor,
    epochs: int = 24,
    batch_size: int = 24,
) -> dict[str, float]:
    """Huấn luyện cùng một kiến trúc khởi tạo giống hệt nhau theo 3 chiến lược tăng cường dữ liệu."""
    local_rng = np.random.default_rng(SEED + 100)
    torch.manual_seed(SEED + 100)

    model = CompactAugCNN(num_classes=len(CLASS_NAMES))
    model.load_state_dict({k: v.clone() for k, v in init_state.items()})
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)

    best_val_acc = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    n_samples = x_train.shape[0]

    for _ in range(epochs):
        model.train()
        perm = torch.from_numpy(local_rng.permutation(n_samples)).long()
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]

            if mode in {"geo_color", "geo_color_cutmix"}:
                xb = apply_batch_geo_color_aug(xb, local_rng)

            xb_norm = (xb - train_mean) / train_std

            optimizer.zero_grad()
            if mode == "geo_color_cutmix":
                xb_mix, yb_soft = sample_cutmix_or_mixup_batch(
                    xb_norm, yb, num_classes=len(CLASS_NAMES), rng=local_rng, alpha=0.25, cutmix_prob=0.4
                )
                logits = model(xb_mix)
                log_probs = F.log_softmax(logits, dim=1)
                loss = -(yb_soft * log_probs).sum(dim=1).mean()
            else:
                logits = model(xb_norm)
                loss = F.cross_entropy(logits, yb)

            loss.backward()
            optimizer.step()

        _, val_acc, _ = evaluate_model(model, x_val, y_val)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    train_loss, train_acc, _ = evaluate_model(model, (x_train - train_mean) / train_std, y_train)
    val_loss, val_acc, _ = evaluate_model(model, x_val, y_val)
    test_loss, test_acc, wrong_conf = evaluate_model(model, x_test, y_test)
    return {
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "gap": train_acc - test_acc,
        "wrong_conf": wrong_conf,
    }


def run_augmentation_experiment() -> None:
    """Chạy đối chứng 3 chiến lược augmentation và kiểm tra torchvision ResNet18 offline."""
    print("\n=== 3. Thực nghiệm Augmentation trên CNN 32x32 (CPU) ===")
    set_seed(SEED)
    (tr_bgr, y_tr), (va_bgr, y_va), (te_bgr, y_te) = generate_shift_lighting_dataset()

    # Đưa về tensor RGB [0, 1], ghi nhận thống kê mean/std chỉ trên Train và chuẩn hóa sau bước aug [0, 1]
    x_tr_01 = bgr_uint8_to_nchw_float32(tr_bgr)
    x_va_01 = bgr_uint8_to_nchw_float32(va_bgr)
    x_te_01 = bgr_uint8_to_nchw_float32(te_bgr)
    train_mean = x_tr_01.mean(axis=(0, 2, 3), keepdims=True)
    train_std = np.clip(x_tr_01.std(axis=(0, 2, 3), keepdims=True), 1e-6, None)
    mean_t = torch.from_numpy(train_mean)
    std_t = torch.from_numpy(train_std)

    x_tr_t = torch.from_numpy(x_tr_01)
    x_va_t = (torch.from_numpy(x_va_01) - mean_t) / std_t
    x_te_t = (torch.from_numpy(x_te_01) - mean_t) / std_t
    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va)
    y_te_t = torch.from_numpy(y_te)

    # Kiểm chứng API torchvision.transforms.v2 và torchvision ResNet18 offline (weights=None)
    tv_v2_pipeline = v2.Compose(
        [
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomAffine(degrees=20.0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
            v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
        ]
    )
    sample_aug_v2 = tv_v2_pipeline(x_tr_t[0])
    resnet_check = tv_models.resnet18(weights=None, num_classes=len(CLASS_NAMES))
    resnet_check.eval()
    with torch.no_grad():
        res_out = resnet_check((x_tr_t[:2] - mean_t) / std_t)
    print(
        f"Dataset Train/Val/Test: {tuple(x_tr_t.shape)} / {tuple(x_va_t.shape)} / {tuple(x_te_t.shape)}"
    )
    print(
        f"transforms.v2 sample shape: {tuple(sample_aug_v2.shape)} | "
        f"ResNet18 (weights=None) check: {tuple(x_tr_t[:2].shape)} -> {tuple(res_out.shape)}"
    )
    print(f"Train RGB mean={[round(float(v), 4) for v in train_mean.ravel()]} | std={[round(float(v), 4) for v in train_std.ravel()]}")

    torch.manual_seed(SEED)
    base_model = CompactAugCNN(num_classes=len(CLASS_NAMES))
    init_state = {k: v.clone() for k, v in base_model.state_dict().items()}

    strategies = [
        ("baseline", "Baseline (No Aug)"),
        ("geo_color", "Geo + Color Aug"),
        ("geo_color_cutmix", "Geo + Color + Mixup/CutMix"),
    ]
    for mode, label in strategies:
        res = train_strategy(
            mode=mode,
            x_train=x_tr_t,
            y_train=y_tr_t,
            x_val=x_va_t,
            y_val=y_va_t,
            x_test=x_te_t,
            y_test=y_te_t,
            init_state=init_state,
            train_mean=mean_t,
            train_std=std_t,
        )
        print(
            f"{label:28s} | TrainAcc={res['train_acc']:.4f} | ValAcc={res['val_acc']:.4f} | "
            f"TestAcc={res['test_acc']:.4f} | Gap={res['gap']:+.4f} | WrongConf={res['wrong_conf']:.4f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    demo_5x5_bgr_and_flip_bbox()
    demo_5x5_mixup_cutmix()
    run_augmentation_experiment()
    print(f"\nTổng thời gian chạy CPU: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
