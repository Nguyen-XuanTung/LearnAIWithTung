"""CV-16: Dự án Computer Vision hoàn chỉnh - Phân vùng ngữ nghĩa và nhận diện hình dạng đa đối tượng."""

from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.models as tv_models

SEED = 42
IMG_SIZE = 32
SEG_CLASSES = ["background", "circle", "square", "triangle"]
SHAPE_CLASSES = ["circle", "square", "triangle"]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Cố định seed cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: bgr_rgb_and_hand_metrics | Chuẩn hóa BGR/RGB sang NCHW và kiểm chứng IoU, Dice, BBox bằng tay ===
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _hwc_uint8_to_nchw_float32(
    images: np.ndarray,
    is_bgr: bool,
    mean: tuple[float, float, float] | np.ndarray,
    std: tuple[float, float, float] | np.ndarray,
    name: str,
) -> np.ndarray:
    """Bộ chuyển đổi dùng chung từ ảnh HWC/NHWC uint8 sang tensor NCHW RGB float32."""
    arr = np.asarray(images)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0 or arr.shape[-1] != 3:
        raise ValueError(f"{name} phải có dạng (H, W, 3) hoặc (N, H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError(f"{name} phải có kiểu uint8 trong đoạn [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    if mean_arr.shape != (3,) or std_arr.shape != (3,) or np.any(std_arr <= 0):
        raise ValueError("mean và std phải có 3 phần tử và mọi giá trị std > 0.")

    rgb_batch = (arr[..., ::-1] if is_bgr else arr).astype(np.float32) / 255.0
    nchw = np.transpose(rgb_batch, (0, 3, 1, 2))
    return (nchw - mean_arr.reshape(1, 3, 1, 1)) / std_arr.reshape(1, 3, 1, 1)


def bgr_uint8_to_nchw_float32(
    images_bgr: np.ndarray,
    mean: tuple[float, float, float] | np.ndarray = IMAGENET_MEAN,
    std: tuple[float, float, float] | np.ndarray = IMAGENET_STD,
) -> np.ndarray:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang PyTorch RGB (N, 3, H, W) float32."""
    return _hwc_uint8_to_nchw_float32(images_bgr, is_bgr=True, mean=mean, std=std, name="images_bgr")


def rgb_uint8_to_nchw_float32(
    images_rgb: np.ndarray,
    mean: tuple[float, float, float] | np.ndarray = IMAGENET_MEAN,
    std: tuple[float, float, float] | np.ndarray = IMAGENET_STD,
) -> np.ndarray:
    """Chuyển ảnh PIL/RGB (H, W, 3) hoặc (N, H, W, 3) uint8 sang PyTorch RGB (N, 3, H, W) float32."""
    return _hwc_uint8_to_nchw_float32(images_rgb, is_bgr=False, mean=mean, std=std, name="images_rgb")


def compute_segmentation_iou_dice(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    num_classes: int,
) -> dict[str, object]:
    """Tính IoU và Dice theo từng lớp cho mặt nạ nhãn nguyên (H, W) hoặc (N, H, W)."""
    pred = np.asarray(pred_mask, dtype=np.int64)
    true = np.asarray(true_mask, dtype=np.int64)
    if pred.shape != true.shape:
        raise ValueError("pred_mask và true_mask phải có cùng kích thước.")

    iou_per_class: list[float] = []
    dice_per_class: list[float] = []
    present_fg: list[float] = []
    present_fg_dice: list[float] = []

    for c in range(num_classes):
        pred_c = pred == c
        true_c = true == c
        inter = int(np.logical_and(pred_c, true_c).sum())
        union = int(np.logical_or(pred_c, true_c).sum())
        denom_dice = int(pred_c.sum() + true_c.sum())
        iou = inter / union if union > 0 else 1.0
        dice = (2.0 * inter) / denom_dice if denom_dice > 0 else 1.0
        iou_per_class.append(float(iou))
        dice_per_class.append(float(dice))
        if c > 0 and union > 0:
            present_fg.append(float(iou))
            present_fg_dice.append(float(dice))

    pixel_acc = float(np.mean(pred == true))
    fg_miou = float(np.mean(present_fg)) if present_fg else 1.0
    fg_mdice = float(np.mean(present_fg_dice)) if present_fg_dice else 1.0
    return {
        "pixel_acc": pixel_acc,
        "iou_per_class": iou_per_class,
        "dice_per_class": dice_per_class,
        "all_miou": float(np.mean(iou_per_class)),
        "fg_miou": fg_miou,
        "fg_mdice": fg_mdice,
    }


def compute_box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Tính IoU giữa hai bounding box dạng nửa mở (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union_area = area_a + area_b - inter_area
    return float(inter_area / union_area) if union_area > 0 else 0.0


def verify_hand_worked_examples() -> dict[str, np.ndarray]:
    """Kiểm chứng ví dụ tính tay trên mảnh ảnh 5x5, mask 5x5 và bounding box."""
    print("=== 1. Tính tay trên ảnh và mask 5x5 ===")
    patch_bgr = np.full((5, 5, 3), fill_value=[80, 100, 120], dtype=np.uint8)
    patch_bgr[1:4, 1:4] = np.array([30, 180, 210], dtype=np.uint8)

    tensor_5x5 = bgr_uint8_to_nchw_float32(patch_bgr)
    center_norm = [round(float(v), 4) for v in tensor_5x5[0, :, 2, 2]]
    print(f"Ảnh BGR {patch_bgr.shape} -> tensor {tensor_5x5.shape}")
    print(f"Pixel tâm BGR {patch_bgr[2, 2].tolist()} -> RGB {patch_bgr[2, 2, ::-1].tolist()}")
    print(f"Sau chuẩn hóa ImageNet: {center_norm}")

    gt_mask = np.zeros((5, 5), dtype=np.int64)
    gt_mask[1:4, 1:4] = 1
    pred_mask = np.zeros((5, 5), dtype=np.int64)
    pred_mask[2:5, 2:5] = 1

    seg_rep = compute_segmentation_iou_dice(pred_mask, gt_mask, num_classes=2)
    bbox_iou = compute_box_iou((1, 1, 4, 4), (2, 2, 5, 5))
    print(f"Mask: PixelAcc {seg_rep['pixel_acc']:.4f}")
    print(f"IoU nền {seg_rep['iou_per_class'][0]:.4f}, vật {seg_rep['iou_per_class'][1]:.4f}")
    print(f"Dice nền {seg_rep['dice_per_class'][0]:.4f}, vật {seg_rep['dice_per_class'][1]:.4f}")
    print(f"Hộp (1,1,4,4) và (2,2,5,5): IoU {bbox_iou:.4f}")
    return {"gt_mask": gt_mask, "pred_mask": pred_mask}


# === SNIPPET: synthetic_dataset_and_augment | Sinh dữ liệu đa đối tượng 32x32 BGR và tăng cường đồng bộ ===
# Bốn bảng màu BGR dùng chung. Lớp c (1 tròn, 2 vuông, 3 tam giác) lấy bảng c - 1 với xác suất 0,55,
# còn lại chọn ngẫu nhiên trong cả bốn bảng: màu gợi ý lớp nhưng không quyết định lớp.
SHARED_PALETTES_BGR = [
    ((30, 75), (45, 95), (185, 245)),    # Đỏ cam
    ((185, 245), (55, 110), (30, 75)),   # Xanh lam
    ((40, 85), (175, 235), (45, 95)),    # Xanh lục
    ((25, 65), (170, 225), (185, 240)),  # Vàng hổ phách
]


def generate_multi_object_dataset(
    n_samples: int = 360,
    img_size: int = IMG_SIZE,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sinh tập ảnh 32x32 BGR uint8 gồm 2-3 hình học chia sẻ bảng màu, mặt nạ (N, 32, 32) và nhãn (N, 3)."""
    rng = np.random.default_rng(seed)
    images_bgr = np.zeros((n_samples, img_size, img_size, 3), dtype=np.uint8)
    masks = np.zeros((n_samples, img_size, img_size), dtype=np.int64)
    shape_targets = np.zeros((n_samples, 3), dtype=np.float32)

    for i in range(n_samples):
        base_bg = rng.integers(18, 48, size=(3,), dtype=np.int32)
        grad_x = np.linspace(-10.0, 10.0, img_size, dtype=np.float32).reshape(1, img_size, 1)
        grad_y = np.linspace(-8.0, 8.0, img_size, dtype=np.float32).reshape(img_size, 1, 1)
        canvas = np.zeros((img_size, img_size, 3), dtype=np.float32)
        canvas[:] = base_bg + grad_x + grad_y

        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        n_objs = int(rng.integers(2, 4))
        chosen_shapes = rng.choice([1, 2, 3], size=n_objs, replace=True)

        anchors = [(9, 9), (22, 10), (10, 22), (22, 22), (16, 16)]
        order = rng.permutation(len(anchors))[:n_objs]

        for obj_idx, cls_id in enumerate(chosen_shapes):
            ax, ay = anchors[int(order[obj_idx])]
            cx = int(np.clip(ax + rng.integers(-2, 3), 6, img_size - 7))
            cy = int(np.clip(ay + rng.integers(-2, 3), 6, img_size - 7))
            rad = int(rng.integers(5, 8))

            # Lấy màu từ bảng chung có thiên hướng nhẹ theo lớp để vẫn nhạy cảm với tráo kênh BGR/RGB
            pal_idx = int(cls_id - 1) if rng.random() < 0.55 else int(rng.integers(0, len(SHARED_PALETTES_BGR)))
            b_rng, g_rng, r_rng = SHARED_PALETTES_BGR[pal_idx]
            color_bgr = (
                int(rng.integers(b_rng[0], b_rng[1])),
                int(rng.integers(g_rng[0], g_rng[1])),
                int(rng.integers(r_rng[0], r_rng[1])),
            )

            if cls_id == 1:
                cv2.circle(canvas, (cx, cy), rad, color_bgr, thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(mask, (cx, cy), rad, int(cls_id), thickness=-1)
            elif cls_id == 2:
                half = rad - 1
                cv2.rectangle(canvas, (cx - half, cy - half), (cx + half, cy + half), color_bgr, thickness=-1)
                cv2.rectangle(mask, (cx - half, cy - half), (cx + half, cy + half), int(cls_id), thickness=-1)
            else:
                pts = np.array(
                    [[cx, cy - rad], [cx - rad, cy + rad - 1], [cx + rad, cy + rad - 1]],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [pts], color_bgr, lineType=cv2.LINE_AA)
                cv2.fillPoly(mask, [pts], int(cls_id))

        if rng.random() < 0.45:
            canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.65)
        noise = rng.normal(0.0, 12.0, size=canvas.shape).astype(np.float32)
        images_bgr[i] = np.clip(canvas + noise, 0, 255).astype(np.uint8)
        masks[i] = mask.astype(np.int64)
        for cls_id in (1, 2, 3):
            if np.any(masks[i] == cls_id):
                shape_targets[i, cls_id - 1] = 1.0

    return images_bgr, masks, shape_targets


def augment_batch_sync(x_batch: torch.Tensor, y_mask: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Lật ngang đồng bộ theo từng mẫu trên cả tensor ảnh (N, C, H, W) và mask (N, H, W)."""
    flip_mask = torch.from_numpy(rng.random(x_batch.size(0)) < 0.5)
    if not torch.any(flip_mask):
        return x_batch, y_mask
    x_aug = x_batch.clone()
    y_aug = y_mask.clone()
    x_aug[flip_mask] = torch.flip(x_aug[flip_mask], dims=[3])
    y_aug[flip_mask] = torch.flip(y_aug[flip_mask], dims=[2])
    return x_aug, y_aug


def prepare_dataset_splits() -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Sinh dữ liệu 360 ảnh 32x32, chia Train/Val/Test không rò rỉ và chuẩn hóa NCHW."""
    x_bgr, y_masks, y_shapes = generate_multi_object_dataset(n_samples=360, img_size=IMG_SIZE, seed=SEED)
    idx_all = np.arange(len(x_bgr))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.30, random_state=SEED)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=SEED)

    x_tr_bgr, x_va_bgr, x_te_bgr = x_bgr[idx_tr], x_bgr[idx_va], x_bgr[idx_te]
    m_tr, m_va, m_te = y_masks[idx_tr], y_masks[idx_va], y_masks[idx_te]
    s_tr, s_va, s_te = y_shapes[idx_tr], y_shapes[idx_va], y_shapes[idx_te]

    x_tr_rgb_01 = x_tr_bgr[..., ::-1].astype(np.float32) / 255.0
    train_mean = x_tr_rgb_01.mean(axis=(0, 1, 2))
    train_std = x_tr_rgb_01.std(axis=(0, 1, 2))

    x_tr = torch.from_numpy(bgr_uint8_to_nchw_float32(x_tr_bgr, mean=train_mean, std=train_std))
    x_va = torch.from_numpy(bgr_uint8_to_nchw_float32(x_va_bgr, mean=train_mean, std=train_std))
    x_te = torch.from_numpy(bgr_uint8_to_nchw_float32(x_te_bgr, mean=train_mean, std=train_std))

    print("\n=== 2. Dữ liệu: 360 ảnh 32x32, 2 tới 3 hình mỗi ảnh ===")
    print(f"Train {len(x_tr)}, Val {len(x_va)}, Test {len(x_te)} ảnh")
    print(f"mean RGB của Train: {[round(float(v), 3) for v in train_mean]}")
    print(f"std RGB của Train: {[round(float(v), 3) for v in train_std]}")
    pct = [round(float(np.mean(m_tr == c) * 100.0), 1) for c in range(len(SEG_CLASSES))]
    print(f"% pixel nền, tròn, vuông, tam giác: {pct}")
    return (
        {"x_tr": x_tr, "x_va": x_va, "x_te": x_te},
        {"m_tr": m_tr, "m_va": m_va, "m_te": m_te, "s_tr": s_tr, "s_va": s_va, "s_te": s_te},
        x_te_bgr,
        train_mean,
        train_std,
    )


# === SNIPPET: mini_unet_and_training | Kiến trúc MiniUNet đa nhiệm vụ (Phân vùng + Phân loại hình dạng) ===
class ConvBlock(nn.Module):
    """Khối tích chập 3x3 + BatchNorm2d + ReLU gọn nhẹ cho CPU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MiniUNetMultiTask(nn.Module):
    """Encoder-Decoder gọn nhẹ cho phân vùng 4 lớp (N, 4, 32, 32) và nhận diện 3 hình dạng (N, 3)."""

    def __init__(self, num_seg_classes: int = 4, num_shape_classes: int = 3) -> None:
        super().__init__()
        self.enc1 = ConvBlock(3, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(16, 28)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(ConvBlock(28, 40), ConvBlock(40, 40))

        self.shape_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(40, num_shape_classes),
        )

        self.up2 = nn.ConvTranspose2d(40, 28, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(56, 28)
        self.up1 = nn.ConvTranspose2d(28, 16, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(32, 16)
        self.seg_head = nn.Conv2d(16, num_seg_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        shape_logits = self.shape_head(b)

        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        seg_logits = self.seg_head(d1)
        return seg_logits, shape_logits


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Tính Soft Dice Loss trung bình trên các lớp tiền cảnh (1..C-1)."""
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    probs_fg = probs[:, 1:]
    one_hot_fg = one_hot[:, 1:]
    inter = (probs_fg * one_hot_fg).sum(dim=(0, 2, 3))
    denom = probs_fg.sum(dim=(0, 2, 3)) + one_hot_fg.sum(dim=(0, 2, 3))
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def evaluate_model(
    model: nn.Module,
    x_tensor: torch.Tensor,
    y_masks: np.ndarray,
    y_shapes: np.ndarray,
) -> dict[str, object]:
    """Đánh giá phân vùng (IoU, Dice, PixelAcc) và phân loại đa nhãn hình dạng."""
    model.eval()
    with torch.no_grad():
        seg_logits, shape_logits = model(x_tensor)
    pred_masks = torch.argmax(seg_logits, dim=1).cpu().numpy()
    seg_rep = compute_segmentation_iou_dice(pred_masks, y_masks, num_classes=len(SEG_CLASSES))

    shape_probs = torch.sigmoid(shape_logits).cpu().numpy()
    shape_preds = (shape_probs >= 0.5).astype(np.float32)
    shape_acc = float(np.mean(shape_preds == y_shapes))
    exact_match = float(np.mean(np.all(shape_preds == y_shapes, axis=1)))
    return {
        **seg_rep,
        "pred_masks": pred_masks,
        "shape_probs": shape_probs,
        "shape_acc": shape_acc,
        "shape_exact": exact_match,
    }


def train_mini_unet_with_checkpoint(
    tensors: dict[str, torch.Tensor],
    arrays: dict[str, np.ndarray],
    train_mean: np.ndarray,
    train_std: np.ndarray,
    rng: np.random.Generator,
    ckpt_path: Path,
) -> tuple[MiniUNetMultiTask, int, list[float]]:
    """Kiểm tra shape ResNet-18 offline, huấn luyện MiniUNetMultiTask và lưu checkpoint weights_only=True."""
    x_tr, x_va = tensors["x_tr"], tensors["x_va"]
    ref_backbone = tv_models.resnet18(weights=None, num_classes=len(SHAPE_CLASSES))
    ref_backbone.eval()
    with torch.no_grad():
        ref_out = ref_backbone(x_tr[:2])
    print(f"ResNet-18 nhận {tuple(x_tr[:2].shape)} -> {tuple(ref_out.shape)}")

    model = MiniUNetMultiTask(num_seg_classes=len(SEG_CLASSES), num_shape_classes=len(SHAPE_CLASSES))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
    ce_loss_fn = nn.CrossEntropyLoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()
    train_loader = DataLoader(
        TensorDataset(x_tr, torch.from_numpy(arrays["m_tr"]), torch.from_numpy(arrays["s_tr"])),
        batch_size=64,
        shuffle=True,
    )

    print("\n=== 3. Huấn luyện 15 epoch, giữ epoch có val fg_mIoU cao nhất ===")
    print(f"MiniUNetMultiTask: {n_params:,} tham số")
    best_val_miou, best_epoch = -1.0, 0
    history: list[float] = []
    for epoch in range(1, 16):
        model.train()
        for xb, mb, sb in train_loader:
            xb_aug, mb_aug = augment_batch_sync(xb, mb, rng)
            optimizer.zero_grad(set_to_none=True)
            seg_logits, shape_logits = model(xb_aug)
            loss = ce_loss_fn(seg_logits, mb_aug) + 0.7 * soft_dice_loss(seg_logits, mb_aug) + 0.3 * bce_loss_fn(shape_logits, sb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_rep = evaluate_model(model, x_va, arrays["m_va"], arrays["s_va"])
        history.append(float(val_rep["fg_miou"]))
        if float(val_rep["fg_miou"]) > best_val_miou:
            best_val_miou = float(val_rep["fg_miou"])
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "train_mean": train_mean.tolist(),
                    "train_std": train_std.tolist(),
                },
                ckpt_path,
            )
            torch.save(model.state_dict(), ckpt_path.with_name("best_weights_only.pt"))
        if epoch in (1, 5, 10, 15):
            print(f"  epoch {epoch:2d}: val fg_mIoU {val_rep['fg_miou']:.2f}")

    print(f"Checkpoint giữ lại: epoch {best_epoch}")
    ckpt = torch.load(ckpt_path, weights_only=True)
    best_model = MiniUNetMultiTask(num_seg_classes=len(SEG_CLASSES), num_shape_classes=len(SHAPE_CLASSES))
    best_model.load_state_dict(ckpt["model_state_dict"])
    best_model.eval()
    print(f"Nạp lại với weights_only=True, có mean/std: {'train_mean' in ckpt}")
    return best_model, best_epoch, history


# === SNIPPET: eval_error_analysis_and_user_image | Phân tích mẫu sai và suy luận ảnh người dùng bằng OpenCV/PIL ===
def extract_boxes_from_mask(mask: np.ndarray, min_pixels: int = 8) -> list[dict[str, object]]:
    """Trích xuất bounding box (x1, y1, x2, y2) từng đối tượng từ mặt nạ phân vùng."""
    detections: list[dict[str, object]] = []
    for cls_id in (1, 2, 3):
        binary = (mask == cls_id).astype(np.uint8)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for comp_idx in range(1, n_labels):
            area = int(stats[comp_idx, cv2.CC_STAT_AREA])
            if area < min_pixels:
                continue
            x = int(stats[comp_idx, cv2.CC_STAT_LEFT])
            y = int(stats[comp_idx, cv2.CC_STAT_TOP])
            w = int(stats[comp_idx, cv2.CC_STAT_WIDTH])
            h = int(stats[comp_idx, cv2.CC_STAT_HEIGHT])
            detections.append(
                {
                    "class": SEG_CLASSES[cls_id],
                    "bbox": (x, y, x + w, y + h),
                    "area": area,
                }
            )
    return detections


def read_image_rgb(
    image_path: str | Path,
    backend: str = "cv2",
    target_size: tuple[int, int] = (IMG_SIZE, IMG_SIZE),
) -> np.ndarray:
    """Đọc tệp ảnh bằng OpenCV hoặc PIL, trả mảng RGB uint8 đúng cỡ target_size."""
    path_str = str(image_path)
    if backend == "cv2":
        img_bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Không đọc được ảnh từ đường dẫn: {path_str}")
        if (img_bgr.shape[1], img_bgr.shape[0]) != target_size:
            img_bgr = cv2.resize(img_bgr, target_size, interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if backend == "pil":
        with Image.open(path_str) as pil_img:
            pil_rgb = pil_img.convert("RGB")
            if pil_rgb.size != target_size:
                pil_rgb = pil_rgb.resize(target_size, Image.Resampling.BILINEAR)
            return np.asarray(pil_rgb, dtype=np.uint8)
    raise ValueError("backend chỉ hỗ trợ 'cv2' hoặc 'pil'.")


def predict_user_image(
    image_path: str | Path,
    model: nn.Module,
    train_mean: np.ndarray,
    train_std: np.ndarray,
    backend: str = "cv2",
) -> dict[str, object]:
    """Dự đoán mask và hình dạng cho một tệp ảnh, chuẩn hóa bằng mean/std của Train lưu trong checkpoint."""
    x_nchw = rgb_uint8_to_nchw_float32(read_image_rgb(image_path, backend), mean=train_mean, std=train_std)
    model.eval()
    with torch.no_grad():
        seg_logits, shape_logits = model(torch.from_numpy(x_nchw))
    pred_mask = torch.argmax(seg_logits, dim=1)[0].cpu().numpy()
    shape_probs = torch.sigmoid(shape_logits)[0].cpu().numpy()
    return {
        "backend": backend,
        "tensor_shape": tuple(x_nchw.shape),
        "pred_mask": pred_mask,
        "shape_probs": {SHAPE_CLASSES[idx]: round(float(p), 3) for idx, p in enumerate(shape_probs)},
        "detected_shapes": [SHAPE_CLASSES[idx] for idx, p in enumerate(shape_probs) if p >= 0.5],
        "boxes": extract_boxes_from_mask(pred_mask),
    }


def evaluate_and_analyze_errors(
    best_model: MiniUNetMultiTask,
    x_te: torch.Tensor,
    x_te_bgr: np.ndarray,
    m_te: np.ndarray,
    s_te: np.ndarray,
    train_mean: np.ndarray,
    train_std: np.ndarray,
) -> dict[str, object]:
    """Đánh giá tập Test một lần, thử hai lỗi tiền xử lý và soi các mẫu sai nhất."""
    test_rep = evaluate_model(best_model, x_te, m_te, s_te)
    iou = test_rep["iou_per_class"]
    print("\n=== 4. Test, mở đúng một lần ===")
    print(f"PixelAcc {test_rep['pixel_acc']:.2f}, fg_mIoU {test_rep['fg_miou']:.2f}")
    print(f"IoU tròn {iou[1]:.2f}, vuông {iou[2]:.2f}, tam giác {iou[3]:.2f}")
    print(f"Nhãn hình đúng {test_rep['shape_acc']:.2f}, đúng cả 3 {test_rep['shape_exact']:.2f}")

    # Lỗi 1: đưa thẳng mảng BGR của OpenCV vào mô hình học trên RGB
    x_wrong = np.transpose(x_te_bgr.astype(np.float32) / 255.0, (0, 3, 1, 2))
    x_wrong = (x_wrong - train_mean.reshape(1, 3, 1, 1)) / train_std.reshape(1, 3, 1, 1)
    bgr_rep = evaluate_model(best_model, torch.from_numpy(x_wrong), m_te, s_te)
    # Lỗi 2: chuẩn hóa bằng mean/std ImageNet thay vì mean/std của Train
    x_imnet = torch.from_numpy(bgr_uint8_to_nchw_float32(x_te_bgr))
    imnet_rep = evaluate_model(best_model, x_imnet, m_te, s_te)
    print(f"Quên BGR->RGB: fg_mIoU {bgr_rep['fg_miou']:.2f}")
    print(f"Dùng mean/std ImageNet: fg_mIoU {imnet_rep['fg_miou']:.2f}")

    print("\n=== 5. Soi lỗi ===")
    px_cm = confusion_matrix(m_te.ravel(), test_rep["pred_masks"].ravel(), labels=list(range(len(SEG_CLASSES))))
    print("Ma trận nhầm lẫn pixel, hàng thật, cột đoán:")
    print(px_cm)

    shape_probs = test_rep["shape_probs"]
    pred_bin = (shape_probs >= 0.5).astype(np.float32)
    wrong_shape_cases = []
    for i in range(len(m_te)):
        for c_idx, c_name in enumerate(SHAPE_CLASSES):
            if pred_bin[i, c_idx] != s_te[i, c_idx]:
                conf_wrong = float(shape_probs[i, c_idx] if pred_bin[i, c_idx] == 1.0 else 1.0 - shape_probs[i, c_idx])
                wrong_shape_cases.append((conf_wrong, i, c_name, int(s_te[i, c_idx]), float(shape_probs[i, c_idx])))
    wrong_shape_cases.sort(reverse=True)
    print(f"Nhãn hình sai: {len(wrong_shape_cases)} trên {s_te.size}; sai tự tin nhất:")
    for _, s_idx, cname, y_true_b, prob_v in wrong_shape_cases[:3]:
        print(f"  ảnh {s_idx}, {cname}: thật {y_true_b}, p = {prob_v:.2f}")

    # Mỗi pixel vật được gán bảng màu gần nhất; "màu quen" là bảng mà lớp của nó hay dùng
    pred_masks = test_rep["pred_masks"]
    centers = np.array([[(lo + hi) / 2 for lo, hi in pal] for pal in SHARED_PALETTES_BGR])
    dist = ((x_te_bgr[..., None, :].astype(np.float64) - centers) ** 2).sum(axis=-1)
    nearest_pal = dist.argmin(axis=-1)
    fg = m_te > 0
    own = fg & (nearest_pal == m_te - 1)
    other = fg & (nearest_pal != m_te - 1)
    own_acc = [float(np.mean(pred_masks[own & (m_te == c)] == c)) for c in (1, 2, 3)]
    other_acc = [float(np.mean(pred_masks[other & (m_te == c)] == c)) for c in (1, 2, 3)]
    print(f"Pixel vật màu quen: {int(own.sum())}, màu khác: {int(other.sum())}")
    print(f"  đoán đúng lớp: {np.mean(pred_masks[own] == m_te[own]):.0%} và {np.mean(pred_masks[other] == m_te[other]):.0%}")
    print(f"  riêng tròn: {own_acc[0]:.0%} và {other_acc[0]:.0%}")

    sample_scores = []
    for i in range(len(m_te)):
        rep_i = compute_segmentation_iou_dice(pred_masks[i], m_te[i], num_classes=len(SEG_CLASSES))
        wrong_px = int(np.sum(pred_masks[i] != m_te[i]))
        sample_scores.append((float(rep_i["fg_miou"]), wrong_px, i, rep_i["iou_per_class"]))
    sample_scores.sort(key=lambda item: (item[0], -item[1]))
    print("Ba ảnh Test có fg_mIoU thấp nhất:")
    for fg_iou, wrong_px, s_idx, per_cls in sample_scores[:3]:
        print(f"  ảnh {s_idx}: fg_mIoU {fg_iou:.2f}, sai {wrong_px}/1024 px")
    return {
        "test": test_rep,
        "pred_bgr": bgr_rep["pred_masks"],
        "cm": px_cm,
        "own_acc": own_acc,
        "other_acc": other_acc,
        "worst": [item[2] for item in sample_scores[:3]],
        "best": [item[2] for item in sorted(sample_scores, key=lambda item: (-item[0], item[1]))[:3]],
    }


def verify_user_image_backends(
    tmp_dir: Path,
    sample_bgr: np.ndarray,
    best_model: MiniUNetMultiTask,
    train_mean: np.ndarray,
    train_std: np.ndarray,
) -> dict[str, object]:
    """Kiểm chứng suy luận nhất quán giữa OpenCV và PIL trên tệp ảnh ngoài."""
    print("\n=== 6. Suy luận trên một tệp ảnh ===")
    user_img_path = tmp_dir / "user_sample.png"
    cv2.imwrite(str(user_img_path), sample_bgr)
    res_cv2 = predict_user_image(user_img_path, best_model, train_mean, train_std, backend="cv2")
    res_pil = predict_user_image(user_img_path, best_model, train_mean, train_std, backend="pil")
    masks_equal = bool(np.array_equal(res_cv2["pred_mask"], res_pil["pred_mask"]))
    print(f"Ảnh 32x32, cv2 và PIL cùng mặt nạ: {masks_equal}")
    print(f"Hình có mặt (p >= 0.5): {res_cv2['detected_shapes']}")
    for box in res_cv2["boxes"]:
        print(f"  {box['class']}: hộp {box['bbox']}, {box['area']} px")

    # Ảnh lớn hơn phải thu nhỏ về 32x32: hai thư viện nội suy khác nhau
    big_path = tmp_dir / "user_sample_96.png"
    cv2.imwrite(str(big_path), cv2.resize(sample_bgr, (96, 96), interpolation=cv2.INTER_NEAREST))
    rgb_cv2 = read_image_rgb(big_path, backend="cv2").astype(np.int64)
    rgb_pil = read_image_rgb(big_path, backend="pil").astype(np.int64)
    big_cv2 = predict_user_image(big_path, best_model, train_mean, train_std, backend="cv2")
    big_pil = predict_user_image(big_path, best_model, train_mean, train_std, backend="pil")
    n_diff = int(np.sum(big_cv2["pred_mask"] != big_pil["pred_mask"]))
    sample_rgb = sample_bgr[..., ::-1].astype(np.int64)
    print("Ảnh 96x96 thu về 32x32:")
    print(f"  trùng ảnh gốc: cv2 {np.array_equal(rgb_cv2, sample_rgb)}, PIL {np.array_equal(rgb_pil, sample_rgb)}")
    print(f"  cv2 và PIL lệch tối đa {int(np.abs(rgb_cv2 - rgb_pil).max())} mức xám")
    print(f"  mặt nạ khác nhau {n_diff}/1024 px")
    return {"user": res_cv2, "big_cv2": big_cv2["pred_mask"], "big_pil": big_pil["pred_mask"],
            "rgb_cv2": rgb_cv2, "rgb_pil": rgb_pil}


# === SNIPPET: main_run | Chạy toàn bộ dự án ===
def run_end_to_end_project() -> dict[str, object]:
    """Chạy toàn bộ dự án CV-16: dữ liệu, huấn luyện, checkpoint, phân tích sai số và suy luận ảnh ngoài."""
    rng = set_seed(SEED)
    tensors, arrays, x_te_bgr, train_mean, train_std = prepare_dataset_splits()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        best_model, best_epoch, history = train_mini_unet_with_checkpoint(
            tensors, arrays, train_mean, train_std, rng, tmp_path / "best_cv16_model.pt"
        )
        report = evaluate_and_analyze_errors(
            best_model, tensors["x_te"], x_te_bgr, arrays["m_te"], arrays["s_te"], train_mean, train_std
        )
        user = verify_user_image_backends(tmp_path, x_te_bgr[0], best_model, train_mean, train_std)
    return {"x_te_bgr": x_te_bgr, "m_te": arrays["m_te"], "s_te": arrays["s_te"], "history": history,
            "best_epoch": best_epoch, **report, **user}


def main() -> None:
    verify_hand_worked_examples()
    run_end_to_end_project()


if __name__ == "__main__":
    main()
