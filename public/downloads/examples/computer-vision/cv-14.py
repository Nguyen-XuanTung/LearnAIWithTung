"""CV-14: Phân vùng ảnh (Image Segmentation) với U-Net, IoU và Dice Loss."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.detection as tv_det_models
import torchvision.models.segmentation as tv_seg_models

SEED = 42
CLASS_NAMES = ["background", "red_circle", "green_square"]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: bgr_mask_tensor_prep | Ảnh BGR sang tensor RGB và vì sao mask phải resize bằng INTER_NEAREST ===
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def bgr_uint8_to_nchw_float32(
    images_bgr: np.ndarray,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
) -> np.ndarray:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang tensor PyTorch RGB (N, 3, H, W) float32."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError("images_bgr phải có dạng (H, W, 3) hoặc (N, H, W, 3).")
    if arr.dtype != np.uint8:
        raise ValueError("images_bgr phải có kiểu uint8 trong [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    if np.any(std_arr <= 0):
        raise ValueError("std phải có mọi phần tử > 0.")

    rgb_batch = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in arr], axis=0)
    rgb_float = rgb_batch.astype(np.float32) / 255.0
    nchw = np.transpose(rgb_float, (0, 3, 1, 2))
    return (nchw - mean_arr) / std_arr


def demo_5x5_prep_and_mask_resize() -> dict[str, np.ndarray]:
    """Ảnh 5x5 BGR sang RGB, và mask nhãn {0, 2} phóng từ 4x4 lên 5x5 bằng hai kiểu nội suy."""
    print("=== 1. Ảnh BGR 5x5 và resize mask ===")
    patch_bgr = np.full((5, 5, 3), fill_value=[90, 50, 30], dtype=np.uint8)
    patch_bgr[1:4, 1:4] = np.array([40, 200, 30], dtype=np.uint8)  # BGR=(40,200,30) -> RGB=(30,200,40)
    tensor_nchw = bgr_uint8_to_nchw_float32(patch_bgr)
    center_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)[2, 2].tolist()
    print(f"Pixel (2,2) BGR {patch_bgr[2, 2].tolist()} -> RGB {center_rgb}")
    print(f"Tensor chuẩn hóa ImageNet: {tensor_nchw.shape}")

    mask_4x4 = np.array([[0, 0, 2, 2]] * 4, dtype=np.uint8)
    resized_nearest = cv2.resize(mask_4x4, (5, 5), interpolation=cv2.INTER_NEAREST)
    resized_linear = cv2.resize(mask_4x4, (5, 5), interpolation=cv2.INTER_LINEAR)
    print("Mask 4x4 nhãn [0, 2] phóng lên 5x5:")
    print(f"INTER_NEAREST: nhãn {np.unique(resized_nearest).tolist()}")
    print(f"INTER_LINEAR: nhãn {np.unique(resized_linear).tolist()}")
    print(f"Hàng 0, INTER_LINEAR: {resized_linear[0].tolist()}")
    return {"nearest": resized_nearest, "linear": resized_linear}


# === SNIPPET: hand_worked_iou_dice | Tính tay Pixel Accuracy, IoU, Dice và Soft Dice trên lưới 5x5 ===
def compute_binary_seg_metrics(
    pred_probs: np.ndarray,
    target_mask: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, float | int]:
    """Tính TP, FP, FN, TN, Pixel Accuracy, IoU, Dice, BCE và Soft Dice Loss cho mặt nạ nhị phân."""
    p = np.asarray(pred_probs, dtype=np.float64)
    y = np.asarray(target_mask, dtype=np.float64)
    if p.shape != y.shape or p.size == 0:
        raise ValueError("pred_probs và target_mask phải có cùng kích thước khác rỗng.")

    p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    soft_dice = float((2.0 * np.sum(p * y) + eps) / (np.sum(p) + np.sum(y) + eps))
    soft_dice_loss = 1.0 - soft_dice

    pred_bin = (p >= threshold).astype(np.int64)
    true_bin = (y >= 0.5).astype(np.int64)
    tp = int(np.sum((pred_bin == 1) & (true_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (true_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (true_bin == 1)))
    tn = int(np.sum((pred_bin == 0) & (true_bin == 0)))

    pixel_acc = (tp + tn) / (tp + fp + fn + tn)
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pixel_acc": float(pixel_acc),
        "iou": float(iou),
        "dice": float(dice),
        "bce": bce,
        "soft_dice": soft_dice,
        "soft_dice_loss": float(soft_dice_loss),
    }


def compute_multiclass_iou(pred_mask: np.ndarray, target_mask: np.ndarray, num_classes: int) -> dict[str, object]:
    """Tính Pixel Accuracy, IoU từng lớp và Mean IoU (mIoU); lớp không có ở cả hai mask bị bỏ qua."""
    pred = np.asarray(pred_mask, dtype=np.int64)
    true = np.asarray(target_mask, dtype=np.int64)
    ious: list[float] = []
    for c in range(num_classes):
        inter = int(np.sum((pred == c) & (true == c)))
        union = int(np.sum((pred == c) | (true == c)))
        ious.append(inter / union if union > 0 else float("nan"))
    valid_ious = [v for v in ious if not np.isnan(v)]
    pixel_acc = float(np.mean(pred == true))
    return {
        "pixel_acc": pixel_acc,
        "per_class_iou": ious,
        "miou": float(np.mean(valid_ious)) if valid_ious else 0.0,
    }


def verify_hand_worked_example() -> dict[str, np.ndarray]:
    """Lưới 5x5 nhị phân (độ đo và loss) và lưới 5x5 ba lớp (mIoU)."""
    print("\n=== 2. Tính tay trên lưới 5x5 ===")
    y_true = np.zeros((5, 5), dtype=np.int64)
    y_true[1:4, 1:4] = 1  # 9 pixel tiền cảnh

    p_hat = np.full((5, 5), 0.1, dtype=np.float64)
    p_hat[1:4, 1:4] = 0.8
    p_hat[3, 3] = 0.4  # 1 pixel FN
    p_hat[0, 1] = 0.7  # FP 1
    p_hat[0, 2] = 0.7  # FP 2
    p_hat[1, 0] = 0.7  # FP 3

    res = compute_binary_seg_metrics(p_hat, y_true, threshold=0.5, eps=0.0)
    dice_from_iou = 2.0 * res["iou"] / (1.0 + res["iou"])
    print(f"TP={res['tp']}, FP={res['fp']}, FN={res['fn']}, TN={res['tn']}")
    print(f"PixelAcc {res['pixel_acc']:.4f}, IoU {res['iou']:.4f}, Dice {res['dice']:.4f}")
    print(f"Dice từ IoU: 2*IoU/(1+IoU) = {dice_from_iou:.4f}")
    print(f"BCE {res['bce']:.4f}, Soft Dice loss {res['soft_dice_loss']:.4f}")

    res_bg = compute_binary_seg_metrics(np.zeros((5, 5)), y_true, threshold=0.5, eps=1e-6)
    print(f"Đoán toàn nền: PixelAcc {res_bg['pixel_acc']:.4f}, IoU {res_bg['iou']:.4f}")

    # Lưới 5x5 ba lớp (0: nền, 1: tròn, 2: vuông)
    y_mc = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 1, 1, 2, 2],
            [0, 0, 0, 2, 2],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    p_mc = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 2, 2],
            [0, 0, 0, 2, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    mc_rep = compute_multiclass_iou(p_mc, y_mc, num_classes=3)
    print(f"3 lớp: PixelAcc {mc_rep['pixel_acc']:.4f}")
    print(f"IoU từng lớp: {[round(v, 4) for v in mc_rep['per_class_iou']]}")
    print(f"mIoU {mc_rep['miou']:.4f}")
    return {"y_true": y_true, "p_hat": p_hat, "y_mc": y_mc, "p_mc": p_mc}


# === SNIPPET: semantic_vs_instance | Hai vật cùng lớp chạm nhau: mask ngữ nghĩa và mask từng vật ===
def semantic_vs_instance_demo() -> dict[str, np.ndarray]:
    """Vẽ hai hình tròn cùng lớp chạm nhau và một hình vuông; so mask ngữ nghĩa với mask từng vật."""
    print("\n=== 3. Hai vật cùng lớp chạm nhau ===")
    h, w = 40, 72
    image_bgr = np.full((h, w, 3), 60, dtype=np.uint8)
    circles = [(18, 20, 11), (41, 20, 11)]
    instance_masks = []
    for cx, cy, r in circles:
        cv2.circle(image_bgr, (cx, cy), r, (40, 40, 220), thickness=-1)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(m, (cx, cy), r, 1, thickness=-1)
        instance_masks.append(m)
    cv2.rectangle(image_bgr, (57, 12), (69, 28), (40, 200, 40), thickness=-1)
    square = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(square, (57, 12), (69, 28), 1, thickness=-1)

    semantic = np.zeros((h, w), dtype=np.int64)
    semantic[(instance_masks[0] | instance_masks[1]) > 0] = 1
    semantic[square > 0] = 2
    n_regions = cv2.connectedComponents((semantic == 1).astype(np.uint8))[0] - 1
    shared = int(np.sum(instance_masks[0] & instance_masks[1]))

    print(f"Mask ngữ nghĩa: nhãn {np.unique(semantic).tolist()}")
    print(f"Lớp tròn: {n_regions} vùng liền cho 2 vật")
    print(f"Mask từng vật: {len(instance_masks)} mask, chung {shared} pixel")
    return {"image_bgr": image_bgr, "semantic": semantic, "instances": np.stack(instance_masks), "square": square}


# === SNIPPET: unet_architecture_and_loss | TinyUNet với skip connection và loss CE + Soft Dice ===
class DoubleConv(nn.Module):
    """Khối hai tầng tích chập 3x3 kèm BatchNorm2d và ReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyUNet(nn.Module):
    """Mạng U-Net thu gọn 2 cấp độ Encoder-Decoder kèm Skip Connections cho ảnh 32x32."""

    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_ch: int = 16) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base_ch)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc2 = DoubleConv(base_ch, base_ch * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConv(base_ch * 2, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        u2 = self.up2(b)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.head(d1)


def unet_shapes() -> list[tuple[str, tuple[int, ...]]]:
    """In kích thước tensor qua từng tầng của TinyUNet với một ảnh 32x32."""
    print("\n=== 4. TinyUNet: kích thước từng tầng ===")
    net = TinyUNet().eval()
    x = torch.zeros(1, 3, 32, 32)
    with torch.no_grad():
        e1 = net.enc1(x)
        e2 = net.enc2(net.pool1(e1))
        b = net.bottleneck(net.pool2(e2))
        u2 = net.up2(b)
        c2 = torch.cat([u2, e2], dim=1)
        d2 = net.dec2(c2)
        u1 = net.up1(d2)
        c1 = torch.cat([u1, e1], dim=1)
        d1 = net.dec1(c1)
        out = net.head(d1)
    rows = [
        ("vào", x), ("enc1", e1), ("enc2", e2), ("đáy", b), ("up2", u2), ("ghép e2", c2),
        ("dec2", d2), ("up1", u1), ("ghép e1", c1), ("dec1", d1), ("ra", out),
    ]
    shapes = [(name, tuple(t.shape)) for name, t in rows]
    for name, shape in shapes:
        print(f"{name:<9}{shape}")
    print(f"Tham số: {sum(p.numel() for p in net.parameters()):,}")
    return shapes


class CrossEntropyDiceLoss(nn.Module):
    """Kết hợp Pixel-wise Cross-Entropy và Multi-class Soft Dice Loss."""

    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.eps = eps
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)
        dice_per_class = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        dice_loss = 1.0 - torch.mean(dice_per_class)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


# === SNIPPET: torchvision_seg_api | Đầu ra semantic và instance của torchvision (weights=None) ===
def torchvision_seg_api(x_batch: torch.Tensor) -> dict[str, tuple[int, ...]]:
    """So đầu ra LRASPP, DeepLabV3 (semantic) với Mask R-CNN (instance), trọng số ngẫu nhiên."""
    # Thực tế dùng weights="DEFAULT" (ví dụ DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
    x_probe_64 = F.interpolate(x_batch[:2], size=(64, 64), mode="bilinear", align_corners=False)
    seg_ref = tv_seg_models.lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=3).eval()
    deeplab_ref = tv_seg_models.deeplabv3_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=3
    ).eval()
    mrcnn_ref = tv_det_models.maskrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=3, min_size=64, max_size=64
    ).eval()
    with torch.no_grad():
        seg_out = seg_ref(x_batch[:2])["out"]
        deeplab_out = deeplab_ref(x_probe_64)["out"]
        inst_out = mrcnn_ref([x_probe_64[0]])
    inst = inst_out[0]
    masks_ok = inst["masks"].shape[0] == inst["boxes"].shape[0] and tuple(inst["masks"].shape[1:]) == (1, 64, 64)
    print(f"LRASPP: vào {tuple(x_batch[:2].shape)}")
    print(f"dict['out'] {tuple(seg_out.shape)}")
    print(f"DeepLabV3: dict['out'] {tuple(deeplab_out.shape)}")
    print(f"Mask R-CNN: {sorted(inst.keys())}")
    print(f"masks (M, 1, 64, 64), M = số hộp: {masks_ok}")
    return {"lraspp": tuple(seg_out.shape), "deeplab": tuple(deeplab_out.shape)}


# === SNIPPET: train_eval_segmentation | Tạo dữ liệu 32x32, huấn luyện TinyUNet và đo IoU từng lớp ===
def generate_synthetic_seg_dataset(
    n_samples: int = 240,
    img_size: int = 32,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh tập dữ liệu phân vùng ngữ nghĩa 3 lớp (N, 32, 32, 3) BGR uint8 và mask (N, 32, 32) int64."""
    rng = np.random.default_rng(seed)
    images = []
    masks = []

    for _ in range(n_samples):
        base_bg = rng.integers(35, 80, size=(3,), dtype=np.int32)
        canvas = np.zeros((img_size, img_size, 3), dtype=np.float32)
        grad = np.linspace(-15.0, 15.0, img_size, dtype=np.float32).reshape(1, img_size, 1)
        canvas[:] = base_bg + grad
        mask = np.zeros((img_size, img_size), dtype=np.uint8)

        # Hình tròn đỏ (lớp 1)
        cx1 = int(rng.integers(6, 22))
        cy1 = int(rng.integers(6, 22))
        r1 = int(rng.integers(4, 7))
        red_bgr = (int(rng.integers(25, 65)), int(rng.integers(25, 65)), int(rng.integers(185, 245)))
        cv2.circle(canvas, (cx1, cy1), r1, red_bgr, thickness=-1)
        cv2.circle(mask, (cx1, cy1), r1, 1, thickness=-1)

        # Hình vuông xanh lá (lớp 2), có thể đè lên hình tròn
        cx2 = int(rng.integers(7, 25))
        cy2 = int(rng.integers(7, 25))
        half2 = int(rng.integers(3, 6))
        green_bgr = (int(rng.integers(30, 70)), int(rng.integers(180, 240)), int(rng.integers(30, 75)))
        cv2.rectangle(canvas, (cx2 - half2, cy2 - half2), (cx2 + half2, cy2 + half2), green_bgr, thickness=-1)
        cv2.rectangle(mask, (cx2 - half2, cy2 - half2), (cx2 + half2, cy2 + half2), 2, thickness=-1)

        # Làm mờ ảnh đầu vào nhẹ nhưng không làm mờ mask nhãn
        if rng.random() < 0.6:
            canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.8)
        noise = rng.normal(0.0, 18.0, size=canvas.shape).astype(np.float32)
        img_u8 = np.clip(canvas + noise, 0, 255).astype(np.uint8)

        images.append(img_u8)
        masks.append(mask.astype(np.int64))

    return np.stack(images, axis=0), np.stack(masks, axis=0)


def evaluate_segmentation_batch(logits: torch.Tensor, targets: np.ndarray, num_classes: int = 3) -> dict[str, object]:
    """Đánh giá Pixel Accuracy, IoU từng lớp, mIoU và Mean Dice trên tập dữ liệu."""
    preds = torch.argmax(logits, dim=1).numpy()
    mc = compute_multiclass_iou(preds, targets, num_classes=num_classes)
    dices = [2.0 * iou / (1.0 + iou) if not np.isnan(iou) else float("nan") for iou in mc["per_class_iou"]]
    valid_dices = [d for d in dices if not np.isnan(d)]
    return {
        "preds": preds,
        "pixel_acc": float(mc["pixel_acc"]),
        "per_class_iou": mc["per_class_iou"],
        "miou": float(mc["miou"]),
        "mean_dice": float(np.mean(valid_dices)) if valid_dices else 0.0,
    }


def _iou_line(rep: dict[str, object]) -> str:
    bg, circle, square = rep["per_class_iou"]
    return f"IoU nền {bg:.2f}, tròn {circle:.2f}, vuông {square:.2f}"


def train_and_evaluate_pipeline() -> dict[str, object]:
    """Huấn luyện TinyUNet 16 epoch, chọn epoch theo val mIoU, đo Test, baseline toàn nền và bẫy BGR."""
    print("\n=== 5. torchvision (weights=None) ===")
    set_seed(SEED)
    x_bgr, y_masks = generate_synthetic_seg_dataset(n_samples=240, img_size=32, seed=SEED)

    x_tr_bgr, x_tmp_bgr, y_tr, y_tmp = train_test_split(x_bgr, y_masks, test_size=0.40, random_state=SEED)
    x_va_bgr, x_te_bgr, y_va, y_te = train_test_split(x_tmp_bgr, y_tmp, test_size=0.50, random_state=SEED)

    # Thống kê mean/std trên tập Train
    x_tr_01 = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in x_tr_bgr], axis=0).astype(np.float32) / 255.0
    train_mean = x_tr_01.mean(axis=(0, 1, 2))
    train_std = x_tr_01.std(axis=(0, 1, 2))

    x_tr = torch.from_numpy(bgr_uint8_to_nchw_float32(x_tr_bgr, mean=train_mean, std=train_std))
    x_va = torch.from_numpy(bgr_uint8_to_nchw_float32(x_va_bgr, mean=train_mean, std=train_std))
    x_te = torch.from_numpy(bgr_uint8_to_nchw_float32(x_te_bgr, mean=train_mean, std=train_std))
    y_tr_t = torch.from_numpy(y_tr)

    torchvision_seg_api(x_tr)

    print("\n=== 6. TinyUNet trên 240 ảnh 32x32 ===")
    print(f"Train {len(x_tr)}, val {len(x_va)}, test {len(x_te)}")
    print(f"Tiền cảnh: {100 * float(np.mean(y_tr > 0)):.1f}% số pixel train")

    model = TinyUNet(in_channels=3, num_classes=3, base_ch=16)
    criterion = CrossEntropyDiceLoss(ce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)

    best_val_miou = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    batch_size = 36

    for _epoch in range(1, 17):
        model.train()
        perm = torch.randperm(x_tr.size(0))
        for start in range(0, x_tr.size(0), batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(x_tr[idx]), y_tr_t[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_va)
        val_rep = evaluate_segmentation_batch(val_logits, y_va, num_classes=3)
        if val_rep["miou"] > best_val_miou:
            best_val_miou = float(val_rep["miou"])
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_logits = model(x_te)
    test_rep = evaluate_segmentation_batch(test_logits, y_te, num_classes=3)
    print(f"Test PixelAcc {test_rep['pixel_acc']:.2f}")
    print(_iou_line(test_rep))

    # Baseline đoán toàn nền (lớp 0) để thấy bẫy Pixel Accuracy
    bg_rep = compute_multiclass_iou(np.zeros_like(y_te), y_te, num_classes=3)
    print(f"Đoán toàn nền: PixelAcc {bg_rep['pixel_acc']:.4f}, mIoU {bg_rep['miou']:.4f}")

    # Truyền nhầm ảnh BGR chưa đảo kênh vào mô hình đã học trên RGB
    x_te_bgr_wrong = (np.transpose(x_te_bgr.astype(np.float32) / 255.0, (0, 3, 1, 2)) - train_mean.reshape(1, 3, 1, 1)) / train_std.reshape(1, 3, 1, 1)
    with torch.no_grad():
        bgr_logits = model(torch.from_numpy(x_te_bgr_wrong))
    bgr_rep = evaluate_segmentation_batch(bgr_logits, y_te, num_classes=3)
    print(f"Quên BGR->RGB: PixelAcc {bgr_rep['pixel_acc']:.2f}")
    print(_iou_line(bgr_rep))
    return {
        "x_te_bgr": x_te_bgr,
        "y_te": y_te,
        "pred_rgb": test_rep["preds"],
        "pred_bgr": bgr_rep["preds"],
        "test": {k: v for k, v in test_rep.items() if k != "preds"},
        "bgr": {k: v for k, v in bgr_rep.items() if k != "preds"},
    }


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    demo_5x5_prep_and_mask_resize()
    verify_hand_worked_example()
    semantic_vs_instance_demo()
    unet_shapes()
    train_and_evaluate_pipeline()


if __name__ == "__main__":
    main()
