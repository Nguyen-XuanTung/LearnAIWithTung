"""CV-10: Transfer Learning, Fine-tuning, Differential LR và xử lý Domain Shift."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torchvision.models as tv_models

SEED = 42
SOURCE_CLASSES = ["circle", "square", "triangle", "cross"]
TARGET_CLASSES = ["ring", "diamond", "x_mark"]


def set_seed(seed: int = SEED) -> None:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: bgr_imagenet_prep | Chuẩn hóa ảnh OpenCV BGR (H, W, C) uint8 sang PyTorch RGB (N, C, H, W) float32 theo ImageNet ===
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def bgr_uint8_to_imagenet_tensor(
    images_bgr: np.ndarray,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
    swap_bgr_to_rgb: bool = True,
) -> torch.Tensor:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang tensor (N, 3, H, W) float32."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[-1] != 3:
        raise ValueError("Ảnh đầu vào phải có dạng (H, W, 3) hoặc (N, H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError("Ảnh OpenCV đầu vào phải có kiểu uint8 trong [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    if mean_arr.shape != (1, 3, 1, 1) or std_arr.shape != (1, 3, 1, 1) or np.any(std_arr <= 0):
        raise ValueError("mean và std phải có 3 phần tử và mọi giá trị std > 0.")

    if swap_bgr_to_rgb:
        rgb_batch = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in arr], axis=0)
    else:
        # Cố tình giữ nguyên thứ tự BGR để minh họa lỗi tiền xử lý khi suy luận
        rgb_batch = arr

    float_01 = rgb_batch.astype(np.float32) / 255.0
    nchw = np.transpose(float_01, (0, 3, 1, 2))
    normalized = (nchw - mean_arr) / std_arr
    return torch.from_numpy(normalized)


def verify_5x5_bgr_to_imagenet() -> None:
    """Kiểm chứng ví dụ tính tay chuyển mảnh ảnh 5x5 BGR sang tensor ImageNet RGB."""
    print("=== 1. Kiểm chứng mảnh ảnh 5x5 OpenCV BGR -> PyTorch ImageNet RGB ===")
    patch_bgr = np.full((5, 5, 3), fill_value=[90, 140, 50], dtype=np.uint8)
    patch_bgr[1:4, 1:4] = np.array([40, 200, 180], dtype=np.uint8)

    tensor_rgb = bgr_uint8_to_imagenet_tensor(patch_bgr, swap_bgr_to_rgb=True)
    tensor_bgr_bug = bgr_uint8_to_imagenet_tensor(patch_bgr, swap_bgr_to_rgb=False)

    center_bgr = patch_bgr[2, 2].tolist()
    center_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)[2, 2].tolist()
    center_norm_rgb = [round(float(v), 4) for v in tensor_rgb[0, :, 2, 2]]
    center_norm_bug = [round(float(v), 4) for v in tensor_bgr_bug[0, :, 2, 2]]

    print(f"Input shape={patch_bgr.shape}, dtype={patch_bgr.dtype}, pixel (2,2) BGR={center_bgr}")
    print(f"Sau cvtColor BGR->RGB: pixel (2,2) RGB={center_rgb}")
    print(f"Tensor PyTorch shape={tuple(tensor_rgb.shape)}, dtype={tensor_rgb.dtype}")
    print(f"Chuẩn hóa ImageNet đúng RGB (2,2): {center_norm_rgb}")
    print(f"Chuẩn hóa SAI nếu quên đảo BGR (2,2): {center_norm_bug}")


# === SNIPPET: hand_worked_finetune | Đối chiếu tính tay Linear Probing vs Differential Fine-tuning và BatchNorm drift ===
def verify_hand_worked_transfer_math() -> None:
    """Kiểm chứng ví dụ tính tay 1 bước cập nhật Transfer Learning và trôi BatchNorm."""
    print("\n=== 2. Kiểm chứng tính tay Linear Probing vs Differential Fine-tuning ===")
    x = np.array([1.0, 2.0], dtype=np.float64)
    w1_init = np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float64)
    w2_init = np.array([[0.0, 0.0], [0.5, 0.5]], dtype=np.float64)
    y_true = 0

    z1 = w1_init @ x
    h = np.maximum(0.0, z1)
    logits = w2_init @ h
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    loss = float(-np.log(probs[y_true]))

    one_hot = np.zeros(2, dtype=np.float64)
    one_hot[y_true] = 1.0
    d_logits = probs - one_hot
    grad_w2 = np.outer(d_logits, h)
    d_h = w2_init.T @ d_logits
    d_z1 = d_h * (z1 > 0).astype(np.float64)
    grad_w1 = np.outer(d_z1, x)

    # Chiến lược 1: Linear Probing (lr_bb = 0.0, lr_head = 0.5)
    w1_lp = w1_init.copy()
    w2_lp = w2_init - 0.5 * grad_w2

    # Chiến lược 2: Differential Fine-tuning (lr_bb = 0.05, lr_head = 0.5)
    w1_ft = w1_init - 0.05 * grad_w1
    w2_ft = w2_init - 0.5 * grad_w2

    print(f"h = {np.round(h, 4).tolist()}, logits = {np.round(logits, 4).tolist()}")
    print(f"probs = {np.round(probs, 4).tolist()}, CE_loss = {loss:.4f}")
    print(f"grad_W2 =\n{np.round(grad_w2, 4)}")
    print(f"grad_W1 =\n{np.round(grad_w1, 4)}")
    print(f"Linear Probing W2_new =\n{np.round(w2_lp, 4)}")
    print(f"Differential FT W1_new =\n{np.round(w1_ft, 4)}")

    # Kiểm chứng trên PyTorch autograd
    t_x = torch.tensor(x, dtype=torch.float64)
    t_w1 = nn.Parameter(torch.tensor(w1_init, dtype=torch.float64))
    t_w2 = nn.Parameter(torch.tensor(w2_init, dtype=torch.float64))
    t_logits = t_w2 @ torch.relu(t_w1 @ t_x)
    t_loss = nn.functional.cross_entropy(t_logits.unsqueeze(0), torch.tensor([y_true]))
    t_loss.backward()
    assert np.allclose(t_w1.grad.numpy(), grad_w1, atol=1e-6)
    assert np.allclose(t_w2.grad.numpy(), grad_w2, atol=1e-6)
    assert np.allclose(w1_lp, w1_init, atol=1e-6)
    assert np.allclose(w2_ft, w2_lp, atol=1e-6)
    print("Xác nhận PyTorch autograd khớp hoàn toàn với kết quả tính tay.")

    # Kiểm chứng BatchNorm running_mean drift khi đóng băng requires_grad=False nhưng quên eval()
    bn = nn.BatchNorm2d(1, momentum=0.1, affine=False)
    batch_shifted = torch.full((4, 1, 2, 2), 2.0, dtype=torch.float32)
    bn.train()
    _ = bn(batch_shifted)
    mean_after_train_mode = float(bn.running_mean.item())

    bn_eval = nn.BatchNorm2d(1, momentum=0.1, affine=False)
    bn_eval.eval()
    with torch.no_grad():
        _ = bn_eval(batch_shifted)
    mean_after_eval_mode = float(bn_eval.running_mean.item())
    print("BatchNorm running_mean ban đầu 0, gặp một batch có mean 2:")
    print(f"  ở .train(): {mean_after_train_mode:.4f} | ở .eval(): {mean_after_eval_mode:.4f}")


def configure_transfer_model(
    model: nn.Module,
    unfreeze_prefixes: tuple[str, ...] = (),
    head_prefix: str = "head",
    lr_backbone: float = 5e-4,
    lr_head: float = 5e-3,
) -> tuple[list[dict[str, object]], list[nn.Module]]:
    """Đóng băng có chọn lọc, chia param_groups và trả về danh sách BatchNorm đóng băng."""
    head_key = head_prefix.rstrip(".")
    prefixes = tuple(p.rstrip(".") for p in unfreeze_prefixes if p)
    head_params: list[torch.Tensor] = []
    backbone_params: list[torch.Tensor] = []
    for name, param in model.named_parameters():
        if name == head_key or name.startswith(head_key + "."):
            param.requires_grad = True
            head_params.append(param)
        elif any(name == pfx or name.startswith(pfx + ".") for pfx in prefixes):
            param.requires_grad = True
            backbone_params.append(param)
        else:
            param.requires_grad = False
    frozen_bn = [
        mod
        for mod in model.modules()
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
        and not any(p.requires_grad for p in mod.parameters())
    ]
    groups: list[dict[str, object]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})
    groups.append({"params": head_params, "lr": lr_head})
    return groups, frozen_bn


# === SNIPPET: torchvision_head_and_groups | Thay thế head trên ResNet-18 và chia nhóm LR phân tầng ===
def configure_resnet18_regime(
    model: nn.Module,
    regime: str = "partial_ft",
    lr_backbone: float = 5e-4,
    lr_head: float = 5e-3,
) -> list[dict[str, object]]:
    """Cấu hình đóng băng có chọn lọc và chia param_groups trên ResNet-18 đã thay head."""
    prefix_map = {
        "linear_probe": (),
        "partial_ft": ("layer4",),
        "full_ft": ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"),
    }
    if regime not in prefix_map:
        raise ValueError("regime phải thuộc {'linear_probe', 'partial_ft', 'full_ft'}.")
    groups, _ = configure_transfer_model(
        model, unfreeze_prefixes=prefix_map[regime], head_prefix="fc", lr_backbone=lr_backbone, lr_head=lr_head
    )
    return groups


def verify_resnet18_reference() -> None:
    """Kiểm tra số tham số trainable và kích thước tensor qua ResNet-18 không tải weights mạng."""
    # Ghi chú thực tế: dùng weights=tv_models.ResNet18_Weights.DEFAULT khi fine-tune ảnh tự nhiên
    print("\n=== 3. Kiểm tra cấu trúc thay Head và chia Param Groups trên ResNet-18 (weights=None) ===")
    model = tv_models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(TARGET_CLASSES))
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    out_shape = tuple(out.shape)
    total_p = sum(p.numel() for p in model.parameters())

    print(f"ResNet-18, fc mới 3 lớp: {total_p:,} tham số, đầu ra {out_shape}")
    for regime in ("linear_probe", "partial_ft", "full_ft"):
        groups = configure_resnet18_regime(model, regime=regime)
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        lrs = [g["lr"] for g in groups]
        print(f"{regime:12s} học {train_p:,} tham số ({100.0 * train_p / total_p:.2f}%)")
        print(f"{'':12s} lr theo nhóm: {lrs}")


# === SNIPPET: transfer_domain_shift_experiment | Thực nghiệm Source Pretraining -> Target Transfer & Domain Shift ===
def generate_source_domain_bgr(n_per_class: int = 160, img_size: int = 32, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Sinh dữ liệu Source Domain (640 ảnh BGR 32x32, 4 lớp hình học với nền nhiễu nhẹ)."""
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for cls_idx in range(len(SOURCE_CLASSES)):
        for _ in range(n_per_class):
            bg = rng.integers(45, 95, size=(3,), dtype=np.int32)
            grad = np.linspace(-14.0, 14.0, img_size, dtype=np.float32).reshape(1, img_size, 1)
            canvas = np.zeros((img_size, img_size, 3), dtype=np.float32) + bg + grad
            cx = int(rng.integers(10, 23))
            cy = int(rng.integers(10, 23))
            r = int(rng.integers(6, 10))
            # Dùng hệ màu BGR nhất quán: hình tròn/chữ thập thiên ấm (R cao), vuông/tam giác thiên mát (B cao)
            if cls_idx in (0, 3):
                color = (int(rng.integers(30, 80)), int(rng.integers(120, 190)), int(rng.integers(190, 245)))
            else:
                color = (int(rng.integers(190, 245)), int(rng.integers(120, 190)), int(rng.integers(30, 80)))

            if cls_idx == 0:  # circle
                cv2.circle(canvas, (cx, cy), r, color, thickness=2, lineType=cv2.LINE_AA)
            elif cls_idx == 1:  # square
                pts = np.array([[cx - r + 1, cy - r + 1], [cx + r - 1, cy - r + 1], [cx + r - 1, cy + r - 1], [cx - r + 1, cy + r - 1]], dtype=np.int32)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            elif cls_idx == 2:  # triangle
                pts = np.array([[cx, cy - r], [cx - r, cy + r - 1], [cx + r, cy + r - 1]], dtype=np.int32)
                cv2.fillPoly(canvas, [pts], color, lineType=cv2.LINE_AA)
            else:  # cross
                cv2.line(canvas, (cx - r, cy), (cx + r, cy), color, thickness=2, lineType=cv2.LINE_AA)
                cv2.line(canvas, (cx, cy - r), (cx, cy + r), color, thickness=2, lineType=cv2.LINE_AA)

            noise = rng.normal(0.0, 15.0, size=canvas.shape).astype(np.float32)
            images.append(np.clip(canvas + noise, 0, 255).astype(np.uint8))
            labels.append(cls_idx)
    return np.stack(images, axis=0), np.array(labels, dtype=np.int64)


def generate_target_domain_bgr(n_per_class: int = 60, img_size: int = 32, seed: int = SEED + 100) -> tuple[np.ndarray, np.ndarray]:
    """Sinh dữ liệu Target Domain ít mẫu có Domain Shift (nền sáng hơn, làm mờ nhẹ, 3 lớp mới)."""
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for cls_idx in range(len(TARGET_CLASSES)):
        for _ in range(n_per_class):
            # Domain shift vừa phải: nền sáng hơn nhẹ và hướng gradient khác
            base_bg = np.array(
                [int(rng.integers(70, 110)), int(rng.integers(80, 120)), int(rng.integers(85, 125))],
                dtype=np.float32,
            )
            grad = np.linspace(-18.0, 18.0, img_size, dtype=np.float32).reshape(img_size, 1, 1)
            canvas = np.zeros((img_size, img_size, 3), dtype=np.float32) + base_bg + grad

            cx = int(rng.integers(10, 23))
            cy = int(rng.integers(10, 23))
            r = int(rng.integers(6, 10))
            # Cả ring và x_mark đều dùng tông cam-đỏ (R cao, B thấp) để không phân biệt được chỉ bằng màu
            if cls_idx in (0, 2):
                color = (int(rng.integers(30, 70)), int(rng.integers(130, 185)), int(rng.integers(195, 245)))
            else:
                color = (int(rng.integers(185, 240)), int(rng.integers(135, 190)), int(rng.integers(35, 75)))

            if cls_idx == 0:  # ring (vòng tròn + điểm tâm)
                cv2.circle(canvas, (cx, cy), r, color, thickness=2, lineType=cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 2, color, thickness=-1, lineType=cv2.LINE_AA)
            elif cls_idx == 1:  # diamond (hình thoi xoay 45 độ)
                pts = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], dtype=np.int32)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            else:  # x_mark (dấu chéo X xoay 45 độ)
                d = max(5, r - 1)
                cv2.line(canvas, (cx - d, cy - d), (cx + d, cy + d), color, thickness=2, lineType=cv2.LINE_AA)
                cv2.line(canvas, (cx - d, cy + d), (cx + d, cy - d), color, thickness=2, lineType=cv2.LINE_AA)

            # Thêm một đốm nhiễu nền ngẫu nhiên khiến mô hình train từ đầu trên ít ảnh dễ học nhầm
            nx = int(rng.integers(4, 28))
            ny = int(rng.integers(4, 28))
            cv2.circle(canvas, (nx, ny), 2, (165, 165, 165), thickness=-1)

            canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.55)
            noise = rng.normal(0.0, 20.0, size=canvas.shape).astype(np.float32)
            images.append(np.clip(canvas + noise, 0, 255).astype(np.uint8))
            labels.append(cls_idx)
    return np.stack(images, axis=0), np.array(labels, dtype=np.int64)


class TransferCNN(nn.Module):
    """Mạng CNN phân tầng (stem -> block2 -> block3 -> head) phục vụ Transfer Learning trên CPU."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(24, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Linear(32 * 4, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block3(self.block2(self.stem(x)))
        return torch.flatten(h, start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Tính Macro-F1 từ mảng nhãn thật và nhãn dự đoán."""
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0)
    return float(np.mean(f1s))


def evaluate_model(model: nn.Module, x: torch.Tensor, y: np.ndarray, num_classes: int) -> tuple[float, float]:
    """Đánh giá Top-1 Accuracy và Macro-F1 ở chế độ eval()."""
    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(x), dim=1).numpy()
    acc = float(np.mean(preds == y))
    f1 = macro_f1_score(y, preds, num_classes)
    return acc, f1


def train_target_regime(
    regime: str,
    pretrained_state: dict[str, torch.Tensor] | None,
    x_tr: torch.Tensor,
    y_tr: np.ndarray,
    x_va: torch.Tensor,
    y_va: np.ndarray,
    x_te: torch.Tensor,
    y_te: np.ndarray,
    epochs: int = 16,
    batch_size: int = 8,
    keep_frozen_bn_train: bool = False,
    group_batches_by_class: bool = False,
) -> dict[str, object]:
    """Huấn luyện mô hình trên Target Domain theo từng chiến lược Transfer Learning."""
    set_seed(SEED)
    model = TransferCNN(num_classes=len(TARGET_CLASSES))
    if pretrained_state is not None:
        backbone_dict = {k: v.clone() for k, v in pretrained_state.items() if not k.startswith("head.")}
        model.load_state_dict(backbone_dict, strict=False)

    regime_cfg = {
        "scratch": (("stem", "block2", "block3"), 6e-3, 6e-3),
        "linear_probe": ((), 1.2e-2, 1.2e-2),
        "partial_ft": (("block3",), 3e-3, 1.2e-2),
        "full_ft": (("stem", "block2", "block3"), 2e-3, 1.2e-2),
    }
    prefixes, lr_bb, lr_head = regime_cfg[regime]
    param_groups, frozen_modules = configure_transfer_model(
        model, unfreeze_prefixes=prefixes, head_prefix="head", lr_backbone=lr_bb, lr_head=lr_head
    )

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    y_tr_t = torch.from_numpy(y_tr)

    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for _ in range(epochs):
        model.train()
        if not keep_frozen_bn_train:
            for mod in frozen_modules:
                mod.eval()

        order = (
            torch.from_numpy(np.argsort(y_tr, kind="stable"))
            if group_batches_by_class
            else torch.randperm(x_tr.size(0))
        )
        for start in range(0, x_tr.size(0), batch_size):
            idx = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(x_tr[idx]), y_tr_t[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_acc, _ = evaluate_model(model, x_va, y_va, len(TARGET_CLASSES))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    test_acc, test_f1 = evaluate_model(model, x_te, y_te, len(TARGET_CLASSES))
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "regime": regime,
        "trainable_params": trainable_params,
        "val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "model": model,
    }


def pretrain_source(epochs: int = 10) -> dict[str, object]:
    """Giai đoạn 1: huấn luyện TransferCNN trên Source Domain (400 ảnh BGR, 4 lớp)."""
    set_seed(SEED)
    x_src_bgr, y_src = generate_source_domain_bgr(n_per_class=100, seed=SEED)
    xs_tr_b, xs_va_b, ys_tr, ys_va = train_test_split(x_src_bgr, y_src, test_size=0.25, stratify=y_src, random_state=SEED)
    xs_tr = bgr_uint8_to_imagenet_tensor(xs_tr_b)
    xs_va = bgr_uint8_to_imagenet_tensor(xs_va_b)

    src_model = TransferCNN(num_classes=len(SOURCE_CLASSES))
    src_opt = torch.optim.AdamW(src_model.parameters(), lr=8e-3, weight_decay=1e-4)
    src_crit = nn.CrossEntropyLoss()
    ys_tr_t = torch.from_numpy(ys_tr)
    for _ in range(epochs):
        src_model.train()
        perm = torch.randperm(xs_tr.size(0))
        for start in range(0, xs_tr.size(0), 60):
            idx = perm[start : start + 60]
            src_opt.zero_grad()
            loss = src_crit(src_model(xs_tr[idx]), ys_tr_t[idx])
            loss.backward()
            src_opt.step()

    src_val_acc, _ = evaluate_model(src_model, xs_va, ys_va, len(SOURCE_CLASSES))
    print(f"Source: {len(ys_tr)} ảnh Train, 4 lớp, Val Top-1={src_val_acc:.2f}")
    return {
        "model": src_model,
        "state": {k: v.detach().clone() for k, v in src_model.state_dict().items()},
        "x_tr": xs_tr,
        "x_tr_bgr": xs_tr_b,
        "y_tr": ys_tr,
    }


def split_target_subset(pool_y: np.ndarray, n_per_class: int, repeat: int, n_val: int = 8) -> tuple[list[int], list[int]]:
    """Chọn n ảnh Train và n_val ảnh Val mỗi lớp từ pool, theo một seed riêng cho mỗi lần lặp."""
    rng = np.random.default_rng(repeat)
    idx_tr: list[int] = []
    idx_va: list[int] = []
    for c in range(len(TARGET_CLASSES)):
        ids = rng.permutation(np.where(pool_y == c)[0])
        idx_tr += [int(i) for i in ids[:n_per_class]]
        idx_va += [int(i) for i in ids[n_per_class : n_per_class + n_val]]
    return idx_tr, idx_va


def run_transfer_experiment(
    sizes: tuple[int, ...] = (2, 4, 8, 16, 40),
    repeats: int = 3,
) -> dict[str, object]:
    """Đường học: Test Top-1 theo số ảnh Target mỗi lớp cho scratch, linear probe và full fine-tune."""
    print("\n=== 4. Thực nghiệm Transfer Learning & Fine-tuning dưới Domain Shift ===")
    src = pretrain_source()
    pretrained_state = src["state"]

    # Giai đoạn 2: Target Domain 3 lớp mới; Test cố định 60 ảnh mỗi lớp, Train và Val lấy từ phần còn lại
    x_tgt_bgr, y_tgt = generate_target_domain_bgr(n_per_class=120, seed=SEED + 100)
    pool_b, te_b, pool_y, te_y = train_test_split(x_tgt_bgr, y_tgt, test_size=180, stratify=y_tgt, random_state=SEED)
    x_te = bgr_uint8_to_imagenet_tensor(te_b)
    print(f"Target: {len(y_tgt)} ảnh, 3 lớp mới, Test cố định {len(te_y)} ảnh")

    # Đo Domain Shift giữa Source và Target (theo kênh RGB [0,1] và đặc trưng backbone)
    src_rgb_01 = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in src["x_tr_bgr"]], axis=0) / 255.0
    tgt_rgb_01 = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in pool_b], axis=0) / 255.0
    print(f"Mean RGB Source={np.round(src_rgb_01.mean(axis=(0, 1, 2)), 2).tolist()}")
    print(f"Mean RGB Target={np.round(tgt_rgb_01.mean(axis=(0, 1, 2)), 2).tolist()}")

    regimes = ("scratch", "linear_probe", "full_ft")
    curve: dict[str, list[float]] = {r: [] for r in regimes}
    trainable: dict[str, int] = {}
    keep: dict[str, object] = {}
    for n in sizes:
        for regime in regimes:
            accs = []
            for repeat in range(repeats):
                idx_tr, idx_va = split_target_subset(pool_y, n, repeat)
                res = train_target_regime(
                    regime,
                    None if regime == "scratch" else pretrained_state,
                    bgr_uint8_to_imagenet_tensor(pool_b[idx_tr]), pool_y[idx_tr],
                    bgr_uint8_to_imagenet_tensor(pool_b[idx_va]), pool_y[idx_va],
                    x_te, te_y, epochs=16, batch_size=8,
                )
                accs.append(float(res["test_acc"]))
                trainable[regime] = int(res["trainable_params"])
                if n == sizes[-1] and repeat == 0:
                    keep[regime] = res
            curve[regime].append(float(np.mean(accs)))

    print("Số tham số được học:", trainable)
    print(f"Test Top-1, trung bình {repeats} tập Train khác nhau:")
    print("ảnh/lớp  " + "  ".join(f"{r:>12s}" for r in regimes))
    for i, n in enumerate(sizes):
        print(f"{n:7d}  " + "  ".join(f"{curve[r][i]:12.3f}" for r in regimes))

    # Bẫy 1: đóng băng backbone nhưng BatchNorm vẫn ở train() nên running_mean trôi theo batch Target
    idx_tr, idx_va = split_target_subset(pool_y, 8, 0)
    args = (
        bgr_uint8_to_imagenet_tensor(pool_b[idx_tr]), pool_y[idx_tr],
        bgr_uint8_to_imagenet_tensor(pool_b[idx_va]), pool_y[idx_va], x_te, te_y,
    )
    lp_eval = train_target_regime("linear_probe", pretrained_state, *args, epochs=16, batch_size=4,
                                  keep_frozen_bn_train=False, group_batches_by_class=True)
    lp_bad = train_target_regime("linear_probe", pretrained_state, *args, epochs=16, batch_size=4,
                                 keep_frozen_bn_train=True, group_batches_by_class=True)
    src_bn_mean = pretrained_state["stem.1.running_mean"]
    drift_eval = float(torch.norm(lp_eval["model"].stem[1].running_mean - src_bn_mean).item())
    drift_bad = float(torch.norm(lp_bad["model"].stem[1].running_mean - src_bn_mean).item())
    print(f"BN đóng băng, running_mean trôi (L2): giữ .eval()={drift_eval:.1f}, quên .eval()={drift_bad:.1f}")

    # Bẫy 2: suy luận nhưng quên đảo BGR->RGB
    best_model = keep["full_ft"]["model"]
    x_te_wrong = bgr_uint8_to_imagenet_tensor(te_b, swap_bgr_to_rgb=False)
    wrong_acc, _ = evaluate_model(best_model, x_te_wrong, te_y, len(TARGET_CLASSES))
    right_acc, _ = evaluate_model(best_model, x_te, te_y, len(TARGET_CLASSES))
    print(f"full_ft, 40 ảnh/lớp: Test Top-1 đúng RGB={right_acc:.2f}, quên BGR->RGB={wrong_acc:.2f}")
    return {"sizes": list(sizes), "curve": curve, "trainable": trainable, "repeats": repeats}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    verify_5x5_bgr_to_imagenet()
    verify_hand_worked_transfer_math()
    verify_resnet18_reference()
    run_transfer_experiment()


if __name__ == "__main__":
    main()
