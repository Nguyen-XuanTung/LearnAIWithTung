"""CV-08: Phân loại ảnh bằng CNN, Top-k Accuracy và phân tích sai số."""

from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets as tv_datasets
import torchvision.models as tv_models
from torchvision.transforms import v2

SEED = 42
CLASS_NAMES = [
    "red_circle",
    "blue_circle",
    "green_square",
    "red_square",
    "blue_triangle",
]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: bgr_rgb_tensor_prep | Chuẩn hóa ảnh OpenCV BGR (H, W, C) uint8 sang PyTorch RGB (N, C, H, W) float32 ===
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def bgr_uint8_to_nchw_float32(
    images_bgr: np.ndarray,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
) -> np.ndarray:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang PyTorch RGB (N, 3, H, W) float32."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError("Ảnh đầu vào phải có dạng (H, W, 3) hoặc (N, H, W, 3).")
    if arr.dtype != np.uint8:
        raise ValueError("Ảnh OpenCV đầu vào phải có kiểu uint8 trong [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    if mean_arr.shape != (3,) or std_arr.shape != (3,) or np.any(std_arr <= 0):
        raise ValueError("mean và std phải có 3 phần tử và mọi giá trị std > 0.")
    mean_arr = mean_arr.reshape(1, 3, 1, 1)
    std_arr = std_arr.reshape(1, 3, 1, 1)

    # Đảo thứ tự kênh từ BGR (OpenCV) sang RGB bằng slicing trên từng ảnh hoặc cv2.cvtColor
    rgb_batch = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in arr], axis=0)
    rgb_float = rgb_batch.astype(np.float32) / 255.0
    nchw = np.transpose(rgb_float, (0, 3, 1, 2))
    return (nchw - mean_arr) / std_arr


def demo_5x5_bgr_to_nchw() -> None:
    """Minh họa chuyển đổi trên một mảnh ảnh 5x5 BGR uint8 sang tensor (1, 3, 5, 5) float32."""
    print("=== 1. Chuyển đổi ảnh 5x5 OpenCV BGR uint8 sang PyTorch RGB (1, 3, 5, 5) ===")
    patch_bgr = np.full((5, 5, 3), fill_value=[120, 60, 30], dtype=np.uint8)  # Nền BGR=(120,60,30) -> RGB=(30,60,120)
    patch_bgr[1:4, 1:4] = np.array([20, 40, 220], dtype=np.uint8)  # Tâm 3x3 BGR=(20,40,220) -> RGB=(220,40,20)

    tensor_nchw = bgr_uint8_to_nchw_float32(patch_bgr)
    center_bgr = patch_bgr[2, 2].tolist()
    center_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)[2, 2].tolist()
    center_norm = [round(float(v), 4) for v in tensor_nchw[0, :, 2, 2]]

    print(f"OpenCV: shape={patch_bgr.shape}, dtype={patch_bgr.dtype}, pixel tâm BGR={center_bgr}")
    print(f"Sau cvtColor BGR->RGB: pixel tâm RGB={center_rgb}")
    print(f"PyTorch: shape={tensor_nchw.shape}, dtype={tensor_nchw.dtype}")
    print(f"Pixel tâm sau chuẩn hóa ImageNet: {center_norm}")


# === SNIPPET: hand_worked_metrics | Tính Softmax, Cross-Entropy, Top-k, Confusion Matrix và Macro-F1 ===
def stable_softmax_and_ce(logits: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, float]:
    """Tính xác suất Softmax ổn định số học và Cross-Entropy loss trung bình."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(exp_z, axis=1, keepdims=True))
    ce_loss = float(-np.mean(log_probs[np.arange(len(y)), y]))
    return probs, ce_loss


def compute_classification_report(
    logits: np.ndarray,
    targets: np.ndarray,
    k: int = 2,
    top_errors: int = 5,
) -> dict[str, object]:
    """Tính Top-1, Top-k, Confusion Matrix, Macro-F1 và lọc mẫu sai tự tin cao."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 2:
        raise ValueError("logits phải có dạng (N, C) với N >= 1 và C >= 2.")
    n_samples, n_classes = z.shape
    if y.shape != (n_samples,) or np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError("targets phải là mảng 1D dài N gồm các nhãn nguyên trong [0, C-1].")
    if not (1 <= k <= n_classes):
        raise ValueError("k phải nằm trong [1, C].")

    probs, ce_loss = stable_softmax_and_ce(z, y)
    preds = np.argmax(probs, axis=1)
    top1_acc = float(np.mean(preds == y))

    # Top-k: kiểm tra nhãn thật có thuộc k chỉ số xác suất cao nhất hay không
    topk_indices = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    topk_hits = np.any(topk_indices == y[:, np.newaxis], axis=1)
    topk_acc = float(np.mean(topk_hits))

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t_lbl, p_lbl in zip(y, preds):
        cm[t_lbl, p_lbl] += 1

    f1_per_class = []
    prec_per_class = []
    rec_per_class = []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        prec_per_class.append(float(prec))
        rec_per_class.append(float(rec))
        f1_per_class.append(float(f1))

    macro_f1 = float(np.mean(f1_per_class))

    wrong_indices = np.where(preds != y)[0]
    errors_sorted = sorted(
        (
            {
                "index": int(idx),
                "true": int(y[idx]),
                "pred": int(preds[idx]),
                "pred_prob": float(probs[idx, preds[idx]]),
                "true_prob": float(probs[idx, y[idx]]),
                "in_topk": bool(topk_hits[idx]),
            }
            for idx in wrong_indices
        ),
        key=lambda item: (-item["pred_prob"], item["index"]),
    )

    return {
        "loss": ce_loss,
        "top1_acc": top1_acc,
        "topk_acc": topk_acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm,
        "precision": prec_per_class,
        "recall": rec_per_class,
        "f1": f1_per_class,
        "probs": probs,
        "top_errors": errors_sorted[:top_errors],
    }


def verify_hand_worked_example() -> dict[str, object]:
    """Đối chiếu ví dụ tính tay 5 mẫu x 3 lớp."""
    print("\n=== 2. Kiểm chứng ví dụ tính tay 5 mẫu x 3 lớp ===")
    logits_hand = np.array(
        [
            [2.0, 1.0, 0.0],
            [1.0, 3.0, 0.0],
            [2.0, 0.0, 1.0],
            [0.0, 1.0, 2.0],
            [3.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    targets_hand = np.array([0, 1, 2, 1, 2], dtype=np.int64)
    report = compute_classification_report(logits_hand, targets_hand, k=2, top_errors=3)

    print(
        f"CE Loss={report['loss']:.4f} | Top-1={report['top1_acc']:.4f} | "
        f"Top-2={report['topk_acc']:.4f} | Macro-F1={report['macro_f1']:.4f}"
    )
    print("Softmax probs (làm tròn 4 chữ số):")
    print(np.round(report["probs"], 4))
    print("Confusion Matrix (hàng=thật, cột=dự đoán):")
    print(report["confusion_matrix"])
    print("Per-class F1:", [round(v, 4) for v in report["f1"]])
    print("Mẫu sai, tự tin nhất trước:")
    for err in report["top_errors"]:
        print(
            f"  mẫu {err['index']}: thật {err['true']}, đoán {err['pred']}, "
            f"p={err['pred_prob']:.4f}, nhãn thật trong top-2: {err['in_topk']}"
        )
    return report


# === SNIPPET: cnn_classifier_pipeline | Tạo dữ liệu ảnh BGR 5 lớp và huấn luyện CNN phân loại ảnh ===
def generate_synthetic_bgr_dataset(
    n_per_class: int = 100,
    img_size: int = 32,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sinh tập ảnh màu (N, 32, 32, 3) uint8 định dạng BGR bằng OpenCV.

    Trả về ảnh, nhãn (đã có 3% nhãn bị đổi) và lớp của hình thật sự được vẽ.
    """
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    drawn = []

    for cls_idx in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            # Nền gradient nhẹ có nhiễu để tránh màu đơn sắc tuyệt đối
            base_bg = rng.integers(25, 70, size=(3,), dtype=np.int32)
            canvas = np.zeros((img_size, img_size, 3), dtype=np.float32)
            grad = np.linspace(-12.0, 12.0, img_size, dtype=np.float32).reshape(1, img_size, 1)
            canvas[:] = base_bg + grad

            cx = int(rng.integers(12, 21))
            cy = int(rng.integers(12, 21))
            radius = int(rng.integers(6, 10))

            # Chú ý OpenCV dùng thứ tự màu (B, G, R)
            if cls_idx == 0:  # red_circle
                color_bgr = (int(rng.integers(25, 65)), int(rng.integers(25, 65)), int(rng.integers(185, 245)))
                cv2.circle(canvas, (cx, cy), radius, color_bgr, thickness=-1, lineType=cv2.LINE_AA)
            elif cls_idx == 1:  # blue_circle
                color_bgr = (int(rng.integers(185, 245)), int(rng.integers(45, 95)), int(rng.integers(25, 65)))
                cv2.circle(canvas, (cx, cy), radius, color_bgr, thickness=-1, lineType=cv2.LINE_AA)
            elif cls_idx == 2:  # green_square
                color_bgr = (int(rng.integers(30, 75)), int(rng.integers(175, 235)), int(rng.integers(35, 80)))
                half = radius - 1
                cv2.rectangle(canvas, (cx - half, cy - half), (cx + half, cy + half), color_bgr, thickness=-1)
            elif cls_idx == 3:  # red_square
                color_bgr = (int(rng.integers(25, 65)), int(rng.integers(25, 65)), int(rng.integers(185, 245)))
                half = radius - 1
                cv2.rectangle(canvas, (cx - half, cy - half), (cx + half, cy + half), color_bgr, thickness=-1)
            else:  # blue_triangle
                color_bgr = (int(rng.integers(185, 245)), int(rng.integers(45, 95)), int(rng.integers(25, 65)))
                pts = np.array(
                    [
                        [cx, cy - radius],
                        [cx - radius, cy + radius - 1],
                        [cx + radius, cy + radius - 1],
                    ],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [pts], color_bgr, lineType=cv2.LINE_AA)

            # Làm mờ và thêm nhiễu cảm biến để tạo độ mơ hồ thực tế giữa các hình nhỏ
            if rng.random() < 0.75:
                canvas = cv2.GaussianBlur(canvas, (5, 5), sigmaX=1.0)
            noise = rng.normal(0.0, 28.0, size=canvas.shape).astype(np.float32)
            img_uint8 = np.clip(canvas + noise, 0, 255).astype(np.uint8)

            # Che khuất ngẫu nhiên một mảng trên ~25% ảnh để tạo ca khó cho Error Analysis
            if rng.random() < 0.25:
                ox = int(rng.integers(5, 19))
                oy = int(rng.integers(5, 19))
                img_uint8[oy : oy + 10, ox : ox + 10] = rng.integers(75, 175, size=(3,), dtype=np.uint8)

            # 3% nhiễu nhãn ngẫu nhiên (mô phỏng dữ liệu gán nhãn sai trong thực tế)
            final_cls = cls_idx
            if rng.random() < 0.03:
                final_cls = int((cls_idx + int(rng.integers(1, len(CLASS_NAMES)))) % len(CLASS_NAMES))

            images.append(img_uint8)
            labels.append(final_cls)
            drawn.append(cls_idx)

    return np.stack(images, axis=0), np.array(labels, dtype=np.int64), np.array(drawn, dtype=np.int64)


class ImageClassifierCNN(nn.Module):
    """Kiến trúc CNN 3 tầng tích chập + gộp trung bình thích ứng AdaptiveAvgPool2d((2, 2)) cho ảnh 32x32."""

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(24, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.15),
            nn.Linear(32 * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def prepare_data(seed: int = SEED) -> dict[str, object]:
    """Sinh ảnh, chia Train/Val/Test phân tầng, chuẩn hóa theo mean, std của Train."""
    x_bgr, y_all, drawn_all = generate_synthetic_bgr_dataset(n_per_class=100, img_size=32, seed=seed)

    # Chia Train 60% / Val 20% / Test 20% phân tầng trước khi tính thống kê chuẩn hóa
    x_tr_bgr, x_tmp_bgr, y_tr, y_tmp, d_tr, d_tmp = train_test_split(
        x_bgr, y_all, drawn_all, test_size=0.40, stratify=y_all, random_state=seed
    )
    x_va_bgr, x_te_bgr, y_va, y_te, _, d_te = train_test_split(
        x_tmp_bgr, y_tmp, d_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )

    # Tính mean/std kênh RGB duy nhất trên tập Train để tránh rò rỉ dữ liệu
    x_tr_rgb_01 = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in x_tr_bgr], axis=0).astype(np.float32) / 255.0
    train_mean = x_tr_rgb_01.mean(axis=(0, 1, 2))
    train_std = x_tr_rgb_01.std(axis=(0, 1, 2))

    print(f"Train/Val/Test: {len(y_tr)}/{len(y_va)}/{len(y_te)} ảnh 32x32")
    print(f"Nhãn bị đổi khi sinh dữ liệu: Train {int(np.sum(y_tr != d_tr))}, Test {int(np.sum(y_te != d_te))}")
    print(f"Mean RGB của Train: {[round(float(v), 3) for v in train_mean]}")
    return {
        "x_tr_bgr": x_tr_bgr, "x_va_bgr": x_va_bgr, "x_te_bgr": x_te_bgr,
        "y_tr": y_tr, "y_va": y_va, "y_te": y_te, "drawn_te": d_te,
        "mean": train_mean, "std": train_std,
        "x_tr": torch.from_numpy(bgr_uint8_to_nchw_float32(x_tr_bgr, mean=train_mean, std=train_std)),
        "x_va": torch.from_numpy(bgr_uint8_to_nchw_float32(x_va_bgr, mean=train_mean, std=train_std)),
        "x_te": torch.from_numpy(bgr_uint8_to_nchw_float32(x_te_bgr, mean=train_mean, std=train_std)),
    }


def imagefolder_demo(data: dict[str, object]) -> None:
    """Quy trình torchvision ImageFolder + DataLoader + transforms.v2 trên thư mục ảnh tạm."""
    v2_eval_tf = v2.Compose(
        [
            v2.Resize((32, 32), antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=data["mean"].tolist(), std=data["std"].tolist()),
        ]
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        ds_root = Path(tmp_dir)
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = ds_root / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            sample_indices = np.where(data["y_tr"] == cls_idx)[0][:2]
            for j, idx in enumerate(sample_indices):
                cv2.imwrite(str(cls_dir / f"sample_{j}.png"), data["x_tr_bgr"][idx])
        folder_ds = tv_datasets.ImageFolder(root=str(ds_root), transform=v2_eval_tf)
        folder_loader = DataLoader(folder_ds, batch_size=4, shuffle=False)
        batch_imgs, batch_lbls = next(iter(folder_loader))
        print(f"ImageFolder: {len(folder_ds)} ảnh, batch {tuple(batch_imgs.shape)}")
        print(f"ImageFolder.class_to_idx: {folder_ds.class_to_idx}")


def train_cnn(
    data: dict[str, object],
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-3,
) -> tuple[nn.Module, list[float], int]:
    """Huấn luyện CNN, giữ trọng số của epoch có val Top-1 cao nhất."""
    model = ImageClassifierCNN(num_classes=len(CLASS_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    val_history: list[float] = []
    train_loader = DataLoader(TensorDataset(data["x_tr"], torch.from_numpy(data["y_tr"])), batch_size=batch_size, shuffle=True)

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(data["x_va"]).numpy()
        val_rep = compute_classification_report(val_logits, data["y_va"], k=2)
        val_history.append(float(val_rep["top1_acc"]))
        if val_rep["top1_acc"] > best_val_acc:
            best_val_acc = float(val_rep["top1_acc"])
            best_epoch = epoch
            best_state = {k_name: v.detach().clone() for k_name, v in model.state_dict().items()}
        if epoch in (1, 10, 20, 30):
            print(f"  Epoch {epoch:2d} | val_loss={val_rep['loss']:.4f} | val_top1={val_rep['top1_acc']:.2f}")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    print(f"Giữ epoch {best_epoch}: val_top1={best_val_acc:.2f}")
    return model, val_history, best_epoch


def train_and_evaluate_pipeline() -> dict[str, object]:
    """Huấn luyện CNN trên ảnh RGB 32x32, đánh giá Top-k, lỗi BGR và phân tích sai số."""
    print("\n=== 3. Huấn luyện CNN phân loại ảnh 5 lớp trên CPU ===")
    set_seed(SEED)
    data = prepare_data(SEED)
    imagefolder_demo(data)

    # Kiểm tra nhanh tương thích shape với torchvision ResNet-18 (weights=None offline;
    # trong thực tế dùng tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT))
    resnet_ref = tv_models.resnet18(weights=None, num_classes=len(CLASS_NAMES))
    resnet_ref.eval()
    with torch.no_grad():
        ref_out = resnet_ref(data["x_tr"][:2])
    print(f"ResNet-18 (weights=None): {tuple(data['x_tr'][:2].shape)} -> logits {tuple(ref_out.shape)}")

    model, val_history, best_epoch = train_cnn(data)
    test_rep, bgr_rep = evaluate_test_and_bgr_trap(model, data)
    return {"data": data, "model": model, "val_history": val_history, "best_epoch": best_epoch,
            "test": test_rep, "bgr": bgr_rep}


# === SNIPPET: topk_and_error_analysis | Đánh giá Test, kiểm chứng bẫy BGR và phân tích mẫu sai tự tin cao ===
def evaluate_test_and_bgr_trap(
    model: nn.Module,
    data: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    """Đánh giá Top-1, Top-2, Macro-F1, lọc mẫu sai tự tin cao và minh họa lỗi quên BGR->RGB."""
    y_te = data["y_te"]
    with torch.no_grad():
        test_logits = model(data["x_te"]).numpy()
    test_rep = compute_classification_report(test_logits, y_te, k=2, top_errors=4)

    print("\n=== 4. Đánh giá tập Test và phân tích sai số ===")
    print(f"Test: loss={test_rep['loss']:.4f} | Top-1={test_rep['top1_acc']:.2f} | Top-2={test_rep['topk_acc']:.2f}")
    print(f"Macro-F1={test_rep['macro_f1']:.4f}")
    print("Confusion Matrix (hàng=thật, cột=dự đoán):")
    print(test_rep["confusion_matrix"])
    for idx, cls_name in enumerate(CLASS_NAMES):
        print(
            f"  Lớp {idx} ({cls_name:13s}): P={test_rep['precision'][idx]:.3f}, "
            f"R={test_rep['recall'][idx]:.3f}, F1={test_rep['f1'][idx]:.3f}"
        )

    print("Mẫu sai tự tin nhất (nhãn / đoán / p / hình vẽ thật):")
    for err in test_rep["top_errors"]:
        drawn = CLASS_NAMES[int(data["drawn_te"][err["index"]])]
        print(
            f"  {err['index']:3d}: {CLASS_NAMES[err['true']]} / {CLASS_NAMES[err['pred']]} / "
            f"{err['pred_prob']:.2f} / {drawn}"
        )

    # Thử nghiệm lỗi truyền nhầm BGR trực tiếp (quên BGR->RGB) vào mô hình đã học trên RGB
    mean, std = data["mean"], data["std"]
    x_te_bgr_wrong = np.transpose(data["x_te_bgr"].astype(np.float32) / 255.0, (0, 3, 1, 2))
    x_te_bgr_wrong = (x_te_bgr_wrong - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)
    with torch.no_grad():
        bgr_logits = model(torch.from_numpy(x_te_bgr_wrong)).numpy()
    bgr_rep = compute_classification_report(bgr_logits, y_te, k=2)
    print(f"Quên BGR->RGB: Top-1={bgr_rep['top1_acc']:.2f} | Top-2={bgr_rep['topk_acc']:.2f}")
    return test_rep, bgr_rep


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    demo_5x5_bgr_to_nchw()
    verify_hand_worked_example()
    train_and_evaluate_pipeline()


if __name__ == "__main__":
    main()
