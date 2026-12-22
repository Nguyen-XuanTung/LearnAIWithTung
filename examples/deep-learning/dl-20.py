"""DL-20: Dự án Deep Learning hoàn chỉnh với PyTorch (phân loại ảnh từ đầu đến cuối)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

SEED = 42
# Bật True khi chạy trên Google Colab có GPU để tải và huấn luyện trên Fashion-MNIST (28x28)
FULL_COLAB_MODE = False


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU.

    Lưu ý: PyTorch không đảm bảo tái lập tuyệt đối 100% giữa các phiên bản
    hoặc khi chuyển đổi giữa các backend phần cứng khác nhau (CPU so với GPU).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return rng


class DigitsImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Custom Dataset đóng gói ảnh (N, C, H, W) float32 và nhãn phân loại int64."""

    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.images = torch.from_numpy(np.asarray(images, dtype=np.float32)).clone()
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64)).clone()

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


# === SNIPPET: data_pipeline | Chuẩn bị dữ liệu chống rò rỉ và DataLoader ===
def build_dataloaders(
    batch_size: int = 64,
    seed: int = SEED,
    full_colab_mode: bool = FULL_COLAB_MODE,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, float]]:
    """Tải dữ liệu, tách Train/Val/Test phân tầng và chuẩn hóa chỉ theo tập Train."""
    if full_colab_mode:
        # Nhánh tùy chọn cho môi trường Colab GPU: tải Fashion-MNIST 28x28 qua torchvision
        from torchvision import datasets, transforms

        base_tf = transforms.ToTensor()
        full_train = datasets.FashionMNIST(root="./.runtime/data", train=True, download=True, transform=base_tf)
        test_ds_raw = datasets.FashionMNIST(root="./.runtime/data", train=False, download=True, transform=base_tf)
        x_full = full_train.data.numpy().astype(np.float32) / 255.0
        y_full = full_train.targets.numpy().astype(np.int64)
        x_test_np = test_ds_raw.data.numpy().astype(np.float32) / 255.0
        y_test_np = test_ds_raw.targets.numpy().astype(np.int64)
        x_tr_np, x_val_np, y_tr_np, y_val_np = train_test_split(
            x_full, y_full, test_size=0.15, stratify=y_full, random_state=seed
        )
        x_tr_np = x_tr_np[:, None, :, :]
        x_val_np = x_val_np[:, None, :, :]
        x_test_np = x_test_np[:, None, :, :]
    else:
        # Chế độ mặc định trên CPU (< 8s): dùng load_digits (1,797 ảnh xám 8x8, 10 lớp)
        digits = load_digits()
        images = digits.images.astype(np.float32) / 16.0  # Đưa pixel gốc [0, 16] về [0, 1]
        labels = digits.target.astype(np.int64)

        # Tách 70% Train, 15% Val, 15% Test có phân tầng để giữ nguyên tỷ lệ từng chữ số
        x_tr_np, x_tmp_np, y_tr_np, y_tmp_np = train_test_split(
            images, labels, test_size=0.30, stratify=labels, random_state=seed
        )
        x_val_np, x_test_np, y_val_np, y_test_np = train_test_split(
            x_tmp_np, y_tmp_np, test_size=0.50, stratify=y_tmp_np, random_state=seed
        )
        # Chuyển về quy ước tensor ảnh PyTorch (N, C, H, W) với C=1
        x_tr_np = x_tr_np[:, None, :, :]
        x_val_np = x_val_np[:, None, :, :]
        x_test_np = x_test_np[:, None, :, :]

    # Chỉ tính mean/std trên tập Train để loại bỏ hoàn toàn rò rỉ dữ liệu từ Val/Test
    train_mean = float(x_tr_np.mean())
    train_std = float(x_tr_np.std())
    eps = 1e-6

    x_tr_norm = (x_tr_np - train_mean) / (train_std + eps)
    x_val_norm = (x_val_np - train_mean) / (train_std + eps)
    x_test_norm = (x_test_np - train_mean) / (train_std + eps)

    train_ds = DigitsImageDataset(x_tr_norm, y_tr_np)
    val_ds = DigitsImageDataset(x_val_norm, y_val_np)
    test_ds = DigitsImageDataset(x_test_norm, y_test_np)

    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=dl_gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    stats = {
        "n_train": float(len(train_ds)),
        "n_val": float(len(val_ds)),
        "n_test": float(len(test_ds)),
        "train_mean": train_mean,
        "train_std": train_std,
        "height": float(x_tr_norm.shape[2]),
        "width": float(x_tr_norm.shape[3]),
    }
    return train_loader, val_loader, test_loader, stats


def verify_hand_calculation() -> None:
    """Kiểm chứng ví dụ tính bằng tay về chuẩn hóa, nhánh tắt ResNet và chỉ số đánh giá."""
    print("=== 1. Kiểm chứng ví dụ tính bằng tay ===")
    patch_raw = np.array([[4.0, 8.0], [12.0, 16.0]], dtype=np.float64)
    patch_scaled = patch_raw / 16.0  # [0.25, 0.50; 0.75, 1.00]
    mu_train, sigma_train = 0.30, 0.35
    x_norm = (patch_scaled - mu_train) / sigma_train
    # Giả sử nhánh chính F(x) tạo phần dư tại 4 ô, nhánh tắt cộng thẳng x_norm
    residual_fx = np.array([[0.20, -0.10], [0.05, 0.30]], dtype=np.float64)
    out_block = np.maximum(0.0, x_norm + residual_fx)
    print("Chuẩn hóa (x - mu)/sigma:", np.round(x_norm, 4).tolist())
    print("Đầu ra ReLU(x + F(x)):", np.round(out_block, 4).tolist())

    # Minh họa tính xác suất Softmax và biên độ tự tin cho 1 mẫu dự đoán nhầm
    logits_sample = np.array([2.5, 2.0, 0.5], dtype=np.float64)
    shifted = logits_sample - np.max(logits_sample)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    print("Xác suất Softmax mẫu:", np.round(probs, 4).tolist())


# === SNIPPET: models_and_training | Kiến trúc BaselineMLP, MiniResNet và vòng lặp train/val ===
class BaselineMLP(nn.Module):
    """Mạng đa lớp cơ sở làm mốc so sánh tối thiểu trên ảnh đã trải phẳng."""

    def __init__(self, in_features: int = 64, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 48),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(48, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    """Khối Residual chuẩn: Conv2d(bias=False) -> BatchNorm2d -> ReLU + skip connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        # Đặt bias=False vì BatchNorm2d đứng ngay sau sẽ trừ đi trung bình theo kênh
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            # Dùng tích chập 1x1 đồng bộ số kênh và độ phân giải cho nhánh tắt
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class MiniResNet(nn.Module):
    """Mạng phân loại ảnh gọn nhẹ dùng khối Residual và Global Average Pooling."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 12, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=False),
        )
        self.stage1 = ResidualBlock(12, 12, stride=1)
        self.stage2 = ResidualBlock(12, 24, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(24, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        return self.head(x)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Chạy đúng một epoch ở chế độ model.train() và trả về (loss, accuracy)."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(dim=1) == yb).sum().item())
        total_samples += bs

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Đánh giá trên Val/Test ở chế độ model.eval() + no_grad, trả về cả xác suất."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        probs = torch.softmax(logits, dim=1)

        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_probs.append(probs.cpu().numpy())
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(yb.cpu().numpy())

    return (
        total_loss / total_samples,
        float(np.mean(np.concatenate(all_preds) == np.concatenate(all_targets))),
        np.concatenate(all_probs),
        np.concatenate(all_preds),
        np.concatenate(all_targets),
    )


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    checkpoint_path: Path | None = None,
    stats: dict[str, float] | None = None,
) -> dict[str, float]:
    """Huấn luyện mô hình, điều chỉnh learning rate và lưu checkpoint tốt nhất."""
    criterion = nn.CrossEntropyLoss()
    decay_params = [
        p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and not n.endswith(".bias")
    ]
    no_decay_params = [
        p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or n.endswith(".bias"))
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 1e-4},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Ưu tiên val_acc cao nhất; nếu bằng nhau thì chọn val_loss thấp hơn
        is_better = (val_acc > best_val_acc) or (np.isclose(val_acc, best_val_acc) and val_loss < best_val_loss)
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            if checkpoint_path is not None:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_acc": best_val_acc,
                        "val_loss": best_val_loss,
                        "train_mean": stats["train_mean"] if stats else 0.0,
                        "train_std": stats["train_std"] if stats else 1.0,
                    },
                    checkpoint_path,
                )

        if epoch in (1, 4, 8, epochs):
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

    return {
        "best_epoch": float(best_epoch),
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "history": history,
    }


# === SNIPPET: checkpoint_and_error_analysis | Tải lại checkpoint, ma trận nhầm lẫn và phân tích sai số ===
def analyze_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    top_k: int = 3,
) -> None:
    """In ma trận nhầm lẫn, các cặp nhầm phổ biến nhất và các mẫu sai tự tin cao."""
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix trên tập Test (10x10):")
    print(cm)

    # Tìm các cặp (nhãn thật, nhãn đoán) bị nhầm nhiều nhất ngoài đường chéo chính
    confused_pairs: list[tuple[int, int, int]] = []
    for true_cls in range(cm.shape[0]):
        for pred_cls in range(cm.shape[1]):
            if true_cls != pred_cls and cm[true_cls, pred_cls] > 0:
                confused_pairs.append((int(cm[true_cls, pred_cls]), true_cls, pred_cls))
    confused_pairs.sort(reverse=True)
    print("Top cặp nhầm lẫn (true -> pred: count):", [(t, p, c) for c, t, p in confused_pairs[:5]])

    wrong_indices = np.where(y_true != y_pred)[0]
    print(f"Tổng số mẫu dự đoán sai trên Test: {len(wrong_indices)}/{len(y_true)}")
    if len(wrong_indices) == 0:
        return

    # Sắp xếp mẫu sai theo độ tự tin của dự đoán sai để ưu tiên kiểm tra lỗi nghiêm trọng
    wrong_conf = probs[wrong_indices, y_pred[wrong_indices]]
    order = np.argsort(-wrong_conf)
    print(f"Top-{min(top_k, len(wrong_indices))} mẫu sai có độ tự tin cao nhất:")
    for rank in range(min(top_k, len(wrong_indices))):
        idx = int(wrong_indices[order[rank]])
        t_lbl = int(y_true[idx])
        p_lbl = int(y_pred[idx])
        p_prob = float(probs[idx, p_lbl])
        t_prob = float(probs[idx, t_lbl])
        print(
            f"  test_idx={idx:3d} | true={t_lbl} (p={t_prob:.4f}) "
            f"| pred={p_lbl} (p={p_prob:.4f})"
        )


# === SNIPPET: main_run | Chạy cả dự án: dữ liệu, hai mô hình, checkpoint, Test và phân tích sai số ===
def run_project() -> dict:
    """Chạy toàn bộ dự án và trả về lịch sử huấn luyện cùng kết quả trên tập Test."""
    set_seed(SEED)
    device = torch.device("cuda" if (FULL_COLAB_MODE and torch.cuda.is_available()) else "cpu")

    verify_hand_calculation()

    print("\n=== 2. Chuẩn bị dữ liệu và DataLoader ===")
    train_loader, val_loader, test_loader, stats = build_dataloaders(batch_size=64, seed=SEED)
    in_h = int(stats["height"])
    in_w = int(stats["width"])
    print(
        f"Kích thước chia tập: train={int(stats['n_train'])}, val={int(stats['n_val'])}, "
        f"test={int(stats['n_test'])} | tensor ảnh: (N, 1, {in_h}, {in_w})"
    )
    print(f"Thống kê chuẩn hóa chỉ từ Train: mean={stats['train_mean']:.4f}, std={stats['train_std']:.4f}")

    criterion = nn.CrossEntropyLoss()

    # Dùng TemporaryDirectory để không để lại tệp nhị phân .pt trong kho mã nguồn
    with tempfile.TemporaryDirectory() as tmp_dir:
        mlp_ckpt_path = Path(tmp_dir) / "mlp_best.pt"
        ckpt_path = Path(tmp_dir) / "miniresnet_best.pt"

        print("\n=== 3. Huấn luyện BaselineMLP (mốc so sánh) ===")
        set_seed(SEED)
        if train_loader.generator is not None:
            train_loader.generator.manual_seed(SEED)
        mlp = BaselineMLP(in_features=in_h * in_w, num_classes=10).to(device)
        print(f"BaselineMLP params={count_trainable_params(mlp):,}")
        mlp_summary = fit_model(
            mlp,
            train_loader,
            val_loader,
            epochs=12,
            lr=3e-3,
            device=device,
            checkpoint_path=mlp_ckpt_path,
            stats=stats,
        )
        print(
            f"BaselineMLP best_epoch={int(mlp_summary['best_epoch'])}, "
            f"best_val_acc={mlp_summary['best_val_acc']:.4f}, best_val_loss={mlp_summary['best_val_loss']:.4f}"
        )

        print("\n=== 4. Huấn luyện MiniResNet và lưu checkpoint tốt nhất ===")
        set_seed(SEED)
        if train_loader.generator is not None:
            train_loader.generator.manual_seed(SEED)
        resnet = MiniResNet(in_channels=1, num_classes=10).to(device)
        print(f"MiniResNet params={count_trainable_params(resnet):,}")
        res_summary = fit_model(
            resnet,
            train_loader,
            val_loader,
            epochs=12,
            lr=3e-3,
            device=device,
            checkpoint_path=ckpt_path,
            stats=stats,
        )
        print(
            f"MiniResNet best_epoch={int(res_summary['best_epoch'])}, "
            f"best_val_acc={res_summary['best_val_acc']:.4f}, best_val_loss={res_summary['best_val_loss']:.4f}"
        )

        print("\n=== 5. Tải lại checkpoint và đánh giá 1 lần trên tập Test ===")
        mlp_ckpt = torch.load(mlp_ckpt_path, map_location=device, weights_only=True)
        mlp_reloaded = BaselineMLP(in_features=in_h * in_w, num_classes=10).to(device)
        mlp_reloaded.load_state_dict(mlp_ckpt["model_state_dict"])

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        reloaded = MiniResNet(in_channels=1, num_classes=10).to(device)
        reloaded.load_state_dict(ckpt["model_state_dict"])

        test_loss, test_acc, test_probs, test_preds, test_targets = evaluate(
            reloaded, test_loader, criterion, device
        )
        test_macro_f1 = float(f1_score(test_targets, test_preds, average="macro"))
        print(
            f"Checkpoint khôi phục từ epoch {ckpt['epoch']}: "
            f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}, test_macro_f1={test_macro_f1:.4f}"
        )

        # Đánh giá BaselineMLP (khôi phục từ checkpoint tốt nhất) trên cùng tập Test để đối chiếu công bằng
        _, mlp_test_acc, _, mlp_preds, _ = evaluate(mlp_reloaded, test_loader, criterion, device)
        mlp_macro_f1 = float(f1_score(test_targets, mlp_preds, average="macro"))
        print(f"Đối chiếu trên Test: BaselineMLP acc={mlp_test_acc:.4f} (F1={mlp_macro_f1:.4f}) vs MiniResNet acc={test_acc:.4f} (F1={test_macro_f1:.4f})")

        print("\n=== 6. Phân tích sai số trên tập Test ===")
        analyze_errors(test_targets, test_preds, test_probs, top_k=3)
        report = classification_report(test_targets, test_preds, digits=4)
        print("\nBáo cáo theo từng lớp (classification_report):")
        print(report.rstrip())

    test_images = test_loader.dataset.images.numpy() * (stats["train_std"] + 1e-6) + stats["train_mean"]
    return {
        "mlp": mlp_summary,
        "resnet": res_summary,
        "test_targets": test_targets,
        "test_preds": test_preds,
        "test_probs": test_probs,
        "test_images": test_images[:, 0],
    }


def main() -> None:
    t_start = time.perf_counter()
    run_project()
    print(f"\nTổng thời gian chạy CPU: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
