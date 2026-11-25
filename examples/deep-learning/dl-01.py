"""DL-01: Từ Machine Learning đến Deep Learning (Học biểu diễn, Quy ước Tensor và Phạm vi áp dụng)."""

from __future__ import annotations

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer, load_digits, make_circles
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Thiết lập hạt giống ngẫu nhiên cho NumPy và PyTorch trên CPU.

    Lưu ý: PyTorch không đảm bảo tính tất định tuyệt đối giữa các backend,
    phiên bản phần cứng hoặc khi chuyển từ CPU sang GPU.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: hand_example_tensors | Kiểm chứng ví dụ tính tay và quy ước shape Tensor ===
def verify_hand_example_and_tensors() -> None:
    """Kiểm chứng ví dụ 3 điểm không tách được tuyến tính và minh họa shape Tensor chuẩn."""
    print("=== 1. KIỂM CHỨNG VÍ DỤ TÍNH TAY & QUY ƯỚC TENSOR ===")

    # 3 mẫu 1 chiều: x = [-2, 0, +2], nhãn y = [1, 0, 1]
    X_np = np.array([[-2.0], [0.0], [2.0]], dtype=np.float32)
    y_np = np.array([[1.0], [0.0], [1.0]], dtype=np.float32)

    # Mô hình tuyến tính thuần trên X thô (N=3, d=1) không thể tách 0 khỏi {-2, +2}
    lin_raw = LogisticRegression(C=100.0, random_state=SEED).fit(X_np, y_np.ravel())
    acc_lin_raw = accuracy_score(y_np.ravel(), lin_raw.predict(X_np))
    print(f"LogisticRegression trên X thô (3, 1): prob={np.round(lin_raw.predict_proba(X_np)[:, 1], 4).tolist()} | Acc={acc_lin_raw:.4f}")

    # Tạo đặc trưng thủ công phi(x) = [x, x^2] (N=3, d=2)
    X_manual = np.hstack([X_np, X_np ** 2])
    lin_man = LogisticRegression(C=100.0, random_state=SEED).fit(X_manual, y_np.ravel())
    acc_lin_man = accuracy_score(y_np.ravel(), lin_man.predict(X_manual))
    print(f"LogisticRegression trên [x, x^2] (3, 2): prob={np.round(lin_man.predict_proba(X_manual)[:, 1], 4).tolist()} | Acc={acc_lin_man:.4f}")

    # Mạng neuron 1 lớp ẩn PyTorch với trọng số khớp ví dụ tính tay
    layer1 = nn.Linear(1, 2)
    layer2 = nn.Linear(2, 1)
    with torch.no_grad():
        # PyTorch lưu trọng số dạng (d_out, d_in) và tính Z = X @ W.T + b
        layer1.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        layer1.bias.copy_(torch.tensor([-1.0, -1.0]))
        layer2.weight.copy_(torch.tensor([[4.0, 4.0]]))
        layer2.bias.copy_(torch.tensor([-2.0]))

    X_t = torch.from_numpy(X_np)
    y_t = torch.from_numpy(y_np)
    with torch.no_grad():
        h_t = torch.relu(layer1(X_t))
        logits_t = layer2(h_t)
        probs_t = torch.sigmoid(logits_t)
        bce_loss = nn.BCEWithLogitsLoss()(logits_t, y_t)

    print(f"Biểu diễn ẩn H shape={tuple(h_t.shape)}: {h_t.numpy().tolist()}")
    print(f"Logits z^(2) shape={tuple(logits_t.shape)}: {logits_t.numpy().ravel().tolist()}")
    print(f"Xác suất dự đoán p_hat: {[round(float(v), 4) for v in probs_t.ravel()]}")
    print(f"BCEWithLogitsLoss (khớp tính tay ln(1+e^-2)=0.1269): {float(bce_loss):.4f}")

    # Minh họa 3 quy ước Tensor phổ biến trong Deep Learning
    rng = np.random.default_rng(SEED)
    tabular_batch = torch.from_numpy(rng.normal(size=(4, 8)).astype(np.float32))
    img_hwc_uint8 = rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
    # Chuyển từ (N, H, W, C) của NumPy/OpenCV sang (N, C, H, W) float32 chuẩn hóa [0, 1] cho PyTorch
    img_nchw = torch.from_numpy(img_hwc_uint8).permute(0, 3, 1, 2).float() / 255.0
    seq_batch = torch.from_numpy(rng.normal(size=(4, 12, 64)).astype(np.float32))

    proj = nn.Linear(8, 16)
    print(
        f"\nQuy ước Tensor: Tabular (N, d)={tuple(tabular_batch.shape)} -> "
        f"Linear(8, 16) W={tuple(proj.weight.shape)}, out={tuple(proj(tabular_batch).shape)}"
    )
    print(f"Quy ước Tensor: Ảnh NumPy (N, H, W, C)={img_hwc_uint8.shape} -> PyTorch (N, C, H, W)={tuple(img_nchw.shape)}, min={float(img_nchw.min()):.3f}, max={float(img_nchw.max()):.3f}")
    print(f"Quy ước Tensor: Chuỗi / Transformer (N, T, d_model)={tuple(seq_batch.shape)}")


# === SNIPPET: representation_learning_rings | Học biểu diễn đầu cuối trên dữ liệu phi tuyến ===
class RingMLP(nn.Module):
    """Mạng MLP 2 lớp ẩn học biểu diễn không gian mới giúp tách hai vòng tròn đồng tâm."""

    def __init__(self, in_dim: int = 2, hidden_dim: int = 16) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Trích xuất vector biểu diễn ẩn h có shape (N, hidden_dim)."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về logits thô shape (N, 1) để truyền trực tiếp vào BCEWithLogitsLoss."""
        return self.head(self.encode(x))


def compare_representation_learning() -> None:
    """So sánh Logistic Regression thô, tạo đặc trưng thủ công và PyTorch MLP học biểu diễn."""
    print("\n=== 2. HỌC BIỂU DIỄN TRÊN DỮ LIỆU VÒNG TRÒN ĐỒNG TÂM ===")
    X, y = make_circles(n_samples=800, noise=0.08, factor=0.45, random_state=SEED)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    # 1. Logistic Regression trên đặc trưng gốc (N, 2)
    clf_raw = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(random_state=SEED))])
    clf_raw.fit(X_tr, y_tr)
    acc_raw_tr = accuracy_score(y_tr, clf_raw.predict(X_tr))
    acc_raw_te = accuracy_score(y_te, clf_raw.predict(X_te))

    # 2. Logistic Regression với đặc trưng hình học thủ công [x1, x2, x1^2, x2^2, x1*x2, r^2]
    def make_manual_features(arr: np.ndarray) -> np.ndarray:
        x1, x2 = arr[:, 0], arr[:, 1]
        return np.column_stack([x1, x2, x1 ** 2, x2 ** 2, x1 * x2, x1 ** 2 + x2 ** 2])

    clf_manual = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(random_state=SEED))])
    clf_manual.fit(make_manual_features(X_tr), y_tr)
    acc_man_tr = accuracy_score(y_tr, clf_manual.predict(make_manual_features(X_tr)))
    acc_man_te = accuracy_score(y_te, clf_manual.predict(make_manual_features(X_te)))

    # 3. PyTorch MLP học đầu cuối không cần thiết kế đặc trưng thủ công
    scaler = StandardScaler()
    X_tr_s = torch.from_numpy(scaler.fit_transform(X_tr).astype(np.float32))
    X_te_s = torch.from_numpy(scaler.transform(X_te).astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1)

    model = RingMLP(in_dim=2, hidden_dim=16)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

    model.train()
    for _ in range(250):
        optimizer.zero_grad()
        logits = model(X_tr_s)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred_tr = (torch.sigmoid(model(X_tr_s)).ravel().numpy() >= 0.5).astype(int)
        pred_te = (torch.sigmoid(model(X_te_s)).ravel().numpy() >= 0.5).astype(int)
        # Lấy biểu diễn ẩn đã học H để kiểm tra khả năng tách tuyến tính
        H_tr = model.encode(X_tr_s).numpy()
        H_te = model.encode(X_te_s).numpy()

    acc_mlp_tr = accuracy_score(y_tr, pred_tr)
    acc_mlp_te = accuracy_score(y_te, pred_te)

    # Huấn luyện một bộ phân loại tuyến tính trên biểu diễn ẩn H vừa học
    probe = LogisticRegression(max_iter=1000, random_state=SEED).fit(H_tr, y_tr)
    acc_probe_te = accuracy_score(y_te, probe.predict(H_te))

    print(f"LogReg trên X thô (N, 2)       | Train Acc={acc_raw_tr:.4f} | Test Acc={acc_raw_te:.4f}")
    print(f"LogReg + Feature Eng (N, 6)    | Train Acc={acc_man_tr:.4f} | Test Acc={acc_man_te:.4f}")
    print(f"PyTorch MLP end-to-end (N, 2)  | Train Acc={acc_mlp_tr:.4f} | Test Acc={acc_mlp_te:.4f}")
    print(f"Linear probe trên biểu diễn H (N, 16): Test Acc={acc_probe_te:.4f}")


# === SNIPPET: tabular_vs_image_regimes | So sánh ML truyền thống và DL trên dữ liệu bảng và ảnh ===
class TinyDigitCNN(nn.Module):
    """Mạng CNN nhỏ xử lý tensor ảnh (N, 1, 8, 8) để khai thác cấu trúc không gian 2D."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Linear(32 * 2 * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        flat = torch.flatten(feat, start_dim=1)
        return self.classifier(flat)


def compare_tabular_and_image_regimes() -> None:
    """Đối chiếu hiệu năng và thời gian chạy giữa ML cổ điển và PyTorch trên dữ liệu bảng và ảnh."""
    print("\n=== 3. ĐỐI CHIẾU DỮ LIỆU BẢNG (TABULAR) VÀ ẢNH (IMAGE) ===")

    # Phần A: Dữ liệu bảng nhỏ có cấu trúc (569 mẫu, 30 đặc trưng)
    cancer = load_breast_cancer()
    X_tab_tr, X_tab_te, y_tab_tr, y_tab_te = train_test_split(
        cancer.data, cancer.target, test_size=0.25, stratify=cancer.target, random_state=SEED
    )

    t0 = time.perf_counter()
    gbdt = HistGradientBoostingClassifier(max_depth=4, max_iter=80, random_state=SEED).fit(X_tab_tr, y_tab_tr)
    gbdt_time = time.perf_counter() - t0
    gbdt_acc = accuracy_score(y_tab_te, gbdt.predict(X_tab_te))

    t0 = time.perf_counter()
    lr_tab = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, random_state=SEED))])
    lr_tab.fit(X_tab_tr, y_tab_tr)
    lr_time = time.perf_counter() - t0
    lr_acc = accuracy_score(y_tab_te, lr_tab.predict(X_tab_te))

    tab_scaler = StandardScaler()
    X_tab_tr_s = torch.from_numpy(tab_scaler.fit_transform(X_tab_tr).astype(np.float32))
    X_tab_te_s = torch.from_numpy(tab_scaler.transform(X_tab_te).astype(np.float32))
    y_tab_tr_t = torch.from_numpy(y_tab_tr.astype(np.float32)).unsqueeze(1)

    t0 = time.perf_counter()
    tab_mlp = nn.Sequential(nn.Linear(30, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    opt_tab = torch.optim.Adam(tab_mlp.parameters(), lr=0.01)
    loss_tab_fn = nn.BCEWithLogitsLoss()
    tab_mlp.train()
    for _ in range(120):
        opt_tab.zero_grad()
        loss = loss_tab_fn(tab_mlp(X_tab_tr_s), y_tab_tr_t)
        loss.backward()
        opt_tab.step()
    mlp_tab_time = time.perf_counter() - t0
    tab_mlp.eval()
    with torch.no_grad():
        mlp_tab_pred = (torch.sigmoid(tab_mlp(X_tab_te_s)).ravel().numpy() >= 0.5).astype(int)
    mlp_tab_acc = accuracy_score(y_tab_te, mlp_tab_pred)

    print(f"Tabular (Breast Cancer, shape={cancer.data.shape}):")
    print(f"  LogReg (ML tuyến tính) | Test Acc={lr_acc:.4f} | Time={lr_time:.3f}s")
    print(f"  HistGBDT (ML cây)      | Test Acc={gbdt_acc:.4f} | Time={gbdt_time:.3f}s")
    print(f"  PyTorch MLP (DL)       | Test Acc={mlp_tab_acc:.4f} | Time={mlp_tab_time:.3f}s")

    # Phần B: Dữ liệu ảnh chữ số viết tay (N, 1, 8, 8)
    digits = load_digits()
    X_img = (digits.images / 16.0).astype(np.float32)  # Chuẩn hóa về [0, 1]
    y_img = digits.target
    X_img_tr, X_img_te, y_img_tr, y_img_te = train_test_split(
        X_img, y_img, test_size=0.25, stratify=y_img, random_state=SEED
    )

    # Mô hình ML tuyến tính chỉ thấy ảnh bị trải phẳng thành 64 cột rời rạc (N, 64)
    lr_img = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_img_tr.reshape(-1, 64), y_img_tr)
    acc_lr_img = accuracy_score(y_img_te, lr_img.predict(X_img_te.reshape(-1, 64)))

    # PyTorch CNN nhận đúng tensor 4D (N, 1, 8, 8)
    X_img_tr_t = torch.from_numpy(X_img_tr).unsqueeze(1)
    X_img_te_t = torch.from_numpy(X_img_te).unsqueeze(1)
    y_img_tr_t = torch.from_numpy(y_img_tr.astype(np.int64))

    torch.manual_seed(SEED)
    loader = DataLoader(TensorDataset(X_img_tr_t, y_img_tr_t), batch_size=64, shuffle=True)
    cnn = TinyDigitCNN(num_classes=10)
    opt_cnn = torch.optim.Adam(cnn.parameters(), lr=0.01)
    ce_loss = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    cnn.train()
    for _ in range(30):
        for bx, by in loader:
            opt_cnn.zero_grad()
            loss = ce_loss(cnn(bx), by)
            loss.backward()
            opt_cnn.step()
    cnn_time = time.perf_counter() - t0

    cnn.eval()
    with torch.no_grad():
        pred_cnn = cnn(X_img_te_t).argmax(dim=1).numpy()
    acc_cnn_img = accuracy_score(y_img_te, pred_cnn)

    # Kiểm tra độ bền khi ảnh tập Test bị dịch chuyển nhẹ 1 pixel sang phải (padding 0 ở cột trái)
    X_img_te_shifted = np.zeros_like(X_img_te)
    X_img_te_shifted[:, :, 1:] = X_img_te[:, :, :-1]
    acc_lr_shifted = accuracy_score(y_img_te, lr_img.predict(X_img_te_shifted.reshape(-1, 64)))
    with torch.no_grad():
        pred_cnn_shifted = cnn(torch.from_numpy(X_img_te_shifted).unsqueeze(1)).argmax(dim=1).numpy()
    acc_cnn_shifted = accuracy_score(y_img_te, pred_cnn_shifted)

    print(f"\nImage (Digits, PyTorch tensor shape={tuple(X_img_tr_t.shape)}):")
    print(f"  LogReg phẳng (N, 64)    | Test gốc={acc_lr_img:.4f} | Dịch 1px={acc_lr_shifted:.4f}")
    print(f"  PyTorch CNN (N, 1, 8, 8)| Test gốc={acc_cnn_img:.4f} | Dịch 1px={acc_cnn_shifted:.4f} | Time={cnn_time:.3f}s")


def main() -> None:
    set_seed(SEED)
    verify_hand_example_and_tensors()
    compare_representation_learning()
    compare_tabular_and_image_regimes()


if __name__ == "__main__":
    main()
