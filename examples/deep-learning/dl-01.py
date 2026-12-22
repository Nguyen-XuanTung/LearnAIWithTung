"""DL-01: Khi nào dùng Deep Learning thay cho Machine Learning (Tabular ML vs PyTorch DL)."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_digits, make_circles
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


def set_seed(seed: int = SEED) -> None:
    """Cố định hạt giống ngẫu nhiên cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_churn_dataframe(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Đọc telecom_churn.csv cục bộ hoặc tải từ GitHub raw khi chạy trên Colab."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    return pd.read_csv(source)


# === SNIPPET: tabular_vs_dl_churn | So sánh ML cổ điển và PyTorch MLP trên dữ liệu bảng thực tế ===
class TabularChurnMLP(nn.Module):
    """Mạng MLP 2 lớp ẩn cho dữ liệu bảng đã tiền xử lý dạng (N, d)."""

    def __init__(self, in_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # Raw logits (N, 1) cho BCEWithLogitsLoss


def compare_tabular_ml_vs_mlp() -> None:
    """Đối chiếu LogisticRegression, HistGradientBoosting và PyTorch MLP trên telecom_churn.csv."""
    print("=== 1. Dữ liệu bảng (telecom_churn.csv): ML cổ điển vs PyTorch MLP ===")
    df = load_churn_dataframe()
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                cat_cols,
            ),
        ]
    )

    # 1. Baseline LogisticRegression
    t0 = time.perf_counter()
    pipe_lr = Pipeline([("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    pipe_lr.fit(X_train, y_train)
    lr_time = time.perf_counter() - t0
    lr_prob = pipe_lr.predict_proba(X_test)[:, 1]
    lr_acc = accuracy_score(y_test, (lr_prob >= 0.5).astype(int))
    lr_auc = roc_auc_score(y_test, lr_prob)

    # 2. HistGradientBoostingClassifier
    t0 = time.perf_counter()
    pipe_gbdt = Pipeline([("prep", preprocessor), ("clf", HistGradientBoostingClassifier(max_depth=4, max_iter=80, random_state=SEED))])
    pipe_gbdt.fit(X_train, y_train)
    gbdt_time = time.perf_counter() - t0
    gbdt_prob = pipe_gbdt.predict_proba(X_test)[:, 1]
    gbdt_acc = accuracy_score(y_test, (gbdt_prob >= 0.5).astype(int))
    gbdt_auc = roc_auc_score(y_test, gbdt_prob)

    # 3. PyTorch MLP dùng đúng ma trận đã fit trên X_train (chống data leakage)
    X_tr_arr = preprocessor.fit_transform(X_train).astype(np.float32)
    X_te_arr = preprocessor.transform(X_test).astype(np.float32)
    train_ds = TensorDataset(
        torch.from_numpy(X_tr_arr),
        torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    torch.manual_seed(SEED)
    mlp = TabularChurnMLP(in_dim=X_tr_arr.shape[1], hidden_dim=32)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=5e-3, weight_decay=1e-3)

    t0 = time.perf_counter()
    mlp.train()
    for _ in range(35):
        for bx, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(mlp(bx), by)
            loss.backward()
            optimizer.step()
    mlp_time = time.perf_counter() - t0

    mlp.eval()
    with torch.no_grad():
        mlp_prob = torch.sigmoid(mlp(torch.from_numpy(X_te_arr))).squeeze(1).numpy()
    mlp_acc = accuracy_score(y_test, (mlp_prob >= 0.5).astype(int))
    mlp_auc = roc_auc_score(y_test, mlp_prob)

    print(f"Dataset shape={df.shape} | Train={X_tr_arr.shape} | Test={X_te_arr.shape}")
    print(f"  LogReg (ML tuyến tính) | Test Acc={lr_acc:.4f} | ROC-AUC={lr_auc:.4f}")
    print(f"  HistGBDT (ML cây)      | Test Acc={gbdt_acc:.4f} | ROC-AUC={gbdt_auc:.4f}")
    print(f"  PyTorch MLP (DL)       | Test Acc={mlp_acc:.4f} | ROC-AUC={mlp_auc:.4f}")
    # Thời gian đổi theo máy, nên in riêng một dòng
    print(f"  Thời gian huấn luyện: LogReg {lr_time:.3f}s, HistGBDT {gbdt_time:.3f}s, MLP {mlp_time:.3f}s")


# === SNIPPET: representation_learning_rings | Học biểu diễn đầu cuối trên dữ liệu phi tuyến ===
class RingMLP(nn.Module):
    """Mạng MLP 2 lớp ẩn tự học biểu diễn tách hai vòng tròn đồng tâm từ tọa độ thô."""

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
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def compare_representation_learning() -> None:
    """So sánh LogisticRegression thô, Feature Engineering tay và PyTorch RingMLP."""
    print("\n=== 2. Học biểu diễn đầu cuối trên dữ liệu vòng tròn đồng tâm ===")
    X, y = make_circles(n_samples=600, noise=0.08, factor=0.45, random_state=SEED)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    clf_raw = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(random_state=SEED))])
    clf_raw.fit(X_tr, y_tr)
    acc_raw = accuracy_score(y_te, clf_raw.predict(X_te))

    def make_manual_features(arr: np.ndarray) -> np.ndarray:
        x1, x2 = arr[:, 0], arr[:, 1]
        return np.column_stack([x1, x2, x1**2, x2**2, x1 * x2])

    clf_manual = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(random_state=SEED))])
    clf_manual.fit(make_manual_features(X_tr), y_tr)
    acc_man = accuracy_score(y_te, clf_manual.predict(make_manual_features(X_te)))

    scaler = StandardScaler()
    X_tr_t = torch.from_numpy(scaler.fit_transform(X_tr).astype(np.float32))
    X_te_t = torch.from_numpy(scaler.transform(X_te).astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1)

    torch.manual_seed(SEED)
    model = RingMLP(in_dim=2, hidden_dim=16)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)

    model.train()
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(X_tr_t), y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred_te = (torch.sigmoid(model(X_te_t)).squeeze(1).numpy() >= 0.5).astype(int)
        H_tr = model.encode(X_tr_t).numpy()
        H_te = model.encode(X_te_t).numpy()

    acc_mlp = accuracy_score(y_te, pred_te)
    probe = LogisticRegression(max_iter=1000, random_state=SEED).fit(H_tr, y_tr)
    acc_probe = accuracy_score(y_te, probe.predict(H_te))

    print(f"LogReg trên X thô (N, 2)               | Test Acc={acc_raw:.4f}")
    print(f"LogReg + Feature Engineering tay (N, 5)| Test Acc={acc_man:.4f}")
    print(f"PyTorch RingMLP end-to-end (N, 2)      | Test Acc={acc_mlp:.4f}")
    print(f"Linear probe trên biểu diễn H (N, 16)  | Test Acc={acc_probe:.4f}")


# === SNIPPET: image_inductive_bias_and_shapes | Quy ước Tensor và lợi thế CNN trên ảnh ===
class TinyDigitCNN(nn.Module):
    """Mạng CNN nhỏ khai thác cấu trúc không gian 2D (N, 1, 8, 8)."""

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
        return self.classifier(torch.flatten(feat, start_dim=1))


def compare_image_inductive_bias() -> None:
    """Chứng minh ba quy ước Tensor và khả năng chịu dịch chuyển 1px của CNN vs LogReg."""
    print("\n=== 3. Quy ước Tensor PyTorch và dữ liệu ảnh (Digits) ===")
    rng = np.random.default_rng(SEED)
    img_hwc_uint8 = rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
    img_nchw = torch.from_numpy(img_hwc_uint8).permute(0, 3, 1, 2).float() / 255.0
    seq_batch = torch.randn(4, 12, 64)
    print(
        f"Ảnh NumPy (N, H, W, C)={img_hwc_uint8.shape} -> PyTorch (N, C, H, W)={tuple(img_nchw.shape)} | "
        f"Chuỗi (N, T, d_model)={tuple(seq_batch.shape)}"
    )

    digits = load_digits()
    X_img = (digits.images / 16.0).astype(np.float32)
    y_img = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X_img, y_img, test_size=0.25, stratify=y_img, random_state=SEED)

    lr_img = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr.reshape(-1, 64), y_tr)
    acc_lr_orig = accuracy_score(y_te, lr_img.predict(X_te.reshape(-1, 64)))

    X_tr_t = torch.from_numpy(X_tr).unsqueeze(1)
    X_te_t = torch.from_numpy(X_te).unsqueeze(1)
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64))

    torch.manual_seed(SEED)
    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=64, shuffle=True)
    cnn = TinyDigitCNN(num_classes=10)
    opt = torch.optim.Adam(cnn.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    cnn.train()
    for _ in range(18):
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(cnn(bx), by)
            loss.backward()
            opt.step()
    cnn_time = time.perf_counter() - t0

    cnn.eval()
    with torch.no_grad():
        acc_cnn_orig = accuracy_score(y_te, cnn(X_te_t).argmax(dim=1).numpy())

    X_te_shifted = np.zeros_like(X_te)
    X_te_shifted[:, :, 1:] = X_te[:, :, :-1]
    acc_lr_shift = accuracy_score(y_te, lr_img.predict(X_te_shifted.reshape(-1, 64)))
    with torch.no_grad():
        acc_cnn_shift = accuracy_score(
            y_te, cnn(torch.from_numpy(X_te_shifted).unsqueeze(1)).argmax(dim=1).numpy()
        )

    print(f"LogReg phẳng (N, 64)     | Test gốc={acc_lr_orig:.4f} | Dịch 1px={acc_lr_shift:.4f}")
    print(f"PyTorch CNN (N, 1, 8, 8) | Test gốc={acc_cnn_orig:.4f} | Dịch 1px={acc_cnn_shift:.4f}")
    print(f"Thời gian huấn luyện CNN: {cnn_time:.3f}s")


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    set_seed(SEED)
    compare_tabular_ml_vs_mlp()
    compare_representation_learning()
    compare_image_inductive_bias()


if __name__ == "__main__":
    main()
