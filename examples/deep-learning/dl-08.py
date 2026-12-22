"""DL-08: PyTorch thực dụng - Tensor, Dataset, DataLoader và nn.Module."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "medical_insurance.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/medical_insurance.csv"


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: tensor_bridge_and_device | Tensor PyTorch, cầu nối NumPy và chuyển device ===
def inspect_tensors_and_bridge() -> None:
    """Kiểm tra dtype mặc định, zero-copy với NumPy và chuẩn shape trên device."""
    print("=== 1. Tensor PyTorch, dtype float32/float64 và cầu nối NumPy ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị thực thi: {device}")

    np_arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # NumPy mặc định float64
    t_default = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # PyTorch mặc định float32
    t_shared = torch.from_numpy(np_arr)  # Dùng chung bộ nhớ CPU (float64)
    t_safe = t_shared.clone().float().to(device)  # Tách vùng nhớ và ép float32

    np_arr[0, 0] = 99.0
    print(f"NumPy dtype={np_arr.dtype} | torch.tensor dtype={t_default.dtype} | from_numpy dtype={t_shared.dtype}")
    print(f"Sau khi sửa np_arr[0,0]=99 -> t_shared[0,0]={t_shared[0, 0].item():.1f}, t_safe[0,0]={t_safe[0, 0].item():.1f}")

    # nn.Linear giữ trọng số float32: mảng float64 từ NumPy phải đổi kiểu trước
    layer = nn.Linear(3, 2)
    try:
        layer(t_shared)
    except RuntimeError as exc:
        print(f"Đưa float64 vào nn.Linear: {exc}")
    print(f"Sau .float(): output shape={tuple(layer(t_shared.float()).shape)}")

    # Ba layout chuẩn: bảng (N, d), ảnh (N, C, H, W), chuỗi (N, T, d_model)
    tab = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    img_hwc = torch.zeros((8, 8, 3), dtype=torch.float32)
    img_nchw = img_hwc.permute(2, 0, 1).unsqueeze(0)
    seq = torch.randn(2, 5, 16)
    print(f"Shapes -> Bảng: {tuple(tab.shape)} | Ảnh NCHW: {tuple(img_nchw.shape)} | Chuỗi: {tuple(seq.shape)}")


# === SNIPPET: custom_dataset_dataloader | Viết custom Dataset và chia batch bằng DataLoader ===
class InsuranceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Custom Dataset đóng gói đặc trưng bảng (float32) và nhãn chi phí y tế (float32)."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.X = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(targets, dtype=np.float32)).unsqueeze(1)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def prepare_insurance_dataloaders(batch_size: int = 32) -> tuple[DataLoader, DataLoader, int]:
    """Đọc medical_insurance.csv, tách train/test trước rồi trả về DataLoader."""
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"].to_numpy(dtype=np.float32)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "bmi", "children"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["smoker", "region"]),
        ]
    )
    X_tr_s = prep.fit_transform(X_tr).astype(np.float32)
    X_te_s = prep.transform(X_te).astype(np.float32)

    train_ds = InsuranceDataset(X_tr_s, y_tr)
    test_ds = InsuranceDataset(X_te_s, y_te)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, int(X_tr_s.shape[1])


# === SNIPPET: nn_module_and_state | Đóng gói mô hình bằng nn.Module và đọc state_dict ===
class InsuranceMLP(nn.Module):
    """Mạng MLP dự đoán chi phí điều trị từ đặc trưng đã chuẩn hóa."""

    def __init__(self, in_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        if in_dim <= 0 or hidden_dim <= 0:
            raise ValueError("in_dim và hidden_dim phải dương.")
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def inspect_module_and_batches(train_loader: DataLoader, in_dim: int) -> None:
    """Kiểm tra cấu trúc nn.Module, số tham số, state_dict và các batch từ DataLoader."""
    print("\n=== 2. Custom Dataset, DataLoader và kiến trúc nn.Module ===")
    model = InsuranceMLP(in_dim=in_dim, hidden_dim=32)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for name, p in model.named_parameters():
        print(f"  {name:<14} | shape={str(tuple(p.shape)):<10} | numel={p.numel()}")
    print(f"Tổng số tham số học được: {total_params}")
    print(f"Các khóa trong state_dict: {list(model.state_dict().keys())}")

    batch_sizes = [bx.shape[0] for bx, _ in train_loader]
    first_x, first_y = next(iter(train_loader))
    print(f"Train DataLoader ({len(train_loader.dataset)} mẫu, bs=32) -> {len(batch_sizes)} batch: {batch_sizes}")
    print(f"Batch đầu: X={tuple(first_x.shape)} ({first_x.dtype}), y={tuple(first_y.shape)} ({first_y.dtype})")


# === SNIPPET: training_with_dataloader | Vòng lặp huấn luyện tối giản với DataLoader và nn.Module ===
def train_insurance_demo(train_loader: DataLoader, test_loader: DataLoader, in_dim: int) -> None:
    """Huấn luyện InsuranceMLP bằng DataLoader, MSELoss và AdamW trên CPU."""
    print("\n=== 3. Huấn luyện InsuranceMLP trên medical_insurance.csv ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    model = InsuranceMLP(in_dim=in_dim, hidden_dim=32).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-3)

    def eval_rmse(loader: DataLoader) -> float:
        model.eval()
        sq_err, n_items = 0.0, 0
        with torch.no_grad():
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                preds = model(bx)
                sq_err += float(torch.sum((preds - by) ** 2).item())
                n_items += bx.size(0)
        return float(np.sqrt(sq_err / n_items))

    for epoch in range(1, 31):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        if epoch in (1, 10, 20, 30):
            print(f"Epoch {epoch:02d} | Train RMSE={eval_rmse(train_loader):.4f} | Test RMSE={eval_rmse(test_loader):.4f}")


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    set_seed(SEED)
    inspect_tensors_and_bridge()
    train_loader, test_loader, in_dim = prepare_insurance_dataloaders(batch_size=32)
    inspect_module_and_batches(train_loader, in_dim)
    train_insurance_demo(train_loader, test_loader, in_dim)


if __name__ == "__main__":
    main()
