"""DL-03: Neural Network, Forward Pass và MLP bằng PyTorch."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_circles
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "medical_insurance.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/medical_insurance.csv"


def set_seed(seed: int = SEED) -> None:
    """Cố định seed cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: mlp_forward_shapes | Xây dựng MLP bằng nn.Sequential và theo dõi shape từng tầng ===
class TabularMLP(nn.Module):
    """Mạng MLP 2 lớp ẩn dùng nn.Linear và nn.ReLU trong PyTorch."""

    def __init__(self, in_features: int, hidden_dims: tuple[int, int], out_features: int) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def trace_mlp_shapes() -> None:
    """Theo dõi Tensor shape qua MLP cho dữ liệu bảng, ảnh làm phẳng và chuỗi."""
    print("=== 1. Luồng Forward Pass và Tensor Shape qua MLP ===")
    torch.manual_seed(SEED)

    # 1. Dữ liệu bảng (N, d)
    x_tab = torch.randn(8, 6)
    mlp_tab = TabularMLP(in_features=6, hidden_dims=(32, 16), out_features=2)
    h1_out = mlp_tab.net[1](mlp_tab.net[0](x_tab))
    y_tab = mlp_tab(x_tab)
    print(f"Bảng (N, d)     : {tuple(x_tab.shape)} -> ẩn1 {tuple(h1_out.shape)} -> ra {tuple(y_tab.shape)}")
    print(f"  Linear(6, 32) weight shape={tuple(mlp_tab.net[0].weight.shape)}, bias shape={tuple(mlp_tab.net[0].bias.shape)}")

    # 2. Batch ảnh (N, C, H, W) phải qua nn.Flatten(start_dim=1)
    x_img = torch.randn(4, 1, 28, 28)
    img_mlp = nn.Sequential(nn.Flatten(start_dim=1), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
    y_img = img_mlp(x_img)
    n_img_params = sum(p.numel() for p in img_mlp.parameters())
    print(f"Ảnh (N, C, H, W): {tuple(x_img.shape)} -> Flatten (4, 784) -> ra {tuple(y_img.shape)} ({n_img_params:,} params)")

    # 3. Chuỗi (N, T, d_model): nn.Linear chiếu độc lập trên trục cuối d_model
    x_seq = torch.randn(4, 5, 16)
    ffn = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 16))
    y_seq = ffn(x_seq)
    print(f"Chuỗi (N, T, d) : {tuple(x_seq.shape)} -> Position-wise FFN -> {tuple(y_seq.shape)}")


# === SNIPPET: linear_collapse_and_circles | Chứng minh vai trò phi tuyến trên vòng tròn đồng tâm ===
def verify_linear_collapse_and_circles() -> None:
    """Kiểm chứng mạng tuyến tính nhiều tầng sụp đổ về 1 tầng và so sánh trên dữ liệu cong."""
    print("\n=== 2. Vai trò tính phi tuyến: Sụp đổ tuyến tính & make_circles ===")
    torch.manual_seed(SEED)
    l1 = nn.Linear(4, 8)
    l2 = nn.Linear(8, 2)
    x_probe = torch.randn(5, 4)

    with torch.no_grad():
        out_two = l2(l1(x_probe))
        # Hai tầng affine liên tiếp tương đương W_eq = W2 @ W1, b_eq = W2 @ b1 + b2
        w_eq = l2.weight @ l1.weight
        b_eq = l2.weight @ l1.bias + l2.bias
        out_one = x_probe @ w_eq.T + b_eq
        max_diff = float(torch.max(torch.abs(out_two - out_one)).item())
    print(f"Độ lệch tối đa giữa 2 tầng Linear (không kích hoạt) và 1 tầng tương đương: {max_diff:.2e}")

    X, y = make_circles(n_samples=320, noise=0.08, factor=0.45, random_state=SEED)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64))
    X_te_t = torch.from_numpy(X_te.astype(np.float32))
    y_te_t = torch.from_numpy(y_te.astype(np.int64))

    criterion = nn.CrossEntropyLoss()

    def fit_and_eval(model: nn.Module, epochs: int = 120) -> tuple[float, float]:
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(X_tr_t), y_tr_t)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(X_te_t)
            te_loss = float(criterion(logits, y_te_t).item())
            te_acc = float((logits.argmax(dim=1) == y_te_t).float().mean().item())
        return te_loss, te_acc

    torch.manual_seed(SEED)
    no_act = nn.Sequential(nn.Linear(2, 16), nn.Linear(16, 2))
    loss_no, acc_no = fit_and_eval(no_act)

    torch.manual_seed(SEED)
    with_relu = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
    loss_relu, acc_relu = fit_and_eval(with_relu)

    print(f"MLP không kích hoạt (2->16->2) | Test Loss={loss_no:.4f} | Test Acc={acc_no:.4f}")
    print(f"MLP có ReLU (2->16->2)         | Test Loss={loss_relu:.4f} | Test Acc={acc_relu:.4f}")


# === SNIPPET: insurance_mlp_vs_ridge | Huấn luyện MLP PyTorch cho hồi quy phi tuyến medical_insurance ===
def compare_mlp_vs_ridge_insurance() -> None:
    """So sánh Ridge tuyến tính với PyTorch MLP trên medical_insurance.csv."""
    print("\n=== 3. Dự đoán chi phí y tế (medical_insurance.csv): Ridge vs PyTorch MLP ===")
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

    ridge_pipe = Pipeline([("prep", prep), ("reg", Ridge(alpha=1.0))]).fit(X_tr, y_tr)
    ridge_pred = ridge_pipe.predict(X_te)
    print(
        f"Ridge(alpha=1.0) | Test RMSE={root_mean_squared_error(y_te, ridge_pred):.4f} | "
        f"R^2={r2_score(y_te, ridge_pred):.4f}"
    )

    X_tr_s = prep.fit_transform(X_tr).astype(np.float32)
    X_te_s = prep.transform(X_te).astype(np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr).unsqueeze(1)),
        batch_size=32,
        shuffle=True,
    )

    torch.manual_seed(SEED)
    mlp = TabularMLP(in_features=X_tr_s.shape[1], hidden_dims=(48, 24), out_features=1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=0.015, weight_decay=1e-3)

    mlp.train()
    for _ in range(70):
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(mlp(bx), by)
            loss.backward()
            optimizer.step()

    mlp.eval()
    with torch.no_grad():
        mlp_pred = mlp(torch.from_numpy(X_te_s)).squeeze(1).numpy()
    print(
        f"PyTorch MLP      | Test RMSE={root_mean_squared_error(y_te, mlp_pred):.4f} | "
        f"R^2={r2_score(y_te, mlp_pred):.4f} (params={sum(p.numel() for p in mlp.parameters())})"
    )


def main() -> None:
    set_seed(SEED)
    trace_mlp_shapes()
    verify_linear_collapse_and_circles()
    compare_mlp_vs_ridge_insurance()


if __name__ == "__main__":
    main()
