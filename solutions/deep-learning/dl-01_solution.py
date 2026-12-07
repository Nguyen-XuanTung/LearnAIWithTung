"""Lời giải tham khảo DL-01 (4 dạng bài tập): Khi nào dùng Deep Learning thay cho Machine Learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def analyze_tabular_dl_snippet() -> dict[str, object]:
    """Dạng A (Đọc code): Phân tích pipeline bảng + PyTorch MLP."""
    return {
        "leakage_safe": True,
        "tensor_dtype": "torch.float32",
        "loss_expects_logits": True,
        "linear_weight_shape": "(16, 10)",
    }


def standardize_to_pytorch_tensor(arr: np.ndarray, mode: str) -> tuple[torch.Tensor, tuple[int, ...], str]:
    """Dạng B (Chỉnh sửa code): Chuẩn hóa mảng NumPy sang PyTorch Tensor float32 đúng trục."""
    raw = np.asarray(arr)
    if mode == "tabular":
        if raw.ndim != 2 or min(raw.shape) < 1:
            raise ValueError("Chế độ 'tabular' yêu cầu mảng 2 chiều (N, d) khác rỗng.")
        t = torch.from_numpy(raw.astype(np.float32)).clone()
    elif mode == "image":
        if raw.ndim != 4 or min(raw.shape) < 1 or raw.shape[3] not in (1, 3):
            raise ValueError("Chế độ 'image' yêu cầu mảng 4 chiều (N, H, W, C) với C in {1, 3}.")
        t = torch.from_numpy(raw).permute(0, 3, 1, 2).contiguous().float()
        if np.issubdtype(raw.dtype, np.integer):
            t = t / 255.0
    elif mode == "sequence":
        if raw.ndim != 3 or min(raw.shape) < 1:
            raise ValueError("Chế độ 'sequence' yêu cầu mảng 3 chiều (N, T, d_model) khác rỗng.")
        t = torch.from_numpy(raw.astype(np.float32)).clone()
    else:
        raise ValueError("mode phải là 'tabular', 'image' hoặc 'sequence'.")
    return t, tuple(int(d) for d in t.shape), str(t.dtype)


def fixed_churn_mlp_pipeline(df: pd.DataFrame) -> dict[str, object]:
    """Dạng C (Debug): Sửa 3 lỗi data leakage, dtype float64 và Double Sigmoid."""
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    X_tr_t = torch.from_numpy(prep.fit_transform(X_tr).astype(np.float32))
    X_te_t = torch.from_numpy(prep.transform(X_te).astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1)

    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(X_tr_t.shape[1], 16), nn.ReLU(), nn.Linear(16, 1))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-3)

    model.train()
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(X_tr_t), y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_te_t)).squeeze(1).numpy()
    return {
        "logits_shape": (X_te_t.shape[0], 1),
        "test_acc": round(float(accuracy_score(y_te, (probs >= 0.5).astype(int))), 4),
        "test_auc": round(float(roc_auc_score(y_te, probs)), 4),
    }


def compare_churn_ml_vs_mlp(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Dạng D (So sánh): Đối chiếu LogisticRegression, HistGBDT và PyTorch MLP trên cùng split."""
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )

    res: dict[str, dict[str, float]] = {}
    for name, est in [
        ("LogReg", LogisticRegression(max_iter=1000, random_state=42)),
        ("HistGBDT", HistGradientBoostingClassifier(max_depth=4, max_iter=80, random_state=42)),
    ]:
        pipe = Pipeline([("prep", prep), ("clf", est)]).fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_te)[:, 1]
        res[name] = {
            "acc": round(float(accuracy_score(y_te, (prob >= 0.5).astype(int))), 4),
            "auc": round(float(roc_auc_score(y_te, prob)), 4),
        }

    X_tr_t = torch.from_numpy(prep.fit_transform(X_tr).astype(np.float32))
    X_te_t = torch.from_numpy(prep.transform(X_te).astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1)

    torch.manual_seed(42)
    mlp = nn.Sequential(nn.Linear(X_tr_t.shape[1], 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(mlp.parameters(), lr=0.01, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    mlp.train()
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        loss_fn(mlp(X_tr_t), y_tr_t).backward()
        opt.step()

    mlp.eval()
    with torch.no_grad():
        mlp_prob = torch.sigmoid(mlp(X_te_t)).squeeze(1).numpy()
    res["PyTorchMLP"] = {
        "acc": round(float(accuracy_score(y_te, (mlp_prob >= 0.5).astype(int))), 4),
        "auc": round(float(roc_auc_score(y_te, mlp_prob)), 4),
    }
    return res


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_tabular_dl_snippet())
    _, img_shape, img_dtype = standardize_to_pytorch_tensor(np.full((2, 4, 4, 3), 255, dtype=np.uint8), "image")
    _, seq_shape, seq_dtype = standardize_to_pytorch_tensor(np.ones((2, 5, 8), dtype=np.float64), "sequence")
    print("EX2:", {"image_shape": img_shape, "image_dtype": img_dtype, "seq_shape": seq_shape, "seq_dtype": seq_dtype})
    print("EX3:", fixed_churn_mlp_pipeline(df_churn))
    print("EX4:", compare_churn_ml_vs_mlp(df_churn))
