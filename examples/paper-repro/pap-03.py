"""PAP-03: Tìm implementation chính thức và tái lập ý tưởng cốt lõi bằng PyTorch."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: repo_audit_checklist | Thẩm định độ tin cậy của GitHub implementation chính thức ===
def audit_official_repo(repo_info: dict[str, bool]) -> dict[str, object]:
    """Chấm điểm mức độ sẵn sàng tái lập của mã nguồn đi kèm paper."""
    required_checks = [
        "linked_from_paper_or_org",
        "pinned_dependencies",
        "deterministic_seed_script",
        "clean_train_test_split",
        "pretrained_weights_or_logs",
        "standard_library_modules",
    ]
    passed = [k for k in required_checks if repo_info.get(k, False)]
    failed = [k for k in required_checks if not repo_info.get(k, False)]
    score = len(passed)
    verdict = "READY_TO_REPRODUCE" if score >= 5 else ("PARTIAL_NEEDS_AUDIT" if score >= 3 else "HIGH_RISK_AVOID")
    return {"score": f"{score}/{len(required_checks)}", "verdict": verdict, "missing": failed}


# === SNIPPET: pytorch_core_repro | Tái lập khối Residual Gated Network gọn nhẹ bằng torch.nn chuẩn ===
class PlainMLP(nn.Module):
    """Baseline MLP chuẩn không có LayerNorm hay kết nối tắt Residual."""

    def __init__(self, in_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualGatedBlock(nn.Module):
    """Khối Pre-LN Gated Residual (cốt lõi từ kiến trúc tabular/transformer hiện đại)."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc_value = nn.Linear(dim, dim)
        self.fc_gate = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = self.act(self.fc_value(h)) * torch.sigmoid(self.fc_gate(h))
        return x + self.drop(gated)


class TabularResNetRepro(nn.Module):
    """Tái lập tối giản mạng Residual Gated cho dữ liệu bảng bằng các lớp torch.nn tiêu chuẩn."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, n_blocks: int = 2) -> None:
        super().__init__()
        self.stem = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.Sequential(*[ResidualGatedBlock(hidden_dim, dropout=0.1) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        return self.head(h)


# === SNIPPET: verify_shapes_gradients_seed | Kiểm thử Shape, Gradient Flow và Seed Determinism ===
def verify_pytorch_repro_invariants(in_dim: int) -> dict[str, object]:
    """Kiểm tra bắt buộc trước khi train: shape đầu ra, gradient tầng đầu và tính tái lập theo seed."""
    x_dummy = torch.randn(16, in_dim, generator=torch.Generator().manual_seed(99))
    y_dummy = torch.randint(0, 2, (16, 1), dtype=torch.float32, generator=torch.Generator().manual_seed(99))

    torch.manual_seed(SEED)
    model_a = TabularResNetRepro(in_dim=in_dim, hidden_dim=32, n_blocks=2)
    model_a.train()
    out_train = model_a(x_dummy)
    assert out_train.shape == (16, 1), f"Sai shape: {out_train.shape}"

    loss = nn.BCEWithLogitsLoss()(out_train, y_dummy)
    loss.backward()
    stem_grad_norm = float(model_a.stem.weight.grad.norm().item())
    assert np.isfinite(stem_grad_norm) and stem_grad_norm > 0.0, "Gradient tầng đầu bằng 0 hoặc NaN!"

    # Chuyển eval() tắt Dropout và đặt lại cùng SEED để kiểm chứng trọng số/suy luận tái lập tuyệt đối
    torch.manual_seed(SEED)
    model_ref = TabularResNetRepro(in_dim=in_dim, hidden_dim=32, n_blocks=2)
    model_ref.eval()
    torch.manual_seed(SEED)
    model_b = TabularResNetRepro(in_dim=in_dim, hidden_dim=32, n_blocks=2)
    model_b.eval()
    with torch.no_grad():
        max_diff = float((model_ref(x_dummy) - model_b(x_dummy)).abs().max().item())
    assert max_diff < 1e-6, f"Không tái lập được cùng seed: diff={max_diff}"

    n_params = sum(p.numel() for p in model_a.parameters() if p.requires_grad)
    return {"output_shape": tuple(out_train.shape), "trainable_params": n_params, "stem_grad_norm": round(stem_grad_norm, 5), "seed_max_diff": max_diff}


def train_pytorch_classifier(
    model_cls,
    X_tr_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    X_te_t: torch.Tensor,
    epochs: int = 80,
    seed: int = SEED,
) -> np.ndarray:
    """Huấn luyện mô hình PyTorch nhỏ gọn trên CPU với AdamW và đánh giá tập Test."""
    torch.manual_seed(seed)
    model = model_cls(in_dim=X_tr_t.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(X_tr_t)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_te_t)).squeeze(1).numpy()
    return probs


def make_preprocessor() -> ColumnTransformer:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )


def load_churn() -> tuple[pd.DataFrame, np.ndarray]:
    src = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(src)
    return df.drop(columns=["churn"]), df["churn"].to_numpy(dtype=np.int64)


def to_tensors(prep: ColumnTransformer, X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame):
    X_tr_np = prep.fit_transform(X_tr)
    X_te_np = prep.transform(X_te)
    return (
        X_tr_np,
        X_te_np,
        torch.tensor(X_tr_np, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1),
        torch.tensor(X_te_np, dtype=torch.float32),
    )


# === SNIPPET: repro_vs_sklearn | Tích hợp tiền xử lý chống rò rỉ và đối chiếu với scikit-learn ===
def run_reproduction_benchmark() -> pd.DataFrame:
    """So sánh tái lập PyTorch (PlainMLP vs ResidualGated) với LogisticRegression trên cùng dữ liệu."""
    X, y = load_churn()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_tr_np, X_te_np, X_tr_t, y_tr_t, X_te_t = to_tensors(make_preprocessor(), X_tr, y_tr, X_te)

    lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr_np, y_tr)
    lr_probs = lr.predict_proba(X_te_np)[:, 1]
    mlp_probs = train_pytorch_classifier(PlainMLP, X_tr_t, y_tr_t, X_te_t, epochs=80)
    res_probs = train_pytorch_classifier(TabularResNetRepro, X_tr_t, y_tr_t, X_te_t, epochs=80)

    rows = []
    for name, probs in [
        ("sklearn_LogisticRegression", lr_probs),
        ("PyTorch_PlainMLP", mlp_probs),
        ("PyTorch_ResidualGatedRepro", res_probs),
    ]:
        rows.append(
            {
                "model": name,
                "test_auc": round(float(roc_auc_score(y_te, probs)), 4),
                "test_logloss": round(float(log_loss(y_te, np.clip(probs, 1e-6, 1.0 - 1e-6))), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: robustness_checks | Một split, một seed, một số epoch: kiểm tra lại trước khi tin bản tái lập ===
def test_auc_by_epoch(model_cls, max_epochs: int = 400, every: int = 20, seed: int = SEED) -> dict[int, float]:
    """Huấn luyện một lần tới max_epochs, đo test AUC sau mỗi `every` epoch. Chế độ eval không dùng số ngẫu nhiên,
    nên điểm ở epoch k trùng với một lần huấn luyện riêng dài k epoch."""
    X, y = load_churn()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    _, _, X_tr_t, y_tr_t, X_te_t = to_tensors(make_preprocessor(), X_tr, y_tr, X_te)
    torch.manual_seed(seed)
    model = model_cls(in_dim=X_tr_t.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()
    curve = {}
    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        criterion(model(X_tr_t), y_tr_t).backward()
        opt.step()
        if epoch % every == 0:
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(X_te_t)).squeeze(1).numpy()
            curve[epoch] = round(float(roc_auc_score(y_te, probs)), 4)
    return curve


def seed_spread(model_cls, seeds: range = range(10), epochs: int = 80) -> list[float]:
    """Test AUC trên cùng split khi chỉ đổi seed khởi tạo của PyTorch."""
    X, y = load_churn()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    _, _, X_tr_t, y_tr_t, X_te_t = to_tensors(make_preprocessor(), X_tr, y_tr, X_te)
    return [round(float(roc_auc_score(y_te, train_pytorch_classifier(model_cls, X_tr_t, y_tr_t, X_te_t, epochs, seed=s))), 4)
            for s in seeds]


def cv_compare(epochs: int = 80) -> dict[str, float]:
    """AUC trung bình 5 fold cho LogReg và hai mạng, cùng tiền xử lý fit trong từng fold."""
    X, y = load_churn()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores: dict[str, list[float]] = {"LogReg": [], "PlainMLP": [], "ResidualGated": []}
    for tr, va in skf.split(X, y):
        X_tr_np, X_va_np, X_tr_t, y_tr_t, X_va_t = to_tensors(make_preprocessor(), X.iloc[tr], y[tr], X.iloc[va])
        lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr_np, y[tr])
        scores["LogReg"].append(float(roc_auc_score(y[va], lr.predict_proba(X_va_np)[:, 1])))
        for name, cls in (("PlainMLP", PlainMLP), ("ResidualGated", TabularResNetRepro)):
            probs = train_pytorch_classifier(cls, X_tr_t, y_tr_t, X_va_t, epochs)
            scores[name].append(float(roc_auc_score(y[va], probs)))
    return {k: round(float(np.mean(v)), 4) for k, v in scores.items()}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    print("=== 1. THẨM ĐỊNH REPO CHÍNH THỨC CỦA PAPER ===")
    good_repo = {
        "linked_from_paper_or_org": True,
        "pinned_dependencies": True,
        "deterministic_seed_script": True,
        "clean_train_test_split": True,
        "pretrained_weights_or_logs": True,
        "standard_library_modules": True,
    }
    risky_repo = {
        "linked_from_paper_or_org": False,
        "pinned_dependencies": False,
        "deterministic_seed_script": False,
        "clean_train_test_split": True,
        "pretrained_weights_or_logs": False,
        "standard_library_modules": False,
    }
    print("Official Repo:", audit_official_repo(good_repo))
    print("Risky Repo:   ", audit_official_repo(risky_repo))

    print("\n=== 2. KIỂM TRA BẤT BIẾN SHAPE, GRADIENT VÀ SEED ===")
    print("Verification checks:", verify_pytorch_repro_invariants(in_dim=12))

    print("\n=== 3. ĐỐI CHIẾU TÁI LẬP PYTORCH VS SCIKIT-LEARN TRÊN TELECOM CHURN ===")
    print(run_reproduction_benchmark().to_string(index=False))

    print("\n=== 4. MỘT SPLIT, MỘT SEED, MỘT SỐ EPOCH CÓ ĐỦ KHÔNG? ===")
    for name, cls in (("PlainMLP", PlainMLP), ("ResidualGated", TabularResNetRepro)):
        aucs = seed_spread(cls)
        print(f"10 seed PyTorch, {name}: test AUC từ {min(aucs):.4f} đến {max(aucs):.4f}, trung bình {np.mean(aucs):.4f}")
    cv = cv_compare()
    print("5-fold CV, 80 epoch: " + " | ".join(f"{k} {v:.4f}" for k, v in cv.items()))
    for name, cls in (("PlainMLP", PlainMLP), ("ResidualGated", TabularResNetRepro)):
        curve = test_auc_by_epoch(cls)
        print(f"Test AUC theo epoch, {name}: " + ", ".join(f"{e}: {curve[e]:.4f}" for e in (40, 80, 160, 400)))


if __name__ == "__main__":
    main()
