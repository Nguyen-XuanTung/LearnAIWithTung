"""KAG-01: Quy trình Kaggle chuẩn - Đọc đề, Metric, Baseline và CV/OOF hợp lệ."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: competition_brief_and_split | Đọc đề, kiểm tra phân phối và tách Dev/Test chuẩn cuộc thi ===
def load_competition_split(csv_path: Path = DATA_PATH):
    """Đọc dữ liệu và tách Dev (có nhãn để CV) và Test (giả lập tập chấm điểm ẩn nhãn)."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    return df, X_dev.reset_index(drop=True), X_test.reset_index(drop=True), y_dev, y_test


def build_model_pipeline(estimator) -> Pipeline:
    """Đóng gói tiền xử lý bên trong Pipeline để mọi fold CV chỉ fit trên tập train fold."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )
    return Pipeline(steps=[("prep", prep), ("model", estimator)])


# === SNIPPET: oof_cv_pipeline | Chạy StratifiedKFold thu vector OOF và trung bình dự đoán Test ===
def run_stratified_oof(
    estimator_factory,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    X_test: pd.DataFrame,
    n_splits: int = 5,
) -> dict[str, object]:
    """Chạy K-fold StratifiedKFold, lưu OOF đầy đủ trên Dev và trung bình dự đoán Test qua K fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_probs = np.zeros(len(X_dev), dtype=np.float64)
    test_probs = np.zeros(len(X_test), dtype=np.float64)
    fold_aucs: list[float] = []

    for train_idx, val_idx in skf.split(X_dev, y_dev):
        pipe = build_model_pipeline(estimator_factory())
        pipe.fit(X_dev.iloc[train_idx], y_dev[train_idx])

        val_prob = pipe.predict_proba(X_dev.iloc[val_idx])[:, 1]
        oof_probs[val_idx] = val_prob
        fold_aucs.append(float(roc_auc_score(y_dev[val_idx], val_prob)))
        test_probs += pipe.predict_proba(X_test)[:, 1] / n_splits

    return {
        "oof_probs": oof_probs,
        "test_probs": test_probs,
        "oof_auc": float(roc_auc_score(y_dev, oof_probs)),
        "oof_logloss": float(log_loss(y_dev, oof_probs)),
        "oof_acc_05": float(accuracy_score(y_dev, (oof_probs >= 0.5).astype(int))),
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs)),
    }


# === SNIPPET: metric_alignment | Minh họa chọn đúng Metric (ROC-AUC vs LogLoss vs Accuracy) ===
def demonstrate_metric_alignment(y_true: np.ndarray, oof_probs: np.ndarray) -> pd.DataFrame:
    """So sánh tác động của cắt ngưỡng cứng vs xác suất liên tục lên ROC-AUC và LogLoss."""
    hard_pred = (oof_probs >= 0.5).astype(float)
    clipped_hard = np.clip(hard_pred, 1e-6, 1.0 - 1e-6)
    all_zero = np.full_like(oof_probs, fill_value=float(np.mean(y_true)))

    rows = [
        {
            "prediction_type": "Prior constant (mean y)",
            "roc_auc": round(float(roc_auc_score(y_true, all_zero)), 4),
            "log_loss": round(float(log_loss(y_true, all_zero)), 4),
            "acc_05": round(float(accuracy_score(y_true, (all_zero >= 0.5).astype(int))), 4),
        },
        {
            "prediction_type": "Hard binary 0/1 (sai format AUC)",
            "roc_auc": round(float(roc_auc_score(y_true, hard_pred)), 4),
            "log_loss": round(float(log_loss(y_true, clipped_hard)), 4),
            "acc_05": round(float(accuracy_score(y_true, hard_pred.astype(int))), 4),
        },
        {
            "prediction_type": "Continuous predict_proba (chuan)",
            "roc_auc": round(float(roc_auc_score(y_true, oof_probs)), 4),
            "log_loss": round(float(log_loss(y_true, oof_probs)), 4),
            "acc_05": round(float(accuracy_score(y_true, (oof_probs >= 0.5).astype(int))), 4),
        },
    ]
    return pd.DataFrame(rows)


# === SNIPPET: group_cv_leakage_check | Chứng minh bẫy StratifiedKFold khi dữ liệu có Group lặp ===
def demonstrate_group_cv_trap(X_dev: pd.DataFrame, y_dev: np.ndarray) -> dict[str, float]:
    """Khi mỗi khách hàng có nhiều giao dịch giống nhau, StratifiedKFold rò rỉ nhóm so với GroupKFold."""
    rng = np.random.default_rng(SEED)
    n_groups = 160
    X_small = X_dev.iloc[:n_groups].copy().reset_index(drop=True)
    y_small = y_dev[:n_groups].copy()

    # Giả lập mỗi khách hàng (group_id) có 3 bản ghi gần như trùng khớp trong nhật ký
    repeated_frames = []
    repeated_y = []
    repeated_groups = []
    for rep in range(3):
        copy_df = X_small.copy()
        copy_df["monthly_fee"] = copy_df["monthly_fee"] + rng.normal(0.0, 1.5, size=n_groups)
        repeated_frames.append(copy_df)
        repeated_y.append(y_small)
        repeated_groups.append(np.arange(n_groups))

    X_grp = pd.concat(repeated_frames, ignore_index=True)
    y_grp = np.concatenate(repeated_y)
    groups = np.concatenate(repeated_groups)

    def make_lgb():
        return lgb.LGBMClassifier(
            n_estimators=70, learning_rate=0.06, max_depth=4, num_leaves=15, random_state=SEED, n_jobs=2, verbose=-1
        )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_skf = np.zeros(len(X_grp), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X_grp, y_grp):
        m = build_model_pipeline(make_lgb()).fit(X_grp.iloc[tr_idx], y_grp[tr_idx])
        oof_skf[va_idx] = m.predict_proba(X_grp.iloc[va_idx])[:, 1]

    gkf = GroupKFold(n_splits=5)
    oof_gkf = np.zeros(len(X_grp), dtype=np.float64)
    for tr_idx, va_idx in gkf.split(X_grp, y_grp, groups=groups):
        m = build_model_pipeline(make_lgb()).fit(X_grp.iloc[tr_idx], y_grp[tr_idx])
        oof_gkf[va_idx] = m.predict_proba(X_grp.iloc[va_idx])[:, 1]

    return {
        "stratified_leaky_auc": round(float(roc_auc_score(y_grp, oof_skf)), 4),
        "group_honest_auc": round(float(roc_auc_score(y_grp, oof_gkf)), 4),
    }


def main() -> None:
    df, X_dev, X_test, y_dev, y_test = load_competition_split()
    print("=== 1. ĐỌC ĐỀ VÀ KIỂM TRA CẤU TRÚC DỮ LIỆU ===")
    print(f"Dataset shape: {df.shape} | Nulls: {df.isna().sum()[df.isna().sum() > 0].to_dict()}")
    print(f"Dev shape: {X_dev.shape}, churn_rate={y_dev.mean():.4f} | Test shape: {X_test.shape}, churn_rate={y_test.mean():.4f}")

    factories = {
        "Dummy(prior)": lambda: DummyClassifier(strategy="prior"),
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
        "LightGBM": lambda: lgb.LGBMClassifier(
            n_estimators=80, learning_rate=0.05, max_depth=4, num_leaves=15,
            min_child_samples=20, random_state=SEED, n_jobs=2, verbose=-1
        ),
    }

    print("\n=== 2. THANG BASELINE VỚI 5-FOLD STRATIFIED OOF CV ===")
    results = {}
    for name, factory in factories.items():
        res = run_stratified_oof(factory, X_dev, y_dev, X_test, n_splits=5)
        results[name] = res
        test_auc = float(roc_auc_score(y_test, res["test_probs"]))
        print(
            f"{name:20s} | OOF AUC={res['oof_auc']:.4f} (fold {res['fold_auc_mean']:.4f}+-{res['fold_auc_std']:.4f}) | "
            f"OOF LogLoss={res['oof_logloss']:.4f} | Test Avg AUC={test_auc:.4f}"
        )

    best_oof = results["LightGBM"]["oof_probs"]
    best_test = results["LightGBM"]["test_probs"]
    assert best_oof.shape == (len(X_dev),) and not np.isnan(best_oof).any()
    assert best_test.shape == (len(X_test),) and np.all((best_test >= 0.0) & (best_test <= 1.0))

    print("\n=== 3. TẦM QUAN TRỌNG CỦA ĐÚNG METRIC (HARD 0/1 VS PROBA) ===")
    metric_df = demonstrate_metric_alignment(y_dev, best_oof)
    print(metric_df.to_string(index=False))

    print("\n=== 4. ĐỐI CHỨNG GROUP LEAKAGE (STRATIFIED VS GROUPKFOLD) ===")
    grp_res = demonstrate_group_cv_trap(X_dev, y_dev)
    print(
        f"StratifiedKFold (rò rỉ nhóm): AUC={grp_res['stratified_leaky_auc']:.4f} | "
        f"GroupKFold (trung thực): AUC={grp_res['group_honest_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
