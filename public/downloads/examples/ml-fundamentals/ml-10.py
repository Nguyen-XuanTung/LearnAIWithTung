"""ML-10: Cây quyết định (DecisionTreeClassifier), kiểm soát độ sâu, ccp_alpha và đọc luật quyết định."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: prep | Đọc telecom_churn.csv, tiền xử lý không cần StandardScaler và kiểm chứng bất biến thang đo ===
def load_and_split_churn(csv_path: Path = DATA_PATH):
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    return df, X_train, X_test, y_train, y_test


def build_tree_pipeline(tree_estimator: DecisionTreeClassifier) -> Pipeline:
    """Tiền xử lý cho cây: chỉ điền missing và OneHot, không cần StandardScaler."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    return Pipeline([("prep", prep), ("model", tree_estimator)])


# === SNIPPET: overfit_control | So sánh cây mọc tự do (overfit) và tiền cắt tỉa max_depth, min_samples_leaf ===
def compare_pre_pruning(X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, Pipeline]:
    """Đo độ sâu, số lá, Train/Test Accuracy và ROC-AUC giữa các mức ràng buộc cây."""
    configs = {
        "Unconstrained (depth=None)": DecisionTreeClassifier(random_state=SEED),
        "max_depth=3": DecisionTreeClassifier(max_depth=3, random_state=SEED),
        "max_depth=4, min_leaf=10": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=SEED),
        "max_depth=6, min_leaf=10": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=SEED),
        "Entropy, depth=4, leaf=10": DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=10, random_state=SEED),
    }

    rows = []
    compact_pipe: Pipeline | None = None
    for name, est in configs.items():
        pipe = build_tree_pipeline(est).fit(X_train, y_train)
        if name == "max_depth=4, min_leaf=10":
            compact_pipe = pipe
        tree_obj = pipe.named_steps["model"]
        pred_tr = pipe.predict(X_train)
        pred_te = pipe.predict(X_test)
        prob_te = pipe.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "config": name,
                "depth": int(tree_obj.get_depth()),
                "n_leaves": int(tree_obj.get_n_leaves()),
                "train_acc": round(float(accuracy_score(y_train, pred_tr)), 4),
                "test_acc": round(float(accuracy_score(y_test, pred_te)), 4),
                "test_f1": round(float(f1_score(y_test, pred_te)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, prob_te)), 4),
            }
        )
    assert compact_pipe is not None
    return pd.DataFrame(rows), compact_pipe


# === SNIPPET: ccp_pruning | Hậu cắt tỉa Cost-Complexity Pruning (ccp_alpha) qua 5-fold CV ===
def run_cost_complexity_pruning(X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, dict[str, object]]:
    """Quét dãy ccp_alpha bằng cost_complexity_pruning_path và chọn alpha tối ưu qua StratifiedKFold."""
    base_pipe = build_tree_pipeline(DecisionTreeClassifier(random_state=SEED))
    X_tr_proc = base_pipe.named_steps["prep"].fit_transform(X_train, y_train)
    path = DecisionTreeClassifier(random_state=SEED).cost_complexity_pruning_path(X_tr_proc, y_train)
    alphas = np.unique(path.ccp_alphas)
    # Lấy khoảng 12 mốc đại diện (bỏ giá trị cuối cùng tạo cây chỉ còn 1 gốc)
    candidates = alphas[:-1]
    if len(candidates) > 12:
        idx = np.linspace(0, len(candidates) - 1, 12, dtype=int)
        candidates = candidates[idx]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for alpha in candidates:
        pipe = build_tree_pipeline(DecisionTreeClassifier(ccp_alpha=float(alpha), random_state=SEED))
        cv_auc = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean())
        pipe.fit(X_train, y_train)
        rows.append(
            {
                "ccp_alpha": round(float(alpha), 5),
                "n_leaves": int(pipe.named_steps["model"].get_n_leaves()),
                "cv_roc_auc": round(cv_auc, 4),
                "test_acc": round(float(accuracy_score(y_test, pipe.predict(X_test))), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])), 4),
            }
        )

    prune_df = pd.DataFrame(rows)
    best_row = prune_df.loc[prune_df["cv_roc_auc"].idxmax()]
    return prune_df, {
        "best_ccp_alpha": float(best_row["ccp_alpha"]),
        "n_leaves": int(best_row["n_leaves"]),
        "cv_roc_auc": float(best_row["cv_roc_auc"]),
        "test_acc": float(best_row["test_acc"]),
        "test_roc_auc": float(best_row["test_roc_auc"]),
    }


# === SNIPPET: rules_plot | Xuất luật quyết định bằng export_text, plot_tree và kiểm tra bất biến thang đo ===
def inspect_rules_and_scale_invariance(compact_pipe: Pipeline, X_train, y_train, X_test) -> None:
    """In luật cây quyết định, top feature importances và chứng minh nhân cột với 1000 không đổi dự đoán."""
    fnames = list(compact_pipe.named_steps["prep"].get_feature_names_out())
    tree_model = compact_pipe.named_steps["model"]

    print("\n=== 4. Luật quyết định từ cây (max_depth=4, hiển thị 3 tầng đầu) ===")
    print(export_text(tree_model, feature_names=fnames, max_depth=3))

    imp_df = pd.DataFrame(
        {"feature": fnames, "importance": np.round(tree_model.feature_importances_, 4)}
    ).sort_values("importance", ascending=False)
    print("Top 5 đặc trưng quan trọng nhất (MDI):")
    print(imp_df.head(5).to_string(index=False))

    # Chứng minh cây bất biến với phép co giãn đơn vị đo
    X_tr_scaled_col = X_train.copy()
    X_te_scaled_col = X_test.copy()
    X_tr_scaled_col["monthly_fee"] = X_tr_scaled_col["monthly_fee"] * 1000.0
    X_te_scaled_col["monthly_fee"] = X_te_scaled_col["monthly_fee"] * 1000.0
    pipe_scaled = build_tree_pipeline(DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=SEED)).fit(
        X_tr_scaled_col, y_train
    )
    same_preds = bool(np.array_equal(compact_pipe.predict(X_test), pipe_scaled.predict(X_te_scaled_col)))
    print(f"\nKiểm tra bất biến thang đo (monthly_fee * 1000): dự đoán giống hệt 100% -> {same_preds}")

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_tree(tree_model, feature_names=fnames, class_names=["Stay", "Churn"], filled=True, max_depth=2, ax=ax, fontsize=8)
    plt.close(fig)


def main() -> None:
    df, X_train, X_test, y_train, y_test = load_and_split_churn()
    print("=== 1. Tổng quan telecom_churn.csv ===")
    print(f"Shape: {df.shape} | Train: {X_train.shape} | Test: {X_test.shape}")

    print("\n=== 2. Tiền cắt tỉa: Cây tự do (overfit) vs max_depth & min_samples_leaf ===")
    pre_df, compact_pipe = compare_pre_pruning(X_train, y_train, X_test, y_test)
    print(pre_df.to_string(index=False))

    print("\n=== 3. Hậu cắt tỉa Cost-Complexity Pruning (ccp_alpha) qua 5-fold CV ===")
    prune_df, best_prune = run_cost_complexity_pruning(X_train, y_train, X_test, y_test)
    print(prune_df.to_string(index=False))
    print(
        f"Chọn ccp_alpha = {best_prune['best_ccp_alpha']:.5f} (còn {best_prune['n_leaves']} lá): "
        f"CV ROC-AUC = {best_prune['cv_roc_auc']:.4f} | Test Acc = {best_prune['test_acc']:.4f}, "
        f"Test ROC-AUC = {best_prune['test_roc_auc']:.4f}"
    )

    inspect_rules_and_scale_invariance(compact_pipe, X_train, y_train, X_test)


if __name__ == "__main__":
    main()
