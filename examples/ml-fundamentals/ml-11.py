"""ML-11: Random Forest, Bagging, Extra Trees và đánh giá OOB Score trên dữ liệu viễn thông."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: prep | Đọc telecom_churn.csv và tạo Pipeline tiền xử lý dùng chung ===
def load_and_split_churn(csv_path: Path = DATA_PATH):
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    return df, X_train, X_test, y_train, y_test


def build_ensemble_pipeline(estimator) -> Pipeline:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    return Pipeline([("prep", prep), ("model", estimator)])


# === SNIPPET: ensemble_compare | So sánh DecisionTree, Bagging, RandomForest và ExtraTrees kèm OOB ===
def compare_tree_ensembles(X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, Pipeline]:
    """Đánh giá đồng bộ 1 cây đơn lẻ với 3 phương pháp Bagging/RF/ExtraTrees trên telecom_churn.csv."""
    candidates = {
        "Single DecisionTree": DecisionTreeClassifier(random_state=SEED),
        "BaggingClassifier(200)": BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=SEED),
            n_estimators=200,
            oob_score=True,
            random_state=SEED,
        ),
        "RandomForest(200, default)": RandomForestClassifier(
            n_estimators=200, oob_score=True, random_state=SEED
        ),
        "RandomForest(200, depth=8)": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=4, oob_score=True, random_state=SEED
        ),
        "ExtraTrees(200, bootstrap)": ExtraTreesClassifier(
            n_estimators=200, bootstrap=True, oob_score=True, random_state=SEED
        ),
    }

    rows = []
    rf_best: Pipeline | None = None
    for name, est in candidates.items():
        pipe = build_ensemble_pipeline(est).fit(X_train, y_train)
        if name == "RandomForest(200, depth=8)":
            rf_best = pipe
        model = pipe.named_steps["model"]
        oob = getattr(model, "oob_score_", None)
        pred_tr = pipe.predict(X_train)
        pred_te = pipe.predict(X_test)
        prob_te = pipe.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "train_acc": round(float(accuracy_score(y_train, pred_tr)), 4),
                "oob_acc": round(float(oob), 4) if oob is not None else float("nan"),
                "test_acc": round(float(accuracy_score(y_test, pred_te)), 4),
                "test_f1": round(float(f1_score(y_test, pred_te)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, prob_te)), 4),
            }
        )
    assert rf_best is not None
    return pd.DataFrame(rows), rf_best


# === SNIPPET: n_trees_importance | Khảo sát OOB Score theo số cây và Permutation Importance ===
def inspect_ntrees_and_importance(rf_pipe: Pipeline, X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kiểm chứng tăng n_estimators giúp ổn định OOB Score và đối chiếu MDI vs Permutation Importance."""
    oob_rows = []
    for n_est in (15, 30, 60, 120, 200, 300):
        pipe = build_ensemble_pipeline(
            RandomForestClassifier(
                n_estimators=n_est, max_depth=8, min_samples_leaf=4, oob_score=True, random_state=SEED
            )
        ).fit(X_train, y_train)
        oob_rows.append(
            {
                "n_estimators": n_est,
                "oob_acc": round(float(pipe.named_steps["model"].oob_score_), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])), 4),
            }
        )

    fnames = list(rf_pipe.named_steps["prep"].get_feature_names_out())
    mdi = rf_pipe.named_steps["model"].feature_importances_
    perm = permutation_importance(
        rf_pipe, X_test, y_test, n_repeats=10, scoring="roc_auc", random_state=SEED
    )
    # Lưu ý permutation_importance chạy trên pipeline nhận X_test 7 cột gốc
    raw_perm_df = pd.DataFrame(
        {
            "raw_feature": list(X_test.columns),
            "perm_auc_drop": np.round(perm.importances_mean, 4),
        }
    ).sort_values("perm_auc_drop", ascending=False)

    mdi_df = pd.DataFrame({"encoded_feature": fnames, "mdi_importance": np.round(mdi, 4)}).sort_values(
        "mdi_importance", ascending=False
    )
    print("\nTop 5 đặc trưng theo MDI (trong Pipeline đã OneHot):")
    print(mdi_df.head(5).to_string(index=False))
    return pd.DataFrame(oob_rows), raw_perm_df


def main() -> None:
    df, X_train, X_test, y_train, y_test = load_and_split_churn()
    print("=== 1. So sánh Cây đơn lẻ vs Bagging, Random Forest và Extra Trees ===")
    cmp_df, rf_best = compare_tree_ensembles(X_train, y_train, X_test, y_test)
    print(cmp_df.to_string(index=False))

    oob_df, perm_df = inspect_ntrees_and_importance(rf_best, X_train, y_train, X_test, y_test)
    print("\n=== 2. OOB Score ổn định khi tăng số cây n_estimators ===")
    print(oob_df.to_string(index=False))

    print("\n=== 3. Permutation Importance trên tập Test (đo độ tụt ROC-AUC) ===")
    print(perm_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(oob_df["n_estimators"], oob_df["oob_acc"], marker="o", label="OOB Accuracy")
    ax.plot(oob_df["n_estimators"], oob_df["test_roc_auc"], marker="s", label="Test ROC-AUC")
    ax.set_xlabel("Số cây (n_estimators)")
    ax.set_ylabel("Điểm số")
    ax.legend()
    plt.close(fig)


if __name__ == "__main__":
    main()
