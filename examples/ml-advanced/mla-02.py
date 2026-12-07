"""MLA-02: Ensemble Learning (Voting, Stacking OOF và Blending) trên telecom_churn.csv."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: prep | Xây dựng Pipeline cơ sở đa dạng họ mô hình trên telecom_churn.csv ===
def load_churn_data(csv_path: Path = DATA_PATH):
    """Đọc telecom_churn.csv và tách Train/Dev và Test phân tầng 80/20."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    return df, X_dev, X_test, y_dev, y_test


def build_base_pipelines() -> list[tuple[str, Pipeline]]:
    """Tạo 3 Pipeline đại diện cho 3 họ mô hình khác nhau: Linear, Bagging và Boosting."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    linear_prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    tree_prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    lr_pipe = Pipeline([("prep", linear_prep), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED))])
    rf_pipe = Pipeline(
        [
            ("prep", tree_prep),
            ("clf", RandomForestClassifier(n_estimators=180, max_depth=8, min_samples_leaf=5, random_state=SEED, n_jobs=1)),
        ]
    )
    lgb_pipe = Pipeline(
        [
            ("prep", tree_prep),
            (
                "clf",
                lgb.LGBMClassifier(
                    n_estimators=120,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=15,
                    random_state=SEED,
                    n_jobs=1,
                    verbose=-1,
                ),
            ),
        ]
    )
    return [("logreg", lr_pipe), ("rf", rf_pipe), ("lgbm", lgb_pipe)]


# === SNIPPET: voting | So sánh Hard Voting và Soft Voting với trọng số ===
def evaluate_prob_predictions(name: str, y_true: pd.Series, probs: np.ndarray) -> dict[str, object]:
    """Đo đồng thời ROC-AUC, PR-AUC, Log-Loss, Accuracy và F1 tại ngưỡng 0.5."""
    preds = (probs >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "logloss": round(float(log_loss(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds)), 4),
        "acc": round(float(accuracy_score(y_true, preds)), 4),
    }


def run_voting_ensembles(X_dev: pd.DataFrame, y_dev: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Huấn luyện Hard Voting, Soft Voting đều và Soft Voting có trọng số."""
    hard_voter = VotingClassifier(estimators=build_base_pipelines(), voting="hard")
    hard_voter.fit(X_dev, y_dev)
    hard_preds = hard_voter.predict(X_test)
    hard_row = {
        "model": "VotingClassifier (hard)",
        "f1": round(float(f1_score(y_test, hard_preds)), 4),
        "acc": round(float(accuracy_score(y_test, hard_preds)), 4),
    }

    soft_equal = VotingClassifier(estimators=build_base_pipelines(), voting="soft")
    soft_equal.fit(X_dev, y_dev)
    soft_weighted = VotingClassifier(estimators=build_base_pipelines(), voting="soft", weights=[1.0, 1.0, 2.0])
    soft_weighted.fit(X_dev, y_dev)

    prob_rows = [
        evaluate_prob_predictions("Voting (soft equal)", y_test, soft_equal.predict_proba(X_test)[:, 1]),
        evaluate_prob_predictions("Voting (soft [1,1,2])", y_test, soft_weighted.predict_proba(X_test)[:, 1]),
    ]
    return hard_row, prob_rows


# === SNIPPET: stacking | StackingClassifier dùng Out-of-Fold tránh leakage ===
def run_stacking_oof(X_dev: pd.DataFrame, y_dev: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict[str, object], dict[str, float]]:
    """Dùng StratifiedKFold tạo đặc trưng OOF sạch cho meta-learner LogisticRegression."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    stacker = StackingClassifier(
        estimators=build_base_pipelines(),
        final_estimator=LogisticRegression(max_iter=1000, C=0.2, random_state=SEED),
        cv=cv,
        stack_method="predict_proba",
        n_jobs=1,
    )
    stacker.fit(X_dev, y_dev)
    probs = stacker.predict_proba(X_test)[:, 1]
    row = evaluate_prob_predictions("StackingClassifier (OOF 5-fold)", y_test, probs)

    base_names = [name for name, _ in stacker.estimators]
    meta_coefs = stacker.final_estimator_.coef_[0]
    weights = {name: round(float(w), 4) for name, w in zip(base_names, meta_coefs)}
    return row, weights


# === SNIPPET: blending | Thực hành Blending trên Validation Holdout tách từ X_dev ===
def run_blending_holdout(X_dev: pd.DataFrame, y_dev: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict[str, object], dict[str, float]]:
    """Huấn luyện base models trên 75% X_dev, fit meta-learner trên 25% Val holdout."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
    )
    fitted_bases = []
    val_meta_cols = []
    test_meta_cols = []

    for name, pipe in build_base_pipelines():
        pipe.fit(X_tr, y_tr)
        fitted_bases.append((name, pipe))
        val_meta_cols.append(pipe.predict_proba(X_val)[:, 1])
        test_meta_cols.append(pipe.predict_proba(X_test)[:, 1])

    Z_val = np.column_stack(val_meta_cols)
    Z_test = np.column_stack(test_meta_cols)

    meta_clf = LogisticRegression(max_iter=1000, C=0.2, random_state=SEED)
    meta_clf.fit(Z_val, y_val)
    blend_probs = meta_clf.predict_proba(Z_test)[:, 1]
    row = evaluate_prob_predictions("Blending (75/25 holdout)", y_test, blend_probs)
    weights = {name: round(float(w), 4) for (name, _), w in zip(fitted_bases, meta_clf.coef_[0])}
    return row, weights


def main() -> None:
    df, X_dev, X_test, y_dev, y_test = load_churn_data()
    print("=== 1. Đánh giá từng mô hình đơn lẻ và tương quan dự đoán trên Test ===")
    print(f"Dataset telecom_churn.csv: {df.shape} | Dev={len(X_dev)}, Test={len(X_test)}")

    single_rows: list[dict[str, object]] = []
    test_prob_map: dict[str, np.ndarray] = {}
    for name, pipe in build_base_pipelines():
        pipe.fit(X_dev, y_dev)
        p_te = pipe.predict_proba(X_test)[:, 1]
        test_prob_map[name] = p_te
        single_rows.append(evaluate_prob_predictions(f"Single: {name}", y_test, p_te))

    corr_df = pd.DataFrame(test_prob_map).corr().round(4)
    print("\nTương quan xác suất dự đoán giữa 3 họ mô hình:")
    print(corr_df.to_string())

    print("\n=== 2. Voting, Stacking (OOF) và Blending (Holdout) ===")
    hard_row, soft_rows = run_voting_ensembles(X_dev, y_dev, X_test, y_test)
    stack_row, stack_weights = run_stacking_oof(X_dev, y_dev, X_test, y_test)
    blend_row, blend_weights = run_blending_holdout(X_dev, y_dev, X_test, y_test)

    summary_df = pd.DataFrame([*single_rows, *soft_rows, stack_row, blend_row])
    print(summary_df.to_string(index=False))
    print(f"Hard Voting -> F1 = {hard_row['f1']}, Accuracy = {hard_row['acc']}")
    print("Trọng số meta-learner Stacking (OOF):", stack_weights)
    print("Trọng số meta-learner Blending (Holdout):", blend_weights)

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.barh(summary_df["model"], summary_df["roc_auc"], color="#2563eb")
    ax.set_xlim(0.75, 0.95)
    ax.set_xlabel("Test ROC-AUC")
    ax.set_title("Single Models vs Voting, Stacking OOF và Blending")
    plt.close(fig)


if __name__ == "__main__":
    main()
