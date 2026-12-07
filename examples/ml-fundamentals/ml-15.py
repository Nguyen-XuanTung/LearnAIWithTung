"""ML-15: Support Vector Machine (LinearSVC & SVC RBF) thực dụng với StandardScaler."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: scaling_cancer | Chứng minh StandardScaler bắt buộc cho SVM trên load_breast_cancer ===
def benchmark_cancer_svm() -> tuple[pd.DataFrame, tuple]:
    """So sánh SVC(kernel='rbf') có/không StandardScaler và LinearSVC trên load_breast_cancer."""
    data = load_breast_cancer(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.20, stratify=data.target, random_state=SEED
    )

    models = {
        "SVC(rbf) WITHOUT Scaler": SVC(kernel="rbf", C=1.0, random_state=SEED),
        "Scaler + LinearSVC(C=1.0)": Pipeline(
            [("sc", StandardScaler()), ("svm", LinearSVC(C=1.0, max_iter=5000, random_state=SEED))]
        ),
        "Scaler + SVC(rbf, C=1.0)": Pipeline(
            [("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, random_state=SEED))]
        ),
    }

    rows = []
    for name, est in models.items():
        est.fit(X_tr, y_tr)
        pred = est.predict(X_te)
        scores = est.decision_function(X_te)
        svm_obj = est.named_steps["svm"] if isinstance(est, Pipeline) else est
        n_sv = int(np.sum(svm_obj.n_support_)) if hasattr(svm_obj, "n_support_") else None
        rows.append(
            {
                "model": name,
                "test_acc": round(float(accuracy_score(y_te, pred)), 4),
                "test_f1": round(float(f1_score(y_te, pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, scores)), 4),
                "n_support": n_sv if n_sv is not None else -1,
            }
        )
    return pd.DataFrame(rows), (X_tr, X_te, y_tr, y_te)


# === SNIPPET: c_gamma_cv | Khảo sát C và gamma trên load_breast_cancer, theo dõi tỷ lệ Support Vector ===
def sweep_c_and_gamma(X_tr: pd.DataFrame, y_tr: pd.Series, X_te: pd.DataFrame, y_te: pd.Series) -> pd.DataFrame:
    """Theo dõi CV ROC-AUC, Test Accuracy và tỷ lệ Support Vector để phát hiện overfitting khi gamma lớn."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    configs = [
        (0.1, "scale"),
        (1.0, "scale"),
        (10.0, "scale"),
        (1.0, 0.005),
        (1.0, 0.05),
        (1.0, 0.5),
        (10.0, 5.0),
    ]
    rows = []
    for c_val, gamma_val in configs:
        pipe = Pipeline(
            [("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=c_val, gamma=gamma_val, random_state=SEED))]
        )
        cv_auc = float(cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean())
        pipe.fit(X_tr, y_tr)
        svm_obj = pipe.named_steps["svm"]
        sv_ratio = float(np.sum(svm_obj.n_support_)) / float(len(X_tr))
        rows.append(
            {
                "C": c_val,
                "gamma": str(gamma_val),
                "cv_roc_auc": round(cv_auc, 4),
                "train_acc": round(float(accuracy_score(y_tr, pipe.predict(X_tr))), 4),
                "test_acc": round(float(accuracy_score(y_te, pipe.predict(X_te))), 4),
                "sv_ratio": round(sv_ratio, 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: churn_svm | So sánh LinearSVC và SVC(kernel='rbf') trên telecom_churn.csv ===
def benchmark_churn_svm(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Xây dựng Pipeline StandardScaler + OneHotEncoder + SVM trên dữ liệu telecom_churn.csv."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    def make_svm_pipe(estimator) -> Pipeline:
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        return Pipeline([("prep", prep), ("svm", estimator)])

    candidates = {
        "LinearSVC(C=1.0)": LinearSVC(C=1.0, max_iter=5000, random_state=SEED),
        "SVC(rbf, C=1.0, gamma='scale')": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=SEED),
        "SVC(rbf, C=5.0, gamma=0.1)": SVC(kernel="rbf", C=5.0, gamma=0.1, probability=True, random_state=SEED),
    }
    rows = []
    for name, est in candidates.items():
        pipe = make_svm_pipe(est).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        score = (
            pipe.predict_proba(X_te)[:, 1]
            if hasattr(pipe.named_steps["svm"], "predict_proba") and getattr(pipe.named_steps["svm"], "probability", False)
            else pipe.decision_function(X_te)
        )
        svm_obj = pipe.named_steps["svm"]
        n_sv = int(np.sum(svm_obj.n_support_)) if hasattr(svm_obj, "n_support_") else -1
        rows.append(
            {
                "model": name,
                "test_acc": round(float(accuracy_score(y_te, pred)), 4),
                "test_f1": round(float(f1_score(y_te, pred)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_te, score)), 4),
                "n_support": n_sv,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    print("=== 1. Chứng minh StandardScaler bắt buộc cho SVC trên load_breast_cancer ===")
    cancer_df, (X_tr, X_te, y_tr, y_te) = benchmark_cancer_svm()
    print(cancer_df.to_string(index=False))

    print("\n=== 2. Ảnh hưởng của C và gamma lên ROC-AUC và tỷ lệ Support Vector ===")
    grid_df = sweep_c_and_gamma(X_tr, y_tr, X_te, y_te)
    print(grid_df.to_string(index=False))

    print("\n=== 3. So sánh LinearSVC vs SVC(kernel='rbf') trên telecom_churn.csv ===")
    churn_df = benchmark_churn_svm()
    print(churn_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels = [f"C={r['C']}, g={r['gamma']}" for _, r in grid_df.iterrows()]
    ax.plot(labels, grid_df["test_acc"], marker="o", label="Test Accuracy")
    ax.plot(labels, grid_df["sv_ratio"], marker="s", label="Support Vector Ratio")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    plt.close(fig)


if __name__ == "__main__":
    main()
