"""ML-13: Gradient Boosting (Regressor & Classifier), learning_rate, n_estimators, max_depth và mất mát chống ngoại lai."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "medical_insurance.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/medical_insurance.csv"


# === SNIPPET: gbr_pipe | GradientBoostingRegressor trên medical_insurance.csv so với Linear & RandomForest ===
def load_and_split_insurance(csv_path: Path = DATA_PATH):
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    return df, X_train, X_test, y_train, y_test


def build_insurance_pipeline(estimator) -> Pipeline:
    num_cols = ["age", "bmi", "children"]
    cat_cols = ["smoker", "region"]
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    return Pipeline([("prep", prep), ("model", estimator)])


def compare_baseline_vs_gbr(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """So sánh hồi quy tuyến tính, Random Forest và Gradient Boosting trên medical_insurance.csv."""
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest(150, depth=6)": RandomForestRegressor(n_estimators=150, max_depth=6, random_state=SEED),
        "GBR(lr=0.05, M=150, depth=3)": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=SEED
        ),
    }
    rows = []
    for name, est in models.items():
        pipe = build_insurance_pipeline(est).fit(X_train, y_train)
        pred_tr = pipe.predict(X_train)
        pred_te = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "train_rmse": round(float(root_mean_squared_error(y_train, pred_tr)), 4),
                "test_mae": round(float(mean_absolute_error(y_test, pred_te)), 4),
                "test_rmse": round(float(root_mean_squared_error(y_test, pred_te)), 4),
                "test_r2": round(float(r2_score(y_test, pred_te)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: shrinkage_depth | Khảo sát learning_rate, n_estimators, max_depth và Early Stopping ===
def sweep_gbr_hyperparams(X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, list[float]]:
    """Thử nghiệm shrinkage, độ sâu cây yếu và chế độ dừng sớm n_iter_no_change."""
    configs = [
        ("lr=0.50, M=150, depth=3", GradientBoostingRegressor(n_estimators=150, learning_rate=0.5, max_depth=3, random_state=SEED)),
        ("lr=0.10, M=150, depth=3", GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=SEED)),
        ("lr=0.05, M=150, depth=3", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=SEED)),
        ("lr=0.05, M=150, depth=6 (sâu)", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=6, random_state=SEED)),
        (
            "lr=0.05, EarlyStop (subsample=0.8)",
            GradientBoostingRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                validation_fraction=0.15,
                n_iter_no_change=15,
                random_state=SEED,
            ),
        ),
    ]
    rows = []
    staged_test_rmse: list[float] = []
    for name, est in configs:
        pipe = build_insurance_pipeline(est).fit(X_train, y_train)
        pred_tr = pipe.predict(X_train)
        pred_te = pipe.predict(X_test)
        actual_trees = int(pipe.named_steps["model"].n_estimators_)
        rows.append(
            {
                "config": name,
                "trees_used": actual_trees,
                "train_rmse": round(float(root_mean_squared_error(y_train, pred_tr)), 4),
                "test_rmse": round(float(root_mean_squared_error(y_test, pred_te)), 4),
                "test_r2": round(float(r2_score(y_test, pred_te)), 4),
            }
        )
        if name == "lr=0.05, M=150, depth=3":
            X_te_proc = pipe.named_steps["prep"].transform(X_test)
            staged_test_rmse = [
                float(root_mean_squared_error(y_test, p)) for p in pipe.named_steps["model"].staged_predict(X_te_proc)
            ]
    return pd.DataFrame(rows), staged_test_rmse


# === SNIPPET: robust_and_clf | Mất mát Huber/Absolute chống ngoại lai và GradientBoostingClassifier ===
def test_outlier_loss_and_classifier(df: pd.DataFrame, X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, dict[str, float]]:
    """Kiểm tra độ bền khi tập Train có ngoại lai và huấn luyện GradientBoostingClassifier cho nhãn chi phí cao."""
    rng = np.random.default_rng(SEED)
    y_train_outlier = y_train.copy()
    outlier_pos = rng.choice(len(y_train_outlier), size=12, replace=False)
    y_train_outlier.iloc[outlier_pos] += 60.0

    loss_rows = []
    for loss_name in ("squared_error", "huber", "absolute_error"):
        pipe = build_insurance_pipeline(
            GradientBoostingRegressor(loss=loss_name, n_estimators=150, learning_rate=0.05, max_depth=3, random_state=SEED)
        ).fit(X_train, y_train_outlier)
        pred_te = pipe.predict(X_test)
        loss_rows.append(
            {
                "loss": loss_name,
                "clean_test_mae": round(float(mean_absolute_error(y_test, pred_te)), 4),
                "clean_test_rmse": round(float(root_mean_squared_error(y_test, pred_te)), 4),
            }
        )

    # Phân loại nhị phân hồ sơ chi phí y tế cao (>= 20 triệu đồng)
    y_bin = (df["charges_million"] >= 20.0).astype(int)
    X_bin = df.drop(columns=["charges_million"])
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(X_bin, y_bin, test_size=0.20, stratify=y_bin, random_state=SEED)

    gbc_pipe = build_insurance_pipeline(
        GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=SEED)
    ).fit(Xb_tr, yb_tr)
    pred_b = gbc_pipe.predict(Xb_te)
    prob_b = gbc_pipe.predict_proba(Xb_te)[:, 1]
    clf_res = {
        "pos_rate": round(float(y_bin.mean()), 4),
        "test_acc": round(float(accuracy_score(yb_te, pred_b)), 4),
        "test_f1": round(float(f1_score(yb_te, pred_b)), 4),
        "test_roc_auc": round(float(roc_auc_score(yb_te, prob_b)), 4),
    }
    return pd.DataFrame(loss_rows), clf_res


def main() -> None:
    df, X_train, X_test, y_train, y_test = load_and_split_insurance()
    print("=== 1. Baseline vs Random Forest vs GradientBoostingRegressor (medical_insurance.csv) ===")
    base_df = compare_baseline_vs_gbr(X_train, y_train, X_test, y_test)
    print(base_df.to_string(index=False))

    print("\n=== 2. Ảnh hưởng learning_rate, max_depth và Early Stopping ===")
    sweep_df, staged_rmse = sweep_gbr_hyperparams(X_train, y_train, X_test, y_test)
    print(sweep_df.to_string(index=False))

    loss_df, clf_res = test_outlier_loss_and_classifier(df, X_train, y_train, X_test, y_test)
    print("\n=== 3. Chống ngoại lai trên tập Train (+60 triệu ở 12 hồ sơ) ===")
    print(loss_df.to_string(index=False))

    print("\n=== 4. GradientBoostingClassifier dự đoán hồ sơ chi phí cao (>= 20 triệu) ===")
    print(
        f"Tỷ lệ nhãn dương: {clf_res['pos_rate']:.4f} | "
        f"Test Acc = {clf_res['test_acc']:.4f}, F1 = {clf_res['test_f1']:.4f}, ROC-AUC = {clf_res['test_roc_auc']:.4f}"
    )

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(range(1, len(staged_rmse) + 1), staged_rmse, color="#16a34a")
    ax.set_xlabel("Số cây tích lũy (n_estimators)")
    ax.set_ylabel("Test RMSE (triệu đồng)")
    plt.close(fig)


if __name__ == "__main__":
    main()
