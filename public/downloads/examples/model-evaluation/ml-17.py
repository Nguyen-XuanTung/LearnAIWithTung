"""ML-17: Đánh giá mô hình hồi quy/phân loại, ROC/PR AUC, tối ưu ngưỡng và hiệu chuẩn xác suất."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
HOUSING_PATH = ROOT / "datasets" / "housing_prices.csv"
CHURN_PATH = ROOT / "datasets" / "telecom_churn.csv"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets"


def load_csv(local_path: Path, filename: str) -> pd.DataFrame:
    """Đọc CSV cục bộ hoặc tải từ GitHub raw khi chạy trên môi trường độc lập."""
    source = local_path if local_path.exists() else f"{GITHUB_RAW_BASE}/{filename}"
    return pd.read_csv(source)


# === SNIPPET: regression_eval | Đánh giá hồi quy MAE, MSE, RMSE, R^2 trên housing_prices.csv ===
def evaluate_housing_regression() -> pd.DataFrame:
    """So sánh DummyRegressor, LinearRegression và RandomForestRegressor trên housing_prices.csv."""
    df_h = load_csv(HOUSING_PATH, "housing_prices.csv")
    X = df_h.drop(columns=["price_billion"])
    y = df_h["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                cat_cols,
            ),
        ]
    )

    models = {
        "DummyRegressor(median)": DummyRegressor(strategy="median"),
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=120, max_depth=8, random_state=SEED),
    }

    rows = []
    for name, est in models.items():
        pipe = Pipeline([("prep", prep), ("model", est)]).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        rows.append(
            {
                "model": name,
                "mae": round(float(mean_absolute_error(y_te, pred)), 4),
                "mse": round(float(mean_squared_error(y_te, pred)), 4),
                "rmse": round(float(root_mean_squared_error(y_te, pred)), 4),
                "r2": round(float(r2_score(y_te, pred)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: classification_eval | ConfusionMatrix, Precision, Recall, F1, ROC-AUC, PR-AUC trên telecom_churn.csv ===
def prepare_churn_splits():
    """Chia telecom_churn.csv thành Train (60%), Validation (20%), Test (20%) phân tầng."""
    df_c = load_csv(CHURN_PATH, "telecom_churn.csv")
    X = df_c.drop(columns=["churn"])
    y = df_c["churn"]

    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=SEED)
    return df_c, X_tr, X_va, X_te, y_tr, y_va, y_te


def build_churn_preprocessor() -> ColumnTransformer:
    """Tạo ColumnTransformer chuẩn cho dữ liệu telecom_churn.csv."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                cat_cols,
            ),
        ]
    )


def evaluate_churn_models(X_tr, y_tr, X_va, y_va):
    """Huấn luyện và so sánh các bộ phân loại trên tập Validation của telecom_churn.csv."""
    prep = build_churn_preprocessor()
    candidates = {
        "Dummy(most_frequent)": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=SEED),
    }

    rows = []
    fitted = {}
    val_probs = {}
    for name, est in candidates.items():
        pipe = Pipeline([("prep", prep), ("clf", est)]).fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_va)[:, 1]
        preds_05 = (probs >= 0.50).astype(int)
        fitted[name] = pipe
        val_probs[name] = probs
        rows.append(
            {
                "model": name,
                "acc_05": round(float(accuracy_score(y_va, preds_05)), 4),
                "prec_05": round(float(precision_score(y_va, preds_05, zero_division=0)), 4),
                "rec_05": round(float(recall_score(y_va, preds_05, zero_division=0)), 4),
                "f1_05": round(float(f1_score(y_va, preds_05, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_va, probs)), 4),
                "pr_auc": round(float(average_precision_score(y_va, probs)), 4),
                "brier": round(float(brier_score_loss(y_va, probs)), 4),
            }
        )
    return pd.DataFrame(rows), fitted, val_probs


# === SNIPPET: threshold_opt | Tối ưu ngưỡng theo F1, F2, Youden J và chi phí trên Validation rồi khóa Test ===
def optimize_threshold_and_test(
    model: Pipeline,
    val_probs: np.ndarray,
    y_va: pd.Series,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    fp_cost: float = 1.0,
    fn_cost: float = 5.0,
) -> dict[str, object]:
    """Quét ngưỡng trên tập Validation rồi kiểm chứng một lần duy nhất trên Test."""
    thresholds = np.round(np.linspace(0.10, 0.90, 33), 4)
    y_va_arr = y_va.to_numpy()

    best_f1_tau, best_f1_val = 0.5, -1.0
    best_f2_tau, best_f2_val = 0.5, -1.0
    best_cost_tau, min_cost_val = 0.5, float("inf")

    for tau in thresholds:
        preds = (val_probs >= tau).astype(int)
        f1 = float(f1_score(y_va_arr, preds, zero_division=0))
        f2 = float(fbeta_score(y_va_arr, preds, beta=2.0, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_va_arr, preds).ravel()
        cost = fp_cost * fp + fn_cost * fn
        if f1 > best_f1_val:
            best_f1_val, best_f1_tau = f1, float(tau)
        if f2 > best_f2_val:
            best_f2_val, best_f2_tau = f2, float(tau)
        if cost < min_cost_val:
            min_cost_val, best_cost_tau = float(cost), float(tau)

    fprs, tprs, roc_taus = roc_curve(y_va_arr, val_probs)
    best_j_idx = int(np.argmax(tprs - fprs))
    best_j_tau = float(np.round(roc_taus[best_j_idx], 4))

    test_probs = model.predict_proba(X_te)[:, 1]
    y_te_arr = y_te.to_numpy()
    test_rows = []
    for label, tau in [
        ("Mac dinh 0.50", 0.50),
        ("Toi uu F1 (Val)", best_f1_tau),
        ("Toi uu F2 (Val)", best_f2_tau),
        ("Toi uu Youden J", best_j_tau),
        ("Toi uu Chi phi", best_cost_tau),
    ]:
        preds = (test_probs >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te_arr, preds).ravel()
        test_rows.append(
            {
                "strategy": label,
                "tau": round(tau, 4),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "prec": round(float(precision_score(y_te_arr, preds, zero_division=0)), 4),
                "rec": round(float(recall_score(y_te_arr, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_te_arr, preds, zero_division=0)), 4),
                "cost": round(float(fp_cost * fp + fn_cost * fn), 1),
            }
        )

    return {
        "val_best_f1": (best_f1_tau, round(best_f1_val, 4)),
        "val_best_f2": (best_f2_tau, round(best_f2_val, 4)),
        "val_best_j": (best_j_tau, round(float(tprs[best_j_idx] - fprs[best_j_idx]), 4)),
        "val_best_cost": (best_cost_tau, round(min_cost_val, 1)),
        "test_table": pd.DataFrame(test_rows),
        "test_probs": test_probs,
    }


# === SNIPPET: calibration | Hiệu chuẩn xác suất với calibration_curve, Brier score và CalibratedClassifierCV ===
def evaluate_probability_calibration(X_tr, y_tr, X_va, y_va) -> pd.DataFrame:
    """So sánh xác suất thô của LogisticRegression(balanced) trước và sau hiệu chuẩn."""
    prep = build_churn_preprocessor()
    raw_bal = Pipeline(
        [("prep", prep), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))]
    ).fit(X_tr, y_tr)

    cal_sig = CalibratedClassifierCV(
        Pipeline([("prep", build_churn_preprocessor()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))]),
        method="sigmoid",
        cv=5,
    ).fit(X_tr, y_tr)

    cal_iso = CalibratedClassifierCV(
        Pipeline([("prep", build_churn_preprocessor()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))]),
        method="isotonic",
        cv=5,
    ).fit(X_tr, y_tr)

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, model in [
        ("LogReg(balanced, raw)", raw_bal),
        ("Calibrated(sigmoid)", cal_sig),
        ("Calibrated(isotonic)", cal_iso),
    ]:
        probs = model.predict_proba(X_va)[:, 1]
        prob_true, prob_pred = calibration_curve(y_va, probs, n_bins=5)
        axes[0].plot(prob_pred, prob_true, marker="o", label=name)
        rows.append(
            {
                "model": name,
                "roc_auc": round(float(roc_auc_score(y_va, probs)), 4),
                "pr_auc": round(float(average_precision_score(y_va, probs)), 4),
                "brier": round(float(brier_score_loss(y_va, probs)), 4),
                "log_loss": round(float(log_loss(y_va, probs)), 4),
                "bin_pred_last": round(float(prob_pred[-1]), 3),
                "bin_true_last": round(float(prob_true[-1]), 3),
            }
        )

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_title("Calibration Curve (Validation)")
    axes[0].legend(fontsize=8)
    ConfusionMatrixDisplay.from_predictions(
        y_va,
        (cal_sig.predict_proba(X_va)[:, 1] >= 0.5).astype(int),
        ax=axes[1],
        colorbar=False,
    )
    axes[1].set_title("ConfusionMatrixDisplay (Calibrated)")
    plt.tight_layout()
    plt.close(fig)
    return pd.DataFrame(rows)


def main() -> None:
    print("=== 1. Đánh giá hồi quy trên datasets/housing_prices.csv ===")
    reg_df = evaluate_housing_regression()
    print(reg_df.to_string(index=False))

    y_small = np.array([3.0, 5.0, 7.0, 9.0])
    y_bad = np.array([8.0, 8.0, 4.0, 4.0])
    print(f"Ví dụ mô hình đoán ngược xu hướng -> R^2 = {r2_score(y_small, y_bad):.4f} (< 0 là tệ hơn đoán trung bình)")

    df_c, X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_churn_splits()
    print(f"\n=== 2. Phân loại trên datasets/telecom_churn.csv ({df_c.shape}, churn={df_c['churn'].mean():.4f}) ===")
    print(f"Split 60/20/20: Train={X_tr.shape}, Val={X_va.shape}, Test={X_te.shape}")
    cls_df, fitted, val_probs = evaluate_churn_models(X_tr, y_tr, X_va, y_va)
    print(cls_df.to_string(index=False))

    print("\n=== 3. Tối ưu ngưỡng trên Validation và đánh giá một lần trên Test (C_FP=1, C_FN=5) ===")
    opt_res = optimize_threshold_and_test(
        fitted["LogisticRegression"],
        val_probs["LogisticRegression"],
        y_va,
        X_te,
        y_te,
        fp_cost=1.0,
        fn_cost=5.0,
    )
    print(
        f"Val -> best_F1_tau={opt_res['val_best_f1']}, best_F2_tau={opt_res['val_best_f2']}, "
        f"best_J_tau={opt_res['val_best_j']}, best_Cost_tau={opt_res['val_best_cost']}"
    )
    print(opt_res["test_table"].to_string(index=False))

    print("\n=== 4. Hiệu chuẩn xác suất (calibration_curve & Brier score) ===")
    cal_df = evaluate_probability_calibration(X_tr, y_tr, X_va, y_va)
    print(cal_df.to_string(index=False))


if __name__ == "__main__":
    main()
