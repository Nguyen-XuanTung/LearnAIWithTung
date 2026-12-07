"""MLA-04: Giải thích mô hình (Permutation Importance, SHAP TreeExplainer) và Calibration."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: prep | Tách Train/Val-Calib/Test và huấn luyện XGBoost trên telecom_churn.csv ===
def load_and_split_three_way(csv_path: Path = DATA_PATH):
    """Chia telecom_churn.csv thành Train (60%), Val/Calib (20%) và Test (20%)."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
    )
    return df, X_train, X_val, X_test, y_train, y_val, y_test


def build_xgb_pipeline(num_cols: list[str], cat_cols: list[str], max_depth: int = 5, learning_rate: float = 0.08, n_estimators: int = 160) -> Pipeline:
    """Pipeline tiền xử lý xuất DataFrame giúp giữ tên cột rõ ràng cho SHAP."""
    prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    )
    return Pipeline([("prep", prep), ("clf", model)])


# === SNIPPET: perm_vs_mdi | So sánh Feature Importance nội tại và Permutation Importance ===
def compare_mdi_vs_permutation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> pd.DataFrame:
    """Thêm 1 cột nhiễu ngẫu nhiên để kiểm tra xem MDI có bị đánh lừa hay không."""
    rng = np.random.default_rng(SEED)
    X_tr_noisy = X_train.copy()
    X_val_noisy = X_val.copy()
    X_tr_noisy["random_noise"] = rng.normal(0.0, 1.0, size=len(X_tr_noisy))
    X_val_noisy["random_noise"] = rng.normal(0.0, 1.0, size=len(X_val_noisy))

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip", "random_noise"]
    cat_cols = ["contract_type", "payment_method"]
    pipe = build_xgb_pipeline(num_cols, cat_cols).fit(X_tr_noisy, y_train)

    # Permutation Importance tính trên tập Validation theo từng cột nghiệp vụ gốc
    perm = permutation_importance(
        pipe,
        X_val_noisy,
        y_val,
        n_repeats=20,
        scoring="roc_auc",
        random_state=SEED,
        n_jobs=1,
    )

    # Tổng hợp MDI theo tên cột gốc (cộng phần one-hot nếu là biến phân loại)
    enc_names = list(pipe.named_steps["prep"].get_feature_names_out())
    mdi_raw = pipe.named_steps["clf"].feature_importances_
    mdi_by_orig: dict[str, float] = {col: 0.0 for col in X_tr_noisy.columns}
    for fname, val in zip(enc_names, mdi_raw):
        matched = next((c for c in X_tr_noisy.columns if fname == c or fname.startswith(f"{c}_")), None)
        if matched is not None:
            mdi_by_orig[matched] += float(val)

    rows = []
    for idx, col in enumerate(X_tr_noisy.columns):
        rows.append(
            {
                "feature": col,
                "mdi_gain_share": round(mdi_by_orig[col], 4),
                "perm_auc_drop": round(float(perm.importances_mean[idx]), 4),
                "perm_std": round(float(perm.importances_std[idx]), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("perm_auc_drop", ascending=False).reset_index(drop=True)


# === SNIPPET: shap_explain | SHAP TreeExplainer toàn cục và cục bộ (Waterfall) ===
def explain_with_shap(
    pipe: Pipeline,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Tính SHAP values toàn cục và phân tích Waterfall cho 1 ca rủi ro churn cao nhất."""
    X_te_enc = pipe.named_steps["prep"].transform(X_test)
    xgb_clf = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(xgb_clf)
    shap_exp = explainer(X_te_enc)

    mean_abs = np.abs(shap_exp.values).mean(axis=0)
    global_df = (
        pd.DataFrame({"feature": X_te_enc.columns, "mean_abs_shap": np.round(mean_abs, 4)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    probs = xgb_clf.predict_proba(X_te_enc)[:, 1]
    top_idx = int(np.argmax(probs))
    base_val = float(shap_exp.base_values[top_idx])
    local_vals = shap_exp.values[top_idx]
    margin_sum = base_val + float(np.sum(local_vals))
    prob_from_shap = float(1.0 / (1.0 + np.exp(-margin_sum)))

    contrib_df = (
        pd.DataFrame(
            {
                "feature": X_te_enc.columns,
                "value": np.round(X_te_enc.iloc[top_idx].to_numpy(dtype=float), 3),
                "shap_value": np.round(local_vals, 4),
            }
        )
        .assign(abs_val=lambda d: d["shap_value"].abs())
        .sort_values("abs_val", ascending=False)
        .drop(columns=["abs_val"])
        .head(5)
    )
    local_summary = {
        "sample_pos": top_idx,
        "pred_prob": round(float(probs[top_idx]), 4),
        "prob_from_shap": round(prob_from_shap, 4),
        "base_value_logit": round(base_val, 4),
        "final_logit": round(margin_sum, 4),
        "top_contribs": contrib_df,
    }
    return global_df, local_summary


# === SNIPPET: calibration | Hiệu chỉnh xác suất bằng CalibratedClassifierCV và Brier Score ===
def evaluate_calibration(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """So sánh xác suất gốc (quá tự tin) với Sigmoid và Isotonic Calibration trên Val."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    # Cố tình dùng cây hơi sâu và learning_rate lớn để minh họa xác suất bị đẩy lệch biên
    raw_pipe = build_xgb_pipeline(num_cols, cat_cols, max_depth=6, learning_rate=0.15, n_estimators=220)
    raw_pipe.fit(X_train, y_train)

    sig_cal = CalibratedClassifierCV(FrozenEstimator(raw_pipe), method="sigmoid").fit(X_val, y_val)
    iso_cal = CalibratedClassifierCV(FrozenEstimator(raw_pipe), method="isotonic").fit(X_val, y_val)

    rows = []
    for name, est in [("Uncalibrated XGB", raw_pipe), ("Sigmoid (Platt)", sig_cal), ("Isotonic Regression", iso_cal)]:
        probs = est.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
                "log_loss": round(float(log_loss(y_test, probs)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                "mean_pred_prob": round(float(np.mean(probs)), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df, X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_three_way()
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    print("=== 1. Gini/Gain Importance vs Permutation Importance (có cột nhiễu) ===")
    print(f"Dataset: {df.shape} | Train={len(X_train)}, Val/Calib={len(X_val)}, Test={len(X_test)}")
    imp_df = compare_mdi_vs_permutation(X_train, y_train, X_val, y_val)
    print(imp_df.to_string(index=False))

    print("\n=== 2. Giải thích toàn cục và cục bộ bằng SHAP TreeExplainer ===")
    xgb_pipe = build_xgb_pipeline(num_cols, cat_cols, max_depth=4, learning_rate=0.06, n_estimators=140)
    xgb_pipe.fit(X_train, y_train)
    global_df, local_info = explain_with_shap(xgb_pipe, X_test)
    print("Top 6 đặc trưng theo mean(|SHAP|):")
    print(global_df.head(6).to_string(index=False))
    print(
        f"\nGiải thích cục bộ mẫu Test #{local_info['sample_pos']}: "
        f"base_logit={local_info['base_value_logit']}, final_logit={local_info['final_logit']}, "
        f"P(churn)={local_info['pred_prob']} (khớp sigmoid(sum SHAP)={local_info['prob_from_shap']})"
    )
    print(local_info["top_contribs"].to_string(index=False))

    print("\n=== 3. Hiệu chỉnh xác suất với CalibratedClassifierCV và Brier Score ===")
    cal_df = evaluate_calibration(X_train, y_train, X_val, y_val, X_test, y_test)
    print(f"Tỷ lệ churn thật trên Test: {y_test.mean():.4f}")
    print(cal_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    top6 = global_df.head(6).iloc[::-1]
    ax.barh(top6["feature"], top6["mean_abs_shap"], color="#0f766e")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("SHAP Global Feature Importance (XGBoost)")
    plt.close(fig)


if __name__ == "__main__":
    main()
