"""ML-14: XGBoost, LightGBM, CatBoost và HistGradientBoosting trên dữ liệu telecom_churn.csv."""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: prep | Đọc telecom_churn.csv và tách Train/Validation/Test phân tầng ===
def load_and_split_churn(csv_path: Path = DATA_PATH):
    """Đọc dữ liệu rời bỏ dịch vụ và chia 60/20/20 phân tầng, giữ nguyên NaN."""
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


def lock_categorical_dtypes(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Khóa danh mục Category từ tập Train rồi áp dụng nhất quán cho Val và Test."""
    tr_c, val_c, te_c = X_train.copy(), X_val.copy(), X_test.copy()
    for col in cat_cols:
        cats = sorted(X_train[col].dropna().unique().tolist())
        for frame in (tr_c, val_c, te_c):
            frame[col] = pd.Categorical(frame[col], categories=cats)
    return tr_c, val_c, te_c


# === SNIPPET: native_vs_ohe | So sánh One-Hot Encoding và Native Categorical của XGBoost ===
def compare_xgb_ohe_vs_native(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    cat_cols: list[str],
) -> list[dict[str, object]]:
    """Đối chiếu XGBoost dùng OneHotEncoder với XGBoost Native Categorical."""
    num_cols = [c for c in X_train.columns if c not in cat_cols]
    ohe_prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    X_tr_ohe = ohe_prep.fit_transform(X_train)
    X_val_ohe = ohe_prep.transform(X_val)
    X_te_ohe = ohe_prep.transform(X_test)

    t0 = time.perf_counter()
    xgb_ohe = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        tree_method="hist",
        early_stopping_rounds=20,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    )
    xgb_ohe.fit(X_tr_ohe, y_train, eval_set=[(X_val_ohe, y_val)], verbose=False)
    dt_ohe = time.perf_counter() - t0
    p_ohe = xgb_ohe.predict_proba(X_te_ohe)[:, 1]

    X_tr_cat, X_val_cat, X_te_cat = lock_categorical_dtypes(X_train, X_val, X_test, cat_cols)
    t0 = time.perf_counter()
    xgb_nat = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=20,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    )
    xgb_nat.fit(X_tr_cat, y_train, eval_set=[(X_val_cat, y_val)], verbose=False)
    dt_nat = time.perf_counter() - t0
    p_nat = xgb_nat.predict_proba(X_te_cat)[:, 1]

    return [
        {
            "variant": f"XGBoost + OHE ({X_tr_ohe.shape[1]} cols)",
            "best_iter": int(xgb_ohe.best_iteration) + 1,
            "time_s": round(dt_ohe, 4),
            "test_logloss": round(float(log_loss(y_test, p_ohe)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_ohe)), 4),
        },
        {
            "variant": f"XGBoost Native ({X_tr_cat.shape[1]} cols)",
            "best_iter": int(xgb_nat.best_iteration) + 1,
            "time_s": round(dt_nat, 4),
            "test_logloss": round(float(log_loss(y_test, p_nat)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_nat)), 4),
        },
    ]


# === SNIPPET: early_stopping | Huấn luyện 4 thư viện GBDT với Early Stopping ===
def benchmark_four_gbdt_libraries(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    cat_cols: list[str],
) -> pd.DataFrame:
    """So sánh XGBoost, LightGBM, CatBoost và HistGradientBoosting trên cùng dữ liệu."""
    X_tr_cat, X_val_cat, X_te_cat = lock_categorical_dtypes(X_train, X_val, X_test, cat_cols)
    rows: list[dict[str, object]] = []

    # 1. XGBoost Native
    t0 = time.perf_counter()
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=20,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    )
    xgb_model.fit(X_tr_cat, y_train, eval_set=[(X_val_cat, y_val)], verbose=False)
    dt_xgb = time.perf_counter() - t0
    p_xgb = xgb_model.predict_proba(X_te_cat)[:, 1]
    rows.append(
        {
            "model": "XGBoost (Native)",
            "best_trees": int(xgb_model.best_iteration) + 1,
            "time_s": round(dt_xgb, 4),
            "test_logloss": round(float(log_loss(y_test, p_xgb)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_xgb)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, p_xgb)), 4),
        }
    )

    # 2. LightGBM Native
    t0 = time.perf_counter()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=15,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        random_state=SEED,
        n_jobs=1,
        verbose=-1,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        lgb_model.fit(
            X_tr_cat,
            y_train,
            eval_X=X_val_cat,
            eval_y=y_val,
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
        )
    dt_lgb = time.perf_counter() - t0
    p_lgb = lgb_model.predict_proba(X_te_cat)[:, 1]
    rows.append(
        {
            "model": "LightGBM (Native)",
            "best_trees": int(lgb_model.best_iteration_),
            "time_s": round(dt_lgb, 4),
            "test_logloss": round(float(log_loss(y_test, p_lgb)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_lgb)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, p_lgb)), 4),
        }
    )

    # 3. CatBoost Native (Ordered Target Statistics + Oblivious Trees)
    t0 = time.perf_counter()
    cb_model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=4,
        boosting_type="Plain",
        early_stopping_rounds=20,
        eval_metric="Logloss",
        random_seed=SEED,
        allow_writing_files=False,
        verbose=0,
        thread_count=1,
    )
    cb_model.fit(X_train, y_train, cat_features=cat_cols, eval_set=(X_val, y_val), use_best_model=True)
    dt_cb = time.perf_counter() - t0
    p_cb = cb_model.predict_proba(X_test)[:, 1]
    rows.append(
        {
            "model": "CatBoost (Native)",
            "best_trees": int(cb_model.get_best_iteration()) + 1,
            "time_s": round(dt_cb, 4),
            "test_logloss": round(float(log_loss(y_test, p_cb)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_cb)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, p_cb)), 4),
        }
    )

    # 4. Scikit-learn HistGradientBoostingClassifier (Native Categorical)
    X_dev_cat = pd.concat([X_tr_cat, X_val_cat], axis=0)
    y_dev_cat = pd.concat([y_train, y_val], axis=0)
    t0 = time.perf_counter()
    hgb_model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        categorical_features="from_dtype",
        early_stopping=True,
        validation_fraction=0.25,
        n_iter_no_change=20,
        random_state=SEED,
    )
    hgb_model.fit(X_dev_cat, y_dev_cat)
    dt_hgb = time.perf_counter() - t0
    p_hgb = hgb_model.predict_proba(X_te_cat)[:, 1]
    rows.append(
        {
            "model": "HistGB (sklearn)",
            "best_trees": int(hgb_model.n_iter_),
            "time_s": round(dt_hgb, 4),
            "test_logloss": round(float(log_loss(y_test, p_hgb)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_hgb)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, p_hgb)), 4),
        }
    )

    return pd.DataFrame(rows)


# === SNIPPET: overfit_check | Khảo sát quá khớp khi thả lỏng num_leaves của LightGBM ===
def inspect_leaf_wise_overfitting(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    cat_cols: list[str],
) -> list[dict[str, object]]:
    """Chứng minh LightGBM leaf-wise quá khớp khi num_leaves cao và thiếu early stopping."""
    X_tr_cat, X_val_cat, X_te_cat = lock_categorical_dtypes(X_train, X_val, X_test, cat_cols)
    configs = [
        ("LGBM (leaves=15, min_child=15, ES)", 15, 15, True),
        ("LGBM (leaves=63, min_child=3, no ES)", 63, 3, False),
    ]
    out: list[dict[str, object]] = []
    for label, leaves, min_child, use_es in configs:
        clf = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.06,
            num_leaves=leaves,
            min_child_samples=min_child,
            random_state=SEED,
            n_jobs=1,
            verbose=-1,
        )
        if use_es:
            clf.fit(
                X_tr_cat,
                y_train,
                eval_X=X_val_cat,
                eval_y=y_val,
                callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
            )
        else:
            clf.fit(X_tr_cat, y_train)
        p_tr = clf.predict_proba(X_tr_cat)[:, 1]
        p_te = clf.predict_proba(X_te_cat)[:, 1]
        out.append(
            {
                "config": label,
                "train_logloss": round(float(log_loss(y_train, p_tr)), 4),
                "test_logloss": round(float(log_loss(y_test, p_te)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, p_te)), 4),
            }
        )
    return out


def main() -> None:
    df, X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_churn()
    cat_cols = ["contract_type", "payment_method"]

    print("=== 1. Khám phá nhanh dataset telecom_churn.csv ===")
    print(f"Kích thước bảng: {df.shape} | Train={X_train.shape[0]}, Val={X_val.shape[0]}, Test={X_test.shape[0]}")
    print("Số ô thiếu dữ liệu:", df.isna().sum()[df.isna().sum() > 0].to_dict())
    print(f"Tỷ lệ churn tổng thể: {df['churn'].mean():.4f} (lớp 1: {int(df['churn'].sum())}/{len(df)})")

    print("\n=== 2. XGBoost: One-Hot Encoding vs Native Categorical ===")
    ohe_rows = compare_xgb_ohe_vs_native(X_train, X_val, X_test, y_train, y_val, y_test, cat_cols)
    print(pd.DataFrame(ohe_rows).to_string(index=False))

    print("\n=== 3. So sánh 4 thư viện GBDT với Early Stopping ===")
    bench_df = benchmark_four_gbdt_libraries(X_train, X_val, X_test, y_train, y_val, y_test, cat_cols)
    print(bench_df.to_string(index=False))

    print("\n=== 4. Kiểm chứng rủi ro quá khớp với LightGBM Leaf-wise ===")
    overfit_rows = inspect_leaf_wise_overfitting(X_train, X_val, X_test, y_train, y_val, y_test, cat_cols)
    print(pd.DataFrame(overfit_rows).to_string(index=False))

    # Kiểm chứng khởi tạo biểu đồ không lỗi trong chế độ non-GUI
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(bench_df["model"], bench_df["test_roc_auc"], color=["#2563eb", "#16a34a", "#d97706", "#0f766e"])
    ax.set_xlim(0.7, 1.0)
    ax.set_xlabel("Test ROC-AUC")
    ax.set_title("So sánh 4 thư viện GBDT trên telecom_churn.csv")
    plt.close(fig)


if __name__ == "__main__":
    main()
