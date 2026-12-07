"""Lời giải tham khảo KAG-02 (Dạng A-F): Feature Engineering, Blending và Tối ưu RAM."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def downcast_dataframe_ram(df: pd.DataFrame) -> dict[str, float]:
    """Dạng A/B: Downcast float64->float32, int64->int8/32, object->category và đo % RAM tiết kiệm."""
    before = float(df.memory_usage(deep=True).sum())
    work = df.copy()
    for col in work.columns:
        if pd.api.types.is_float_dtype(work[col]):
            work[col] = work[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(work[col]):
            c_min, c_max = work[col].min(), work[col].max()
            work[col] = work[col].astype(np.int8 if (c_min >= -128 and c_max <= 127) else np.int32)
        elif work[col].dtype == object or isinstance(work[col].dtype, pd.StringDtype):
            if work[col].nunique() / max(len(work), 1) < 0.5:
                work[col] = work[col].astype("category")
    after = float(work.memory_usage(deep=True).sum())
    return {
        "before_kb": round(before / 1024.0, 2),
        "after_kb": round(after / 1024.0, 2),
        "saved_pct": round(100.0 * (before - after) / before, 2),
    }


def oof_frequency_encoding_fold(
    train_cats: list[str] | np.ndarray,
    val_cats: list[str] | np.ndarray,
) -> dict[str, list[float]]:
    """Dạng C/D: Tính Frequency Encoding nội bộ chỉ từ train_cats và ánh xạ sang val_cats."""
    tr = pd.Series(train_cats, dtype="object")
    va = pd.Series(val_cats, dtype="object")
    if len(tr) == 0 or len(va) == 0:
        raise ValueError("train_cats và val_cats không được rỗng.")
    freq_map = (tr.value_counts() / float(len(tr))).to_dict()
    val_freq = [round(float(freq_map.get(v, 0.0)), 4) for v in va]
    return {"val_freq": val_freq}


def improve_lgbm_with_domain_fe(df: pd.DataFrame) -> dict[str, float]:
    """Dạng E: So sánh LGBM raw vs LGBM + đặc trưng tỷ lệ miền trên cùng 5-fold StratifiedKFold."""
    X = df.drop(columns=["churn"]).copy()
    y = df["churn"].to_numpy(dtype=np.int64)
    X_dev, _, y_dev, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_dev = X_dev.reset_index(drop=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    base_num = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    def eval_oof(X_in: pd.DataFrame, num_list: list[str]) -> float:
        oof = np.zeros(len(X_in), dtype=np.float64)
        for tr, va in skf.split(X_in, y_dev):
            prep = ColumnTransformer(
                [
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_list),
                    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
                ]
            )
            clf = lgb.LGBMClassifier(
                n_estimators=70, learning_rate=0.05, max_depth=4, num_leaves=12,
                min_child_samples=20, random_state=SEED, n_jobs=2, verbose=-1
            )
            pipe = Pipeline([("prep", prep), ("clf", clf)]).fit(X_in.iloc[tr], y_dev[tr])
            oof[va] = pipe.predict_proba(X_in.iloc[va])[:, 1]
        return round(float(roc_auc_score(y_dev, oof)), 4)

    raw_auc = eval_oof(X_dev, base_num)
    X_fe = X_dev.copy()
    usage_filled = X_fe["usage_gb"].fillna(X_fe["usage_gb"].median())
    X_fe["fee_per_gb"] = X_fe["monthly_fee"] / (usage_filled + 1.0)
    X_fe["tickets_per_month"] = X_fe["support_tickets"] / (X_fe["tenure_months"] + 1.0)
    fe_auc = eval_oof(X_fe, base_num + ["fee_per_gb", "tickets_per_month"])
    return {"raw_lgbm_auc": raw_auc, "fe_lgbm_auc": fe_auc, "gain": round(fe_auc - raw_auc, 4)}


def blend_oof_predictions(
    y_true: np.ndarray | list[int],
    oof_a: np.ndarray | list[float],
    oof_b: np.ndarray | list[float],
) -> dict[str, float]:
    """Dạng F: Tối ưu trọng số lồi (w, 1-w) giảm LogLoss trên ma trận OOF hai mô hình."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    a = np.asarray(oof_a, dtype=np.float64)
    b = np.asarray(oof_b, dtype=np.float64)

    def obj(w_arr: np.ndarray) -> float:
        w = float(w_arr[0])
        p = np.clip(w * a + (1.0 - w) * b, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_arr, p))

    res = minimize(obj, np.array([0.5]), bounds=[(0.0, 1.0)], method="L-BFGS-B")
    w_opt = float(res.x[0])
    blend = np.clip(w_opt * a + (1.0 - w_opt) * b, 1e-6, 1.0 - 1e-6)
    return {
        "w_a": round(w_opt, 4),
        "w_b": round(1.0 - w_opt, 4),
        "blend_auc": round(float(roc_auc_score(y_arr, blend)), 4),
        "blend_logloss": round(float(log_loss(y_arr, blend)), 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", downcast_dataframe_ram(df_churn))
    print("EX2:", oof_frequency_encoding_fold(["A", "A", "B", "C"], ["A", "B", "D"]))
    print("EX3:", improve_lgbm_with_domain_fe(df_churn))
    print("EX4:", blend_oof_predictions([1, 0, 1, 0], [0.90, 0.45, 0.60, 0.10], [0.60, 0.10, 0.90, 0.45]))
