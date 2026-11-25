"""Lời giải bài tập ML-02: Tiền xử lý dữ liệu bảng chống rò rỉ dữ liệu."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42


def preprocess_train_test(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Học tham số trên df_train rồi biến đổi cả df_train và df_test không rò rỉ dữ liệu."""
    if df_train.empty or df_test.empty:
        raise ValueError("Tập huấn luyện và tập kiểm thử đều không được rỗng.")

    # 1. Xử lý các cột số: học trung bình điền khuyết và mean/std chỉ trên df_train
    X_tr_num = df_train[num_cols].to_numpy(dtype=np.float64).copy()
    X_te_num = df_test[num_cols].to_numpy(dtype=np.float64).copy()

    if len(num_cols) > 0:
        imp_means = np.nanmean(X_tr_num, axis=0)
        imp_means = np.where(np.isnan(imp_means), 0.0, imp_means)

        tr_nan = np.isnan(X_tr_num)
        if tr_nan.any():
            X_tr_num[tr_nan] = imp_means[np.where(tr_nan)[1]]

        te_nan = np.isnan(X_te_num)
        if te_nan.any():
            X_te_num[te_nan] = imp_means[np.where(te_nan)[1]]

        # Chuẩn hóa Z-score với ddof=0 để đồng nhất với scikit-learn StandardScaler
        scale_mean = np.mean(X_tr_num, axis=0)
        scale_std = np.std(X_tr_num, axis=0, ddof=0)
        scale_std = np.where(scale_std == 0.0, 1.0, scale_std)

        X_tr_num = (X_tr_num - scale_mean) / scale_std
        X_te_num = (X_te_num - scale_mean) / scale_std

    # 2. Xử lý các cột phân loại: điền mode từ train và mã hóa One-Hot theo bảng chữ cái
    tr_cat_blocks: list[np.ndarray] = []
    te_cat_blocks: list[np.ndarray] = []

    for col in cat_cols:
        tr_series = df_train[col]
        modes = tr_series.dropna().astype(str).mode()
        fill_val = str(modes.iloc[0]) if not modes.empty else "missing"

        tr_vals = tr_series.fillna(fill_val).astype(str).tolist()
        te_vals = df_test[col].fillna(fill_val).astype(str).tolist()

        categories = sorted(set(tr_vals))
        cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}

        tr_ohe = np.zeros((len(tr_vals), len(categories)), dtype=np.float64)
        for i, val in enumerate(tr_vals):
            tr_ohe[i, cat_to_idx[val]] = 1.0

        te_ohe = np.zeros((len(te_vals), len(categories)), dtype=np.float64)
        for i, val in enumerate(te_vals):
            idx = cat_to_idx.get(val)
            if idx is not None:
                te_ohe[i, idx] = 1.0

        tr_cat_blocks.append(tr_ohe)
        te_cat_blocks.append(te_ohe)

    X_train_out = np.hstack([X_tr_num, *tr_cat_blocks]) if tr_cat_blocks else X_tr_num
    X_test_out = np.hstack([X_te_num, *te_cat_blocks]) if te_cat_blocks else X_te_num
    return X_train_out.astype(np.float64), X_test_out.astype(np.float64)


if __name__ == "__main__":
    sample_train = pd.DataFrame(
        {
            "income": [14.0, 18.0, np.nan, 22.0, 26.0],
            "age": [23.0, 25.0, 26.0, 27.0, 29.0],
            "city": ["HN", "HCM", "HN", "DN", "HCM"],
        }
    )
    sample_test = pd.DataFrame(
        {
            "income": [16.0, np.nan],
            "age": [28.0, 30.0],
            "city": ["CT", "DN"],
        }
    )
    X_tr, X_te = preprocess_train_test(sample_train, sample_test, ["income", "age"], ["city"])
    print("X_train shape:", X_tr.shape, "| X_test shape:", X_te.shape)
    print("X_train[0]:", np.round(X_tr[0], 4).tolist())
    print("X_test:", np.round(X_te, 4).tolist())
