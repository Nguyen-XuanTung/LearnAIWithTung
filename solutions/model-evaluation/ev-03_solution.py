"""Lời giải bài tập EV-03 (Dạng A, B, D, E): Baseline, Learning Curve và Error Analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_housing_prep() -> ColumnTransformer:
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )


def diagnose_fit_from_curve(train_rmse: float, val_rmse: float) -> dict[str, str]:
    """Dạng A (Đọc code): Phân loại chế độ High Bias vs High Variance từ kết quả learning_curve."""
    gap = float(val_rmse - train_rmse)
    if gap >= 0.35:
        return {
            "regime": "High Variance (Overfitting)",
            "action": "Giảm độ phức tạp mô hình (giới hạn max_depth, tăng regularization) hoặc thu thập thêm dữ liệu.",
        }
    if val_rmse > 1.2:
        return {
            "regime": "High Bias (Underfitting)",
            "action": "Tăng năng lực mô hình hoặc bổ sung đặc trưng mới; chỉ thêm dữ liệu sẽ ít cải thiện.",
        }
    return {
        "regime": "Balanced Fit",
        "action": "Mô hình khớp tốt; giữ làm chuẩn và chuyển sang bước Error Analysis theo phân khúc.",
    }


def evaluate_baseline_and_tree_gap(df_housing: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Dạng B (Chỉnh sửa code): So sánh Dummy, LinearRegression và DecisionTree không giới hạn độ sâu."""
    X = df_housing.drop(columns=["price_billion"])
    y = df_housing["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    models = {
        "DummyMedian": DummyRegressor(strategy="median"),
        "LinearRegression": LinearRegression(),
        "DecisionTreeRaw": DecisionTreeRegressor(random_state=SEED),
    }
    out: dict[str, dict[str, float]] = {}
    for name, est in models.items():
        pipe = Pipeline([("prep", _make_housing_prep()), ("reg", est)]).fit(X_tr, y_tr)
        tr_rmse = float(root_mean_squared_error(y_tr, pipe.predict(X_tr)))
        te_rmse = float(root_mean_squared_error(y_te, pipe.predict(X_te)))
        out[name] = {
            "train_rmse": round(tr_rmse, 4),
            "test_rmse": round(te_rmse, 4),
            "gap": round(te_rmse - tr_rmse, 4),
        }
    return out


def slice_housing_oof_errors(df_housing: pd.DataFrame) -> dict[str, float]:
    """Dạng D (Áp dụng): Error Analysis bằng OOF trên tập Train theo nhóm diện tích."""
    X = df_housing.drop(columns=["price_billion"])
    y = df_housing["price_billion"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, random_state=SEED)

    pipe = Pipeline([("prep", _make_housing_prep()), ("reg", LinearRegression())])
    oof_pred = cross_val_predict(pipe, X_tr, y_tr, cv=5)

    work = X_tr.copy()
    work["abs_err"] = np.abs(y_tr.to_numpy() - oof_pred)
    work["bucket"] = pd.cut(work["area_m2"], bins=[0, 60, 100, 150, 500])
    grp = work.groupby("bucket", observed=False)["abs_err"].mean()

    return {
        "top1_abs_err": round(float(work["abs_err"].max()), 4),
        "bucket_60_100_mean": round(float(grp.iloc[1]), 4),
        "bucket_gt150_mean": round(float(grp.iloc[3]), 4),
    }


def fix_overfit_tree(df_housing: pd.DataFrame) -> dict[str, float]:
    """Dạng E (Cải thiện): Giảm Overfitting của DecisionTreeRegressor bằng giới hạn độ sâu và lá tối thiểu."""
    X = df_housing.drop(columns=["price_billion"])
    y = df_housing["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    raw_tree = Pipeline([("prep", _make_housing_prep()), ("reg", DecisionTreeRegressor(random_state=SEED))]).fit(X_tr, y_tr)
    reg_tree = Pipeline(
        [("prep", _make_housing_prep()), ("reg", DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=SEED))]
    ).fit(X_tr, y_tr)

    return {
        "raw_train_rmse": round(float(root_mean_squared_error(y_tr, raw_tree.predict(X_tr))), 4),
        "raw_test_rmse": round(float(root_mean_squared_error(y_te, raw_tree.predict(X_te))), 4),
        "reg_train_rmse": round(float(root_mean_squared_error(y_tr, reg_tree.predict(X_tr))), 4),
        "reg_test_rmse": round(float(root_mean_squared_error(y_te, reg_tree.predict(X_te))), 4),
    }


if __name__ == "__main__":
    df_h = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    print("EX1:", diagnose_fit_from_curve(train_rmse=0.0, val_rmse=1.1841))
    print("EX2:", evaluate_baseline_and_tree_gap(df_h))
    print("EX3:", slice_housing_oof_errors(df_h))
    print("EX4:", fix_overfit_tree(df_h))
