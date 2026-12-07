"""Lời giải tham khảo KAG-03 (Dạng B-F): Regression RMSLE, Time Series SMAPE và Submission Validator."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error, root_mean_squared_log_error
from sklearn.model_selection import KFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return float(100.0 * np.mean(2.0 * np.abs(y_pred - y_true) / denom))


def compare_housing_raw_vs_log1p(df_housing: pd.DataFrame) -> dict[str, float]:
    """Dạng F: Đối chứng Ridge trên mục tiêu gốc vs TransformedTargetRegressor(log1p) bằng 5-fold CV."""
    X = df_housing.drop(columns=["price_billion"])
    y = df_housing["price_billion"].to_numpy(dtype=np.float64)
    X_dev, _, y_dev, _ = train_test_split(X, y, test_size=0.20, random_state=SEED)
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    def eval_oof(use_log: bool) -> float:
        oof = np.zeros(len(X_dev), dtype=np.float64)
        for tr, va in kf.split(X_dev):
            prep = ColumnTransformer(
                [
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
                ]
            )
            reg = TransformedTargetRegressor(Ridge(alpha=1.0), func=np.log1p, inverse_func=np.expm1) if use_log else Ridge(alpha=1.0)
            pipe = Pipeline([("prep", prep), ("reg", reg)]).fit(X_dev.iloc[tr], y_dev[tr])
            oof[va] = np.clip(pipe.predict(X_dev.iloc[va]), 0.1, None)
        return round(float(root_mean_squared_log_error(y_dev, oof)), 4)

    return {"ridge_raw_rmsle": eval_oof(False), "ridge_log1p_rmsle": eval_oof(True)}


def fix_causal_ts_features_and_eval(df_sales: pd.DataFrame) -> dict[str, float]:
    """Dạng C: Sửa lỗi thiếu sort_values và thiếu shift(1) trước rolling rồi chấm 5-fold TimeSeriesSplit."""
    work = df_sales.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    work["lag_1"] = work["sales"].shift(1)
    work["lag_7"] = work["sales"].shift(7)
    work["roll_mean_7"] = work["sales"].shift(1).rolling(7).mean()
    work["dayofweek"] = work["date"].dt.dayofweek
    work = work.dropna().reset_index(drop=True)

    dev = work.iloc[:-90].reset_index(drop=True)
    cols = ["lag_1", "lag_7", "roll_mean_7", "dayofweek", "promo", "is_holiday", "temperature_c"]
    X_dev, y_dev = dev[cols], dev["sales"].to_numpy(dtype=np.float64)
    tscv = TimeSeriesSplit(n_splits=5)

    naive_smapes, ridge_smapes, ridge_rmses = [], [], []
    for tr, va in tscv.split(X_dev):
        naive_smapes.append(smape(y_dev[va], X_dev.iloc[va]["lag_7"].to_numpy()))
        pipe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]).fit(X_dev.iloc[tr], y_dev[tr])
        pred = np.clip(pipe.predict(X_dev.iloc[va]), 0.0, None)
        ridge_rmses.append(float(root_mean_squared_error(y_dev[va], pred)))
        ridge_smapes.append(smape(y_dev[va], pred))

    return {
        "naive_smape": round(float(np.mean(naive_smapes)), 4),
        "ridge_smape": round(float(np.mean(ridge_smapes)), 4),
        "ridge_rmse": round(float(np.mean(ridge_rmses)), 4),
    }


def validate_submission_schema(
    sub_df: pd.DataFrame,
    sample_sub: pd.DataFrame,
    id_col: str,
    target_col: str,
) -> dict[str, object]:
    """Dạng D: Kiểm tra schema submission, thứ tự ID, NaN/Inf và xuất CSV trong TemporaryDirectory."""
    if list(sub_df.columns) != list(sample_sub.columns):
        raise ValueError("Sai tên hoặc thứ tự cột.")
    if len(sub_df) != len(sample_sub):
        raise ValueError("Sai số dòng.")
    if not (sub_df[id_col].values == sample_sub[id_col].values).all():
        raise ValueError("Sai thứ tự cột ID.")
    vals = sub_df[target_col].to_numpy(dtype=np.float64)
    if np.isnan(vals).any() or np.isinf(vals).any() or np.any(vals < 0.0):
        raise ValueError("Giá trị dự đoán chứa NaN/Inf hoặc âm.")

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "submission.csv"
        sub_df.to_csv(out_path, index=False)
        reloaded = pd.read_csv(out_path)
        return {"rows": len(reloaded), "cols": list(reloaded.columns), "valid": True}


if __name__ == "__main__":
    df_h = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    df_s = pd.read_csv(ROOT / "datasets" / "retail_sales_daily.csv")
    print("EX1:", compare_housing_raw_vs_log1p(df_h))
    print("EX2:", fix_causal_ts_features_and_eval(df_s))
    sample = pd.DataFrame({"id": [1, 2, 3], "sales": [0.0, 0.0, 0.0]})
    sub = pd.DataFrame({"id": [1, 2, 3], "sales": [120.5, 145.0, 160.2]})
    print("EX3:", validate_submission_schema(sub, sample, "id", "sales"))
