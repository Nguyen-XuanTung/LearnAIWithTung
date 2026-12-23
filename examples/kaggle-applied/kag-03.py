"""KAG-03: Case Study Regression và Time Series kèm Submission Pipeline."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error, root_mean_squared_log_error
from sklearn.model_selection import KFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
HOUSE_PATH = ROOT / "datasets" / "housing_prices.csv"
SALES_PATH = ROOT / "datasets" / "retail_sales_daily.csv"
GITHUB_BASE = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets"


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tính Symmetric Mean Absolute Percentage Error (SMAPE %)."""
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return float(100.0 * np.mean(2.0 * np.abs(y_pred - y_true) / denom))


# === SNIPPET: regression_rmsle_oof | Case study Regression căn chỉnh mục tiêu RMSLE với log1p ===
def run_housing_rmsle_case() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Giải bài toán Regression trên housing_prices.csv theo đúng metric RMSLE."""
    src = HOUSE_PATH if HOUSE_PATH.exists() else f"{GITHUB_BASE}/housing_prices.csv"
    df = pd.read_csv(src)
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"].to_numpy(dtype=np.float64)

    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]

    def make_pipe(est, use_log_target: bool):
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        reg = TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1) if use_log_target else est
        return Pipeline([("prep", prep), ("reg", reg)])

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = [
        ("Ridge_raw", lambda: make_pipe(Ridge(alpha=1.0), False)),
        ("Ridge_log1p", lambda: make_pipe(Ridge(alpha=1.0), True)),
        ("LGBM_raw", lambda: make_pipe(lgb.LGBMRegressor(n_estimators=90, learning_rate=0.05, max_depth=4, num_leaves=15, random_state=SEED, n_jobs=2, verbose=-1), False)),
        ("LGBM_log1p", lambda: make_pipe(lgb.LGBMRegressor(n_estimators=90, learning_rate=0.05, max_depth=4, num_leaves=15, random_state=SEED, n_jobs=2, verbose=-1), True)),
    ]

    rows = []
    oof_dict: dict[str, np.ndarray] = {}
    test_dict: dict[str, np.ndarray] = {}
    for name, factory in candidates:
        oof = np.zeros(len(X_dev), dtype=np.float64)
        test_pred = np.zeros(len(X_test), dtype=np.float64)
        for tr_idx, va_idx in kf.split(X_dev):
            m = factory().fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            oof[va_idx] = np.clip(m.predict(X_dev.iloc[va_idx]), 0.1, None)
            test_pred += np.clip(m.predict(X_test), 0.1, None) / 5.0
        oof_dict[name] = oof
        test_dict[name] = test_pred
        rows.append(
            {
                "model": name,
                "oof_rmse": round(float(root_mean_squared_error(y_dev, oof)), 4),
                "oof_rmsle": round(float(root_mean_squared_log_error(y_dev, oof)), 4),
                "test_rmsle": round(float(root_mean_squared_log_error(y_test, test_pred)), 4),
            }
        )

    blend_oof = 0.5 * oof_dict["Ridge_log1p"] + 0.5 * oof_dict["LGBM_log1p"]
    blend_test = 0.5 * test_dict["Ridge_log1p"] + 0.5 * test_dict["LGBM_log1p"]
    rows.append(
        {
            "model": "Blend_50_50_log1p",
            "oof_rmse": round(float(root_mean_squared_error(y_dev, blend_oof)), 4),
            "oof_rmsle": round(float(root_mean_squared_log_error(y_dev, blend_oof)), 4),
            "test_rmsle": round(float(root_mean_squared_log_error(y_test, blend_test)), 4),
        }
    )

    test_dict["Blend_50_50_log1p"] = blend_test
    # Nộp mô hình có OOF RMSLE thấp nhất, không nộp theo thói quen
    best = min(rows, key=lambda r: r["oof_rmsle"])["model"]
    sample_sub = pd.DataFrame({"id": np.arange(len(X_test)), "price_billion": 0.0})
    sub_df = pd.DataFrame({"id": np.arange(len(X_test)), "price_billion": np.round(test_dict[best], 4)})
    return pd.DataFrame(rows), sample_sub, sub_df, best


# === SNIPPET: timeseries_causal_features | Tạo đặc trưng Time Series nhân quả và đánh giá TimeSeriesSplit ===
def build_causal_sales_features(df_sales: pd.DataFrame) -> pd.DataFrame:
    """Sắp xếp theo ngày và tạo đặc trưng trễ/rolling với shift(1) chống look-ahead bias."""
    work = df_sales.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)

    s = work["sales"]
    for lag in (1, 2, 7, 14):
        work[f"lag_{lag}"] = s.shift(lag)
    work["roll_mean_7"] = s.shift(1).rolling(7).mean()
    work["roll_std_7"] = s.shift(1).rolling(7).std()
    work["roll_mean_28"] = s.shift(1).rolling(28).mean()
    work["dayofweek"] = work["date"].dt.dayofweek
    work["is_weekend"] = (work["dayofweek"] >= 5).astype(int)
    work["month"] = work["date"].dt.month
    return work.dropna().reset_index(drop=True)


def run_timeseries_case() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đánh giá mô hình dự báo chuỗi thời gian bán lẻ bằng TimeSeriesSplit và sinh submission."""
    src = SALES_PATH if SALES_PATH.exists() else f"{GITHUB_BASE}/retail_sales_daily.csv"
    raw = pd.read_csv(src)
    feat_df = build_causal_sales_features(raw)

    feature_cols = [
        "lag_1", "lag_2", "lag_7", "lag_14",
        "roll_mean_7", "roll_std_7", "roll_mean_28",
        "dayofweek", "is_weekend", "month", "promo", "is_holiday", "temperature_c",
    ]
    # Tách theo thời gian: 90 ngày cuối làm tập Test cuộc thi
    dev_df = feat_df.iloc[:-90].reset_index(drop=True)
    test_df = feat_df.iloc[-90:].reset_index(drop=True)

    X_dev, y_dev = dev_df[feature_cols], dev_df["sales"].to_numpy(dtype=np.float64)
    X_test, y_test = test_df[feature_cols], test_df["sales"].to_numpy(dtype=np.float64)

    tscv = TimeSeriesSplit(n_splits=5)
    models = {
        "SeasonalNaive(lag_7)": None,
        "Ridge": lambda: Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]),
        "LGBMRegressor": lambda: lgb.LGBMRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=4, num_leaves=15, random_state=SEED, n_jobs=2, verbose=-1
        ),
    }

    rows = []
    final_preds: dict[str, np.ndarray] = {}
    for name, factory in models.items():
        fold_rmse, fold_smape = [], []
        for tr_idx, va_idx in tscv.split(X_dev):
            if factory is None:
                pred = X_dev.iloc[va_idx]["lag_7"].to_numpy(dtype=np.float64)
            else:
                m = factory().fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
                pred = np.clip(m.predict(X_dev.iloc[va_idx]), 0.0, None)
            fold_rmse.append(float(root_mean_squared_error(y_dev[va_idx], pred)))
            fold_smape.append(smape(y_dev[va_idx], pred))

        if factory is None:
            t_pred = X_test["lag_7"].to_numpy(dtype=np.float64)
        else:
            full_m = factory().fit(X_dev, y_dev)
            t_pred = np.clip(full_m.predict(X_test), 0.0, None)
        final_preds[name] = t_pred
        rows.append(
            {
                "model": name,
                "tscv_rmse": round(float(np.mean(fold_rmse)), 4),
                "tscv_smape": round(float(np.mean(fold_smape)), 4),
                "test_rmse": round(float(root_mean_squared_error(y_test, t_pred)), 4),
                "test_smape": round(smape(y_test, t_pred), 4),
            }
        )

    ts_sample_sub = pd.DataFrame({"date": test_df["date"].dt.strftime("%Y-%m-%d"), "sales": 0.0})
    ts_sub = pd.DataFrame({"date": test_df["date"].dt.strftime("%Y-%m-%d"), "sales": np.round(final_preds["Ridge"], 2)})
    return pd.DataFrame(rows), ts_sample_sub, ts_sub


# === SNIPPET: submission_pipeline_validator | Kiểm tra schema, thứ tự ID và xuất file submission.csv ===
def validate_and_export_submission(
    sub_df: pd.DataFrame,
    sample_sub: pd.DataFrame,
    id_col: str,
    target_col: str,
    out_path: Path,
    min_val: float = 0.0,
) -> dict[str, object]:
    """Kiểm tra chặt chẽ schema, NaN/Inf, thứ tự ID trước khi ghi submission.csv."""
    if list(sub_df.columns) != list(sample_sub.columns):
        raise ValueError(f"Sai tên hoặc thứ tự cột: {list(sub_df.columns)} != {list(sample_sub.columns)}")
    if len(sub_df) != len(sample_sub):
        raise ValueError(f"Sai số dòng: {len(sub_df)} != {len(sample_sub)}")
    if not (sub_df[id_col].values == sample_sub[id_col].values).all():
        raise ValueError("Thứ tự hoặc giá trị cột ID không khớp sample_submission.")
    vals = sub_df[target_col].to_numpy(dtype=np.float64)
    if np.isnan(vals).any() or np.isinf(vals).any():
        raise ValueError("Submission chứa giá trị NaN hoặc Inf.")
    if np.any(vals < min_val):
        raise ValueError(f"Submission chứa giá trị nhỏ hơn ngưỡng hợp lệ {min_val}.")

    sub_df.to_csv(out_path, index=False)
    reloaded = pd.read_csv(out_path)
    return {
        "file": out_path.name,
        "rows": len(reloaded),
        "cols": list(reloaded.columns),
        "min_pred": round(float(reloaded[target_col].min()), 4),
        "max_pred": round(float(reloaded[target_col].max()), 4),
        "mean_pred": round(float(reloaded[target_col].mean()), 4),
        "valid": True,
    }


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    print("=== 1. CASE STUDY REGRESSION (HOUSING PRICES - RMSLE) ===")
    reg_df, reg_sample, reg_sub, reg_best = run_housing_rmsle_case()
    print(reg_df.to_string(index=False))
    print(f"Nộp theo OOF RMSLE thấp nhất: {reg_best}")

    print("\n=== 2. CASE STUDY TIME SERIES (RETAIL SALES - TIMESERIESSPLIT) ===")
    ts_df, ts_sample, ts_sub = run_timeseries_case()
    print(ts_df.to_string(index=False))

    print("\n=== 3. SUBMISSION PIPELINE VALIDATOR ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        reg_report = validate_and_export_submission(
            reg_sub, reg_sample, id_col="id", target_col="price_billion", out_path=tmp / "sub_housing.csv", min_val=0.1
        )
        ts_report = validate_and_export_submission(
            ts_sub, ts_sample, id_col="date", target_col="sales", out_path=tmp / "sub_sales.csv", min_val=0.0
        )
        for rep in (reg_report, ts_report):
            print(f"{rep['file']}: {rep['rows']} dòng, cột {', '.join(rep['cols'])}")
            print(f"  dự đoán từ {rep['min_pred']} tới {rep['max_pred']}, valid={rep['valid']}")
        shuffled = reg_sub.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        try:
            validate_and_export_submission(
                shuffled, reg_sample, id_col="id", target_col="price_billion", out_path=tmp / "sub_bad.csv", min_val=0.1
            )
        except ValueError as err:
            print(f"Bản nộp bị xáo dòng: {err}")
        print("File đã ghi:", sorted(f.name for f in tmp.iterdir()))


if __name__ == "__main__":
    main()
