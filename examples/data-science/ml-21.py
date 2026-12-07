"""ML-21: Feature Engineering (tỷ lệ, thời gian, OOF Target Encoding) và Permutation Importance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

SEED = 42
HOUSING_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
HOUSING_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"
RETAIL_PATH = Path(__file__).resolve().parents[2] / "datasets" / "retail_sales_daily.csv"
RETAIL_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/retail_sales_daily.csv"


def load_csv(local_path: Path, url: str) -> pd.DataFrame:
    return pd.read_csv(local_path if local_path.exists() else url)


# === SNIPPET: ratio_and_time_fe | Tạo đặc trưng tỷ lệ nghiệp vụ và thời gian chu kỳ ===
def add_housing_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo đặc trưng tỷ lệ và phi tuyến theo từng dòng mà không chạm vào price_billion."""
    out = df.copy()
    out["total_rooms"] = out["bedrooms"] + out["bathrooms"]
    out["area_per_room"] = out["area_m2"] / np.maximum(out["bedrooms"], 1)
    out["log_area"] = np.log1p(out["area_m2"])
    out["center_proximity"] = 1.0 / (1.0 + out["distance_km"])
    return out


def evaluate_retail_time_features(df_retail: pd.DataFrame) -> dict[str, float]:
    """So sánh Ridge dự đoán doanh số bán lẻ trước và sau khi tạo đặc trưng cuối tuần + chu kỳ ngày trong tuần."""
    work = df_retail.copy()
    dt = pd.to_datetime(work["date"])
    work["dayofweek"] = dt.dt.dayofweek
    work["is_weekend"] = (work["dayofweek"] >= 5).astype(int)
    work["sin_dow"] = np.sin(2.0 * np.pi * work["dayofweek"] / 7.0)
    work["cos_dow"] = np.cos(2.0 * np.pi * work["dayofweek"] / 7.0)

    y = work["sales"]
    # Tách theo thời gian: 80% ngày đầu làm Train, 20% ngày cuối làm Test
    split_idx = int(len(work) * 0.80)
    raw_cols = ["promo", "is_holiday", "temperature_c"]
    fe_cols = ["promo", "is_holiday", "temperature_c", "is_weekend", "sin_dow", "cos_dow"]

    pipe_raw = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    pipe_raw.fit(work.iloc[:split_idx][raw_cols], y.iloc[:split_idx])
    rmse_raw = float(root_mean_squared_error(y.iloc[split_idx:], pipe_raw.predict(work.iloc[split_idx:][raw_cols])))

    pipe_fe = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    pipe_fe.fit(work.iloc[:split_idx][fe_cols], y.iloc[:split_idx])
    rmse_fe = float(root_mean_squared_error(y.iloc[split_idx:], pipe_fe.predict(work.iloc[split_idx:][fe_cols])))

    return {
        "retail_rmse_raw": round(rmse_raw, 4),
        "retail_rmse_time_fe": round(rmse_fe, 4),
    }


# === SNIPPET: oof_target_encoding | So sánh Naive Target Encoding rò rỉ với sklearn TargetEncoder OOF ===
def compare_target_encoding_leakage(df_housing: pd.DataFrame) -> dict[str, float]:
    """Thêm cột ID giả có 120 nhãn ngẫu nhiên để phơi bày bẫy Naive TE vs OOF TargetEncoder."""
    rng = np.random.default_rng(SEED)
    work = df_housing.copy()
    work["listing_tag"] = [f"TAG_{k:03d}" for k in rng.integers(0, 120, size=len(work))]

    X = work.drop(columns=["price_billion"])
    y = work["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=SEED)

    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition", "listing_tag"]

    # 1. Cách SAI (Naive In-Fold TE): tính trung bình price_billion theo từng nhãn trực tiếp trên X_tr rồi dùng luôn
    X_tr_naive = X_tr.copy()
    X_te_naive = X_te.copy()
    global_mean = float(y_tr.mean())
    for col in cat_cols:
        col_map = y_tr.groupby(X_tr[col].fillna("MISSING")).mean().to_dict()
        X_tr_naive[col] = X_tr[col].fillna("MISSING").map(col_map).fillna(global_mean)
        X_te_naive[col] = X_te[col].fillna("MISSING").map(col_map).fillna(global_mean)

    imp_naive = SimpleImputer(strategy="median")
    rf_naive = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=SEED)
    rf_naive.fit(imp_naive.fit_transform(X_tr_naive[num_cols + cat_cols]), y_tr)
    train_rmse_naive = float(root_mean_squared_error(y_tr, rf_naive.predict(imp_naive.transform(X_tr_naive[num_cols + cat_cols]))))
    test_rmse_naive = float(root_mean_squared_error(y_te, rf_naive.predict(imp_naive.transform(X_te_naive[num_cols + cat_cols]))))

    # 2. Cách ĐÚNG: sklearn.preprocessing.TargetEncoder (cross-fitting OOF nội bộ 5 fold + smoothing)
    prep_oof = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("te", TargetEncoder(cv=5, smooth="auto", target_type="continuous", random_state=SEED))]), cat_cols),
        ]
    )
    pipe_oof = Pipeline([("prep", prep_oof), ("rf", RandomForestRegressor(n_estimators=80, max_depth=8, random_state=SEED))])
    pipe_oof.fit(X_tr, y_tr)
    train_rmse_oof = float(root_mean_squared_error(y_tr, pipe_oof.predict(X_tr)))
    test_rmse_oof = float(root_mean_squared_error(y_te, pipe_oof.predict(X_te)))

    # 3. Đối chiếu với OneHotEncoder trên cột gốc (không có listing_tag)
    prep_ohe = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ["district", "condition"]),
        ]
    )
    pipe_ohe = Pipeline([("prep", prep_ohe), ("reg", Ridge(alpha=1.0))]).fit(X_tr, y_tr)
    test_rmse_ridge_ohe = float(root_mean_squared_error(y_te, pipe_ohe.predict(X_te)))

    return {
        "train_rmse_naive": round(train_rmse_naive, 4),
        "test_rmse_naive": round(test_rmse_naive, 4),
        "train_rmse_oof": round(train_rmse_oof, 4),
        "test_rmse_oof": round(test_rmse_oof, 4),
        "test_rmse_ridge_ohe": round(test_rmse_ridge_ohe, 4),
    }


# === SNIPPET: permutation_selection | Chọn đặc trưng bằng Permutation Importance trên validation sạch ===
def run_feature_selection_permutation(df_housing: pd.DataFrame) -> dict[str, object]:
    """Đánh giá feature engineering mới và dùng permutation_importance để lọc đặc trưng nhiễu."""
    rng = np.random.default_rng(SEED)
    work = add_housing_domain_features(df_housing)
    work["noise_feature"] = rng.normal(0.0, 1.0, size=len(work))

    X = work.drop(columns=["price_billion"])
    y = work["price_billion"]
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.25, random_state=SEED)

    num_all = [
        "area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor",
        "total_rooms", "area_per_room", "log_area", "center_proximity", "noise_feature",
    ]
    cat_cols = ["district", "condition"]

    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_all),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    rf_pipe = Pipeline([("prep", prep), ("rf", RandomForestRegressor(n_estimators=120, max_depth=10, random_state=SEED))])
    rf_pipe.fit(X_tr, y_tr)

    val_rmse_all = float(root_mean_squared_error(y_val, rf_pipe.predict(X_val)))
    val_r2_all = float(r2_score(y_val, rf_pipe.predict(X_val)))

    # Permutation Importance xáo trộn từng cột gốc của X_val
    perm = permutation_importance(
        rf_pipe, X_val, y_val, scoring="neg_root_mean_squared_error", n_repeats=10, random_state=SEED
    )
    importance_tbl = pd.DataFrame(
        {
            "feature": X_val.columns,
            "pi_mean": np.round(perm.importances_mean, 4),
            "pi_std": np.round(perm.importances_std, 4),
        }
    ).sort_values("pi_mean", ascending=False)

    # Đối chiếu 5-fold CV của Ridge khi dùng biến gốc vs thêm log_area + center_proximity
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    base_num = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    fe_num = base_num + ["log_area", "center_proximity", "area_per_room"]

    def cv_ridge_rmse(cols: list[str]) -> float:
        p = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        m = Pipeline([("prep", p), ("reg", Ridge(alpha=1.0))])
        return round(float(-cross_val_score(m, X, y, cv=cv, scoring="neg_root_mean_squared_error").mean()), 4)

    return {
        "val_rmse_rf_all": round(val_rmse_all, 4),
        "val_r2_rf_all": round(val_r2_all, 4),
        "importance_table": importance_tbl,
        "ridge_cv_rmse_base": cv_ridge_rmse(base_num),
        "ridge_cv_rmse_fe": cv_ridge_rmse(fe_num),
    }


def main() -> None:
    df_housing = load_csv(HOUSING_PATH, HOUSING_URL)
    df_retail = load_csv(RETAIL_PATH, RETAIL_URL)

    print("=== 1. Feature Engineering thời gian & chu kỳ (retail_sales_daily.csv) ===")
    retail_res = evaluate_retail_time_features(df_retail)
    print(f"Test RMSE (chỉ promo, holiday, temp): {retail_res['retail_rmse_raw']} -> (thêm is_weekend + sin/cos ngày trong tuần): {retail_res['retail_rmse_time_fe']}")

    print("\n=== 2. Target Encoding: Naive In-Fold (rò rỉ) vs sklearn TargetEncoder (OOF) ===")
    te_res = compare_target_encoding_leakage(df_housing)
    print(f"Naive In-Fold TE | Train RMSE = {te_res['train_rmse_naive']} | Test RMSE = {te_res['test_rmse_naive']}")
    print(f"OOF TargetEncoder| Train RMSE = {te_res['train_rmse_oof']} | Test RMSE = {te_res['test_rmse_oof']}")
    print(f"Ridge + OneHot   | Test RMSE  = {te_res['test_rmse_ridge_ohe']}")

    print("\n=== 3. Feature Selection với Permutation Importance (Validation sạch) ===")
    fs_res = run_feature_selection_permutation(df_housing)
    print(f"RF (đủ cột + noise) Val RMSE = {fs_res['val_rmse_rf_all']} | Val R^2 = {fs_res['val_r2_rf_all']}")
    print(fs_res["importance_table"].to_string(index=False))  # type: ignore[union-attr]
    print(
        f"\nĐối chiếu 5-fold CV Ridge: Base RMSE = {fs_res['ridge_cv_rmse_base']} -> "
        f"Sau thêm log_area + center_proximity + area_per_room RMSE = {fs_res['ridge_cv_rmse_fe']}"
    )


if __name__ == "__main__":
    main()
