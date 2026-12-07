"""ML-02: Làm sạch dữ liệu, xử lý missing/duplicates/outliers, ColumnTransformer và chống Data Leakage."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

SEED = 42
HOUSING_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
HOUSING_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"
REVIEWS_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
REVIEWS_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


def load_csv_portable(local_path: Path, fallback_url: str) -> pd.DataFrame:
    return pd.read_csv(local_path if local_path.exists() else fallback_url)


# === SNIPPET: cleaning_before_split | Làm sạch schema, kiểu dữ liệu và trùng lặp trước khi split ===
def clean_schema_and_duplicates(df_raw: pd.DataFrame, subset_cols: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Loại bản ghi thiếu nhãn, xóa dòng trùng lặp và chuẩn hóa kiểu dữ liệu (không rò rỉ)."""
    df = df_raw.copy()
    initial_rows = len(df)

    # Chuẩn hóa chuỗi (giữ nguyên np.nan thay vì pd.NA để tương thích SimpleImputer) và ép kiểu số an toàn
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else np.nan).astype(object)

    if "price_billion" in df.columns:
        df["price_billion"] = pd.to_numeric(df["price_billion"], errors="coerce")
        df = df.dropna(subset=["price_billion"])

    dup_count = int(df.duplicated(subset=subset_cols).sum())
    if dup_count > 0:
        df = df.drop_duplicates(subset=subset_cols, keep="first")

    stats = {
        "initial_rows": initial_rows,
        "duplicates_removed": dup_count,
        "clean_rows": len(df),
    }
    return df, stats


# === SNIPPET: column_transformer | ColumnTransformer cho biến số, thứ tự, danh định và xử lý ngoại lai ===
def build_housing_preprocessor(numeric_scaler=None) -> ColumnTransformer:
    """Đóng gói xử lý missing, scaling (StandardScaler/RobustScaler), OrdinalEncoder và OneHotEncoder."""
    if numeric_scaler is None:
        numeric_scaler = StandardScaler()

    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    ord_cols = ["condition"]
    nom_cols = ["district"]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", numeric_scaler),
        ]
    )
    ord_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ord",
                OrdinalEncoder(
                    categories=[["Can sua", "Trung binh", "Tot", "Moi"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    nom_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("ord", ord_pipe, ord_cols),
            ("nom", nom_pipe, nom_cols),
        ]
    )


def clip_outliers_train_only(
    X_train: pd.DataFrame, X_test: pd.DataFrame, cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float]]]:
    """Học ngưỡng IQR (1.5 * IQR) duy nhất trên X_train rồi clip cho cả X_train và X_test."""
    tr = X_train.copy()
    te = X_test.copy()
    fences: dict[str, tuple[float, float]] = {}
    for col in cols:
        q1 = float(tr[col].quantile(0.25))
        q3 = float(tr[col].quantile(0.75))
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        fences[col] = (round(low, 3), round(high, 3))
        tr[col] = tr[col].clip(lower=low, upper=high)
        te[col] = te[col].clip(lower=low, upper=high)
    return tr, te, fences


# === SNIPPET: anti_leakage | Tác động của Scaling lên KNN và bẫy Data Leakage ===
def run_scaling_and_leakage_demo(df_housing: pd.DataFrame) -> dict[str, float]:
    """Đo tác động của StandardScaler/RobustScaler trên KNN và mô phỏng bẫy leakage."""
    X = df_housing.drop(columns=["price_billion"])
    y = df_housing["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    # 1. KNN không scaling (chỉ imputer + OHE/Ordinal) vs có StandardScaler vs RobustScaler + Ridge
    prep_no_scale = build_housing_preprocessor(numeric_scaler="passthrough")
    knn_raw = Pipeline([("prep", prep_no_scale), ("model", KNeighborsRegressor(n_neighbors=7))]).fit(X_tr, y_tr)
    rmse_knn_raw = float(root_mean_squared_error(y_te, knn_raw.predict(X_te)))

    knn_std = Pipeline([("prep", build_housing_preprocessor(StandardScaler())), ("model", KNeighborsRegressor(n_neighbors=7))]).fit(X_tr, y_tr)
    rmse_knn_scaled = float(root_mean_squared_error(y_te, knn_std.predict(X_te)))

    # 2. So sánh StandardScaler vs RobustScaler kết hợp Ridge khi có ngoại lai nhà biệt thự
    ridge_std = Pipeline([("prep", build_housing_preprocessor(StandardScaler())), ("model", Ridge(alpha=1.0))]).fit(X_tr, y_tr)
    ridge_rob = Pipeline([("prep", build_housing_preprocessor(RobustScaler())), ("model", Ridge(alpha=1.0))]).fit(X_tr, y_tr)
    rmse_ridge_std = float(root_mean_squared_error(y_te, ridge_std.predict(X_te)))
    rmse_ridge_rob = float(root_mean_squared_error(y_te, ridge_rob.predict(X_te)))

    # 3. Thí nghiệm Data Leakage: 120 mẫu, 400 đặc trưng nhiễu hoàn toàn độc lập với y
    rng = np.random.default_rng(SEED)
    X_noise = rng.normal(0.0, 1.0, size=(120, 400))
    y_noise = rng.integers(0, 2, size=120)

    # Cách SAI: chọn top-10 cột tương quan trên toàn bộ dữ liệu trước khi chia tập
    X_c = X_noise - X_noise.mean(axis=0)
    y_c = y_noise - y_noise.mean()
    corrs = np.abs((X_c.T @ y_c) / (np.linalg.norm(X_c, axis=0) * np.linalg.norm(y_c) + 1e-12))
    top_leaky = np.argsort(corrs)[-10:]
    Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(X_noise[:, top_leaky], y_noise, test_size=0.3, random_state=SEED, stratify=y_noise)
    acc_leaky = float(accuracy_score(yl_te, LogisticRegression(random_state=SEED).fit(Xl_tr, yl_tr).predict(Xl_te)))

    # Cách ĐÚNG: tách train/test trước, chỉ chọn top-10 cột từ X_train
    Xn_tr, Xn_te, yn_tr, yn_te = train_test_split(X_noise, y_noise, test_size=0.3, random_state=SEED, stratify=y_noise)
    Xtr_c = Xn_tr - Xn_tr.mean(axis=0)
    ytr_c = yn_tr - yn_tr.mean()
    tr_corrs = np.abs((Xtr_c.T @ ytr_c) / (np.linalg.norm(Xtr_c, axis=0) * np.linalg.norm(ytr_c) + 1e-12))
    top_clean = np.argsort(tr_corrs)[-10:]
    acc_clean = float(accuracy_score(yn_te, LogisticRegression(random_state=SEED).fit(Xn_tr[:, top_clean], yn_tr).predict(Xn_te[:, top_clean])))

    return {
        "rmse_knn_raw": round(rmse_knn_raw, 4),
        "rmse_knn_scaled": round(rmse_knn_scaled, 4),
        "rmse_ridge_std": round(rmse_ridge_std, 4),
        "rmse_ridge_rob": round(rmse_ridge_rob, 4),
        "acc_noise_leaky": round(acc_leaky, 4),
        "acc_noise_clean": round(acc_clean, 4),
    }


def main() -> None:
    df_house = load_csv_portable(HOUSING_PATH, HOUSING_URL)
    df_reviews = load_csv_portable(REVIEWS_PATH, REVIEWS_URL)

    # 1. Kiểm tra làm sạch trước split (schema, missing, duplicates)
    df_house_clean, house_stats = clean_schema_and_duplicates(df_house)
    df_rev_clean, rev_stats = clean_schema_and_duplicates(df_reviews, subset_cols=["text", "rating"])

    print("=== 1. Làm sạch schema và trùng lặp trước split ===")
    print("housing_prices:", house_stats, "| Missing còn lại để xử lý trong Pipeline:", df_house_clean.isna().sum()[df_house_clean.isna().sum() > 0].to_dict())
    print("product_reviews_vi (trùng lặp theo text+rating):", rev_stats)

    # 2. Minh họa học ngưỡng IQR clip ngoại lai duy nhất trên Train
    X = df_house_clean.drop(columns=["price_billion"])
    y = df_house_clean["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
    X_tr_clip, X_te_clip, fences = clip_outliers_train_only(X_tr, X_te, ["area_m2"])
    print("\n=== 2. Ngưỡng IQR học trên X_train cho area_m2 ===")
    print(f"Fences (Train only): {fences['area_m2']} | Max trước clip: {X_tr['area_m2'].max()} -> sau clip: {X_tr_clip['area_m2'].max():.3f}")

    # 3. Kiểm chứng số cột đầu ra của ColumnTransformer và xử lý nhãn lạ
    prep = build_housing_preprocessor(StandardScaler())
    X_tr_proc = prep.fit_transform(X_tr)
    sample_unknown = X_te.iloc[[0]].copy()
    sample_unknown["district"] = "Quan 99"
    sample_unknown["condition"] = "Sieu moi"
    unknown_vec = prep.transform(sample_unknown)
    print("\n=== 3. ColumnTransformer (StandardScaler + OrdinalEncoder + OneHotEncoder) ===")
    print("Shape sau biến đổi:", X_tr_proc.shape, "| Số đặc trưng:", len(prep.get_feature_names_out()))
    print("Biến đổi mẫu có quận và tình trạng lạ không lỗi -> vector shape:", unknown_vec.shape)

    # 4. Tác động Scaling và Data Leakage
    metrics = run_scaling_and_leakage_demo(df_house_clean)
    print("\n=== 4. Kết quả thực nghiệm Scaling và chống Data Leakage ===")
    print(f"KNN (k=7) Test RMSE: không scale = {metrics['rmse_knn_raw']} vs có StandardScaler = {metrics['rmse_knn_scaled']}")
    print(f"Ridge Test RMSE: StandardScaler = {metrics['rmse_ridge_std']} vs RobustScaler = {metrics['rmse_ridge_rob']}")
    print(f"Dữ liệu nhiễu 400 cột: Leaky accuracy = {metrics['acc_noise_leaky']} vs Clean accuracy = {metrics['acc_noise_clean']}")


if __name__ == "__main__":
    main()
