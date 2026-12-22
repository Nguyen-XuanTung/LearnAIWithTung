"""FND-03: pandas DataFrame, đọc ghi CSV, JSON và Parquet với pyarrow."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"


# === SNIPPET: io_formats | Đọc CSV và đối chiếu lưu trữ CSV, JSON, Parquet ===
def load_housing_dataframe(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Đọc housing_prices.csv từ thư mục cục bộ hoặc fallback sang GitHub raw."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    return pd.read_csv(source)


def benchmark_io_roundtrip(df: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Ghi và đọc lại DataFrame qua CSV, JSON Lines và Parquet để so sánh kích thước và schema."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        csv_file = tmp / "housing.csv"
        json_file = tmp / "housing.jsonl"
        pq_file = tmp / "housing.parquet"

        df.to_csv(csv_file, index=False)
        df.to_json(json_file, orient="records", lines=True, force_ascii=False)
        df.to_parquet(pq_file, engine="pyarrow", index=False)

        df_csv = pd.read_csv(csv_file)
        df_json = pd.read_json(json_file, lines=True)
        df_pq = pd.read_parquet(pq_file, engine="pyarrow")

        return {
            "csv": {
                "bytes": csv_file.stat().st_size,
                "shape": df_csv.shape,
                "floor_dtype": str(df_csv["floor"].dtype),
            },
            "json": {
                "bytes": json_file.stat().st_size,
                "shape": df_json.shape,
                "floor_dtype": str(df_json["floor"].dtype),
            },
            "parquet": {
                "bytes": pq_file.stat().st_size,
                "shape": df_pq.shape,
                "floor_dtype": str(df_pq["floor"].dtype),
            },
        }


# === SNIPPET: csv_types | CSV chỉ lưu chữ, pandas đoán lại kiểu khi đọc ===
def roundtrip_codes() -> dict[str, pd.DataFrame]:
    """Ghi mã căn có số 0 đầu và ngày bán ra CSV, Parquet rồi đọc lại."""
    df = pd.DataFrame(
        {
            "ma_can": ["007", "012"],
            "ngay_ban": pd.to_datetime(["2024-03-01", "2024-03-15"]),
        }
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_file = Path(tmp_dir) / "codes.csv"
        pq_file = Path(tmp_dir) / "codes.parquet"
        df.to_csv(csv_file, index=False)
        df.to_parquet(pq_file, engine="pyarrow", index=False)
        return {
            "csv": pd.read_csv(csv_file),
            "parquet": pd.read_parquet(pq_file, engine="pyarrow"),
            "csv_typed": pd.read_csv(
                csv_file,
                dtype={"ma_can": str},
                parse_dates=["ngay_ban"],
            ),
        }


# === SNIPPET: clean_merge | Lọc .loc/.iloc, điền khuyết theo nhóm và merge bảng ===
def enrich_housing_with_districts(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng tổng hợp theo quận và ghép bảng thông tin vùng mà không làm thay đổi df_raw."""
    df = df_raw.dropna(subset=["price_billion"]).copy()

    # Điền khuyết minh họa ở bước EDA bằng trung vị từng quận; luôn dùng .copy() để tránh sửa bản gốc
    for col in ("distance_km", "house_age"):
        group_med = df.groupby("district")[col].transform("median")
        df[col] = df[col].fillna(group_med)
    df.loc[df["condition"].isna(), "condition"] = "Trung binh"

    # Tạo đặc trưng tỷ lệ giá trên mỗi m2 (triệu VND / m2)
    df["price_per_m2_million"] = ((df["price_billion"] * 1000.0) / df["area_m2"]).round(2)

    district_zone = pd.DataFrame(
        {
            "district": ["Quan 1", "Quan 3", "Binh Thanh", "Quan 7", "Thu Duc", "Go Vap"],
            "zone": ["Trung tam", "Trung tam", "Can trung tam", "Nam Sai Gon", "Khu Dong", "Khu Bac"],
        }
    )
    return pd.merge(df, district_zone, on="district", how="left")


# === SNIPPET: to_numpy | Chuyển đổi sang ma trận NumPy và đối chiếu ddof ===
def extract_numeric_arrays(df_clean: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Trích xuất ma trận đặc trưng số X (n, d) và vector mục tiêu y (n,) sạch NaN."""
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    X = df_clean[num_cols].to_numpy(dtype=np.float64)
    y = df_clean["price_billion"].to_numpy(dtype=np.float64)
    if np.isnan(X).any() or np.isnan(y).any():
        raise ValueError("Dữ liệu xuất sang NumPy vẫn còn giá trị NaN.")
    return X, y


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    df_raw = load_housing_dataframe()
    print("=== 1. Khám phá bảng housing_prices.csv ===")
    print("Shape:", df_raw.shape, "| Số ô thiếu theo cột:", df_raw.isna().sum()[df_raw.isna().sum() > 0].to_dict())

    print("\n=== 2. So sánh I/O: CSV vs JSON Lines vs Parquet (pyarrow) ===")
    io_stats = benchmark_io_roundtrip(df_raw)
    for fmt, info in io_stats.items():
        print(
            f"  {fmt:<8}: size = {info['bytes']:>6} bytes | shape = {info['shape']} | floor_dtype = {info['floor_dtype']}"
        )

    back = roundtrip_codes()
    is_date = {k: pd.api.types.is_datetime64_any_dtype(v["ngay_ban"]) for k, v in back.items()}
    print("\nma_can sau CSV:", back["csv"]["ma_can"].tolist())
    print("ma_can sau Parquet:", back["parquet"]["ma_can"].tolist())
    print("ma_can sau CSV có dtype=str:", back["csv_typed"]["ma_can"].tolist())
    print(f"ngay_ban còn là ngày? CSV: {is_date['csv']} | Parquet: {is_date['parquet']}")
    print(f"ngay_ban với parse_dates: {is_date['csv_typed']}")

    # Đối chiếu .iloc (nửa mở) vs .loc (đóng cả hai đầu)
    print("\n=== 3. Đối chiếu .iloc[0:2] và .loc[0:2] ===")
    print("iloc[0:2] số dòng:", len(df_raw.iloc[0:2]), "| loc[0:2] số dòng:", len(df_raw.loc[0:2]))

    df_enriched = enrich_housing_with_districts(df_raw)
    summary = (
        df_enriched.groupby("zone")[["price_billion", "price_per_m2_million"]]
        .agg(["count", "mean", "median"])
        .round(2)
    )
    print("\n=== 4. Thống kê giá nhà theo vùng (groupby + merge) ===")
    print(summary.to_string())

    # Đối chiếu ddof=1 mặc định của pandas với ddof=0 của NumPy
    area_pd_std = round(float(df_enriched["area_m2"].std()), 4)
    area_np_std = round(float(np.std(df_enriched["area_m2"].to_numpy(), ddof=0)), 4)
    X, y = extract_numeric_arrays(df_enriched)
    print("\n=== 5. Xuất ma trận NumPy và đối chiếu ddof ===")
    print(f"X shape: {X.shape}, dtype: {X.dtype} | y shape: {y.shape}, dtype: {y.dtype}")
    print(f"area_m2 std: pandas(ddof=1) = {area_pd_std} vs numpy(ddof=0) = {area_np_std}")


if __name__ == "__main__":
    main()
