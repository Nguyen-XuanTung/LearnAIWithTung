"""Lời giải bài tập FND-03: Tiền xử lý dữ liệu bất động sản bằng Pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd


def prepare_housing_features(
    df_listings: pd.DataFrame,
    df_districts: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Lọc bản ghi thiếu mục tiêu, điền khuyết đặc trưng theo quận, ghép bảng và trả về (merged, X, y)."""
    if df_listings.empty:
        raise ValueError("Bảng tin đăng bất động sản không được rỗng.")

    # Loại bỏ hàng thiếu biến mục tiêu y (price_billion) thay vì điền khuyết nhãn
    df = df_listings.dropna(subset=["price_billion"]).copy()
    if df.empty:
        raise ValueError("Không còn bản ghi hợp lệ sau khi loại bỏ hàng thiếu price_billion.")

    # Điền khuyết đặc trưng diện tích theo trung vị từng quận; dự phòng trung vị toàn cục nếu cả quận đều NaN
    group_medians = df.groupby("district")["area_m2"].transform("median")
    df["area_m2"] = df["area_m2"].fillna(group_medians)
    if df["area_m2"].isna().any():
        df["area_m2"] = df["area_m2"].fillna(df["area_m2"].median())

    merged = pd.merge(df, df_districts, on="district", how="left")
    merged["area_per_room"] = (merged["area_m2"] / merged["rooms"]).round(4)

    X = merged[["area_m2", "rooms", "center_distance_km", "area_per_room"]].to_numpy(
        dtype=np.float64
    )
    y = merged["price_billion"].to_numpy(dtype=np.float64)
    return merged, X, y


if __name__ == "__main__":
    sample_listings = pd.DataFrame(
        {
            "listing_id": ["L01", "L02", "L03", "L04", "L05"],
            "district": ["D1", "D1", "D2", "D2", "D2"],
            "area_m2": [50.0, 65.0, 60.0, np.nan, 80.0],
            "rooms": [2, 2, 2, 2, 4],
            "price_billion": [4.5, np.nan, 3.6, 4.2, 5.6],
        }
    )
    sample_districts = pd.DataFrame(
        {
            "district": ["D1", "D2"],
            "center_distance_km": [1.5, 6.0],
        }
    )
    merged_df, X_mat, y_vec = prepare_housing_features(sample_listings, sample_districts)
    print("Merged columns:", list(merged_df.columns))
    print("X shape:", X_mat.shape, "y shape:", y_vec.shape)
    print("X first three rows:", X_mat[:3].tolist())
    print("y:", y_vec.tolist())
