"""FND-08: Exploratory Data Analysis (EDA) và trực quan hóa với matplotlib + seaborn trên housing_prices.csv."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"


# === SNIPPET: eda_summary | Đọc housing_prices.csv, thống kê phân phối và phát hiện ngoại lai IQR ===
def load_housing_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Đọc datasets/housing_prices.csv từ cục bộ hoặc fallback sang GitHub raw."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    return pd.read_csv(source)


def compute_iqr_outliers(series: pd.Series) -> dict[str, object]:
    """Tính Q1, Median, Q3, IQR và đếm số điểm ngoại lai theo ngưỡng Tukey 1.5 * IQR."""
    clean = series.dropna().to_numpy(dtype=np.float64)
    q1, median, q3 = np.percentile(clean, [25.0, 50.0, 75.0])
    iqr = float(q3 - q1)
    lower = float(q1 - 1.5 * iqr)
    upper = float(q3 + 1.5 * iqr)
    outliers = clean[(clean < lower) | (clean > upper)]
    return {
        "q1": round(float(q1), 3),
        "median": round(float(median), 3),
        "q3": round(float(q3), 3),
        "iqr": round(iqr, 3),
        "lower_fence": round(lower, 3),
        "upper_fence": round(upper, 3),
        "outlier_count": int(outliers.size),
        "outlier_max": round(float(np.max(outliers)), 3) if outliers.size > 0 else None,
    }


def summarize_housing_eda(df: pd.DataFrame) -> dict[str, object]:
    """Tổng hợp các chỉ số EDA cốt lõi trên bảng giá nhà."""
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor", "price_billion"]
    corr_with_price = df[num_cols].corr(numeric_only=True)["price_billion"].drop("price_billion").round(4)
    district_summary = (
        df.groupby("district")["price_billion"]
        .agg(["count", "mean", "median"])
        .sort_values("median", ascending=False)
        .round(3)
    )
    return {
        "shape": df.shape,
        "missing": df.isna().sum()[df.isna().sum() > 0].to_dict(),
        "skew_price": round(float(df["price_billion"].skew()), 4),
        "skew_area": round(float(df["area_m2"].skew()), 4),
        "price_iqr": compute_iqr_outliers(df["price_billion"]),
        "area_iqr": compute_iqr_outliers(df["area_m2"]),
        "corr_with_price": corr_with_price.to_dict(),
        "district_summary": district_summary,
    }


# === SNIPPET: matplotlib_plots | Vẽ Histogram và Scatter Plot bằng Matplotlib OO API ===
def create_matplotlib_eda_figure(df: pd.DataFrame) -> plt.Figure:
    """Vẽ Histogram phân phối giá nhà và Scatter diện tích vs giá nhà bằng matplotlib."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # 1. Histogram phân phối biến mục tiêu price_billion
    ax_hist = axes[0]
    prices = df["price_billion"].dropna().to_numpy()
    ax_hist.hist(prices, bins=20, color="#2563eb", edgecolor="#ffffff", alpha=0.85)
    ax_hist.axvline(float(np.mean(prices)), color="#dc2626", linestyle="--", linewidth=1.6, label="Trung bình")
    ax_hist.axvline(float(np.median(prices)), color="#16a34a", linestyle=":", linewidth=1.8, label="Trung vị")
    ax_hist.set_title("Phân phối giá nhà (Histogram)")
    ax_hist.set_xlabel("Giá nhà (tỷ đồng)")
    ax_hist.set_ylabel("Số lượng căn")
    ax_hist.legend()

    # 2. Scatter plot area_m2 vs price_billion kèm đường xu hướng tuyến tính
    ax_scat = axes[1]
    x = df["area_m2"].to_numpy()
    y = df["price_billion"].to_numpy()
    r_val = float(np.corrcoef(x, y)[0, 1])
    ax_scat.scatter(x, y, alpha=0.55, s=22, color="#0f766e", edgecolors="#ffffff", linewidths=0.3)
    slope, intercept = np.polyfit(x, y, deg=1)
    x_line = np.linspace(float(x.min()), float(x.max()), 60)
    ax_scat.plot(x_line, slope * x_line + intercept, color="#dc2626", linewidth=1.8, label=f"r = {r_val:.3f}")
    ax_scat.set_title("Diện tích và giá nhà (Scatter)")
    ax_scat.set_xlabel("Diện tích (m2)")
    ax_scat.set_ylabel("Giá nhà (tỷ đồng)")
    ax_scat.legend()

    fig.tight_layout()
    return fig


# === SNIPPET: seaborn_plots | Vẽ Boxplot theo quận và Heatmap tương quan bằng Seaborn ===
def create_seaborn_eda_figure(df: pd.DataFrame) -> plt.Figure:
    """Vẽ Boxplot theo quận và Heatmap tương quan các biến số bằng seaborn."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    order = df.groupby("district")["price_billion"].median().sort_values(ascending=False).index.tolist()
    sns.boxplot(data=df, x="district", y="price_billion", order=order, hue="district", legend=False, palette="Blues_r", ax=axes[0])
    axes[0].set_title("Phân phối giá nhà theo quận (Boxplot)")
    axes[0].set_xlabel("Quận")
    axes[0].set_ylabel("Giá nhà (tỷ đồng)")
    axes[0].tick_params(axis="x", rotation=20)

    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor", "price_billion"]
    corr_mat = df[num_cols].corr(numeric_only=True)
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1.0, vmax=1.0, square=True, ax=axes[1])
    axes[1].set_title("Ma trận tương quan Pearson (Heatmap)")

    fig.tight_layout()
    return fig


def main() -> None:
    df = load_housing_data()
    eda = summarize_housing_eda(df)

    print("=== 1. Tổng quan EDA trên datasets/housing_prices.csv ===")
    print("Shape:", eda["shape"], "| Cột thiếu dữ liệu:", eda["missing"])
    print(f"Độ lệch (skewness): price_billion = {eda['skew_price']}, area_m2 = {eda['skew_area']}")
    print("Ngoại lai price_billion (1.5*IQR):", eda["price_iqr"])
    print("Ngoại lai area_m2 (1.5*IQR):", eda["area_iqr"])

    print("\n=== 2. Tương quan Pearson với price_billion ===")
    for col, val in eda["corr_with_price"].items():  # type: ignore[union-attr]
        print(f"  {col:<14}: r = {val:+.4f}")

    print("\n=== 3. Giá nhà theo quận (sắp xếp theo trung vị) ===")
    print(eda["district_summary"].to_string())  # type: ignore[union-attr]

    # Tạo và đóng các Figure Matplotlib + Seaborn an toàn (không rò rỉ RAM)
    fig_mpl = create_matplotlib_eda_figure(df)
    fig_sns = create_seaborn_eda_figure(df)
    print(
        f"\n=== 4. Kiểm tra Figure trực quan ===\n"
        f"Matplotlib Axes: {len(fig_mpl.axes)} | Seaborn Axes (gồm colorbar): {len(fig_sns.axes)}"
    )
    plt.close(fig_mpl)
    plt.close(fig_sns)


if __name__ == "__main__":
    main()
