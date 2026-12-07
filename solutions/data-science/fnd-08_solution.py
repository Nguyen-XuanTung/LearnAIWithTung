"""Lời giải bài tập FND-08: EDA và trực quan hóa dữ liệu."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def analyze_eda_plot_snippet() -> dict[str, object]:
    return {
        "closes_figure": True,
        "uses_numeric_only": True,
        "heatmap_vmin_vmax": "(-1, 1)",
        "iqr_multiplier": 1.5,
    }


def summarize_col_eda(df: pd.DataFrame, col: str) -> dict[str, float | int]:
    clean = df[col].dropna().to_numpy(dtype=np.float64)
    q1, q3 = np.percentile(clean, [25.0, 75.0])
    upper_fence = float(q3 + 1.5 * (q3 - q1))
    outlier_count = int((clean > upper_fence).sum())
    corr = float(df[col].corr(df["price_billion"]))
    return {
        "upper_fence": round(upper_fence, 3),
        "outlier_count": outlier_count,
        "corr_with_price": round(corr, 4),
    }


def eda_churn_report(df: pd.DataFrame) -> dict[str, object]:
    ugb = df["usage_gb"].dropna().to_numpy(dtype=np.float64)
    q1, q3 = np.percentile(ugb, [25.0, 75.0])
    upper_fence = float(q3 + 1.5 * (q3 - q1))
    corrs = df.corr(numeric_only=True)["churn"].drop("churn").abs().sort_values(ascending=False)
    return {
        "churn_rate": round(float(df["churn"].mean()), 4),
        "usage_gb_outliers": int((ugb > upper_fence).sum()),
        "top_abs_corr_col": str(corrs.index[0]),
        "top_abs_corr_val": round(float(corrs.iloc[0]), 4),
    }


if __name__ == "__main__":
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")

    ex1 = analyze_eda_plot_snippet()
    ex2 = summarize_col_eda(df_house, "area_m2")
    ex3 = eda_churn_report(df_churn)

    assert ex1 == {
        "closes_figure": True,
        "uses_numeric_only": True,
        "heatmap_vmin_vmax": "(-1, 1)",
        "iqr_multiplier": 1.5,
    }
    assert ex2 == {"upper_fence": 139.363, "outlier_count": 8, "corr_with_price": 0.8255}
    assert ex3 == {
        "churn_rate": 0.265,
        "usage_gb_outliers": 17,
        "top_abs_corr_col": "support_tickets",
        "top_abs_corr_val": 0.3848,
    }

    print("EX1:", ex1)
    print("EX2:", ex2)
    print("EX3:", ex3)
