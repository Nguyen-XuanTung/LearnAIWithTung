"""Lời giải bài tập FND-08: Tóm tắt phân phối, phát hiện ngoại lai IQR và tương quan Pearson."""

from __future__ import annotations

import numpy as np
import pandas as pd


def eda_numeric_summary(
    data: pd.DataFrame,
    col_x: str,
    col_y: str,
    bins: int = 4,
) -> dict[str, object]:
    """Tóm tắt histogram, tứ phân vị, ngoại lai IQR của col_x và tương quan Pearson với col_y."""
    if data.empty:
        raise ValueError("Bảng dữ liệu đầu vào không được rỗng.")
    if col_x not in data.columns or col_y not in data.columns:
        raise ValueError(f"Thiếu cột '{col_x}' hoặc '{col_y}' trong DataFrame.")
    if bins < 1:
        raise ValueError("Số khoảng bins phải lớn hơn hoặc bằng 1.")

    clean_df = data[[col_x, col_y]].dropna().copy()
    if len(clean_df) < 2:
        raise ValueError("Cần ít nhất 2 hàng hợp lệ sau khi loại bỏ giá trị thiếu.")

    x = clean_df.iloc[:, 0].to_numpy(dtype=np.float64)
    y = clean_df.iloc[:, 1].to_numpy(dtype=np.float64)

    counts, edges = np.histogram(x, bins=bins)
    q1, median, q3 = np.percentile(x, [25.0, 50.0, 75.0])
    iqr = float(q3 - q1)
    lower_fence = float(q1 - 1.5 * iqr)
    upper_fence = float(q3 + 1.5 * iqr)
    outliers = x[(x < lower_fence) | (x > upper_fence)]

    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    denom = float(np.sqrt(np.sum(x_centered ** 2)) * np.sqrt(np.sum(y_centered ** 2)))
    if denom == 0.0:
        raise ValueError("Không thể tính tương quan Pearson khi phương sai bằng 0.")
    pearson_r = float(np.sum(x_centered * y_centered) / denom)

    return {
        "n_valid": int(len(clean_df)),
        "hist_counts": [int(c) for c in counts],
        "hist_edges": [round(float(e), 4) for e in edges],
        "q1": round(float(q1), 4),
        "median": round(float(median), 4),
        "q3": round(float(q3), 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(lower_fence, 4),
        "upper_fence": round(upper_fence, 4),
        "outliers": [round(float(v), 4) for v in outliers],
        "pearson_r": round(pearson_r, 4),
    }


if __name__ == "__main__":
    sample_df = pd.DataFrame(
        {
            "hours": [2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0, 20.0, np.nan],
            "score": [4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.5, 9.5, 8.0],
        }
    )
    summary = eda_numeric_summary(sample_df, "hours", "score", bins=3)
    print("Kết quả EDA:", summary)
