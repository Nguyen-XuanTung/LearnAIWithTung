"""Lời giải bài tập FND-03: Tiền xử lý bảng dữ liệu sinh viên bằng Pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42


def prepare_student_features(
    df_students: pd.DataFrame,
    df_groups: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Làm sạch giá trị thiếu theo nhóm, ghép bảng và trả về (merged, X, y)."""
    if df_students.empty:
        raise ValueError("Bảng sinh viên đầu vào không được rỗng.")

    # Tạo bản sao để không sửa dữ liệu gốc truyền vào hàm
    df = df_students.copy()

    # Điền khuyết theo trung bình từng nhóm; dùng median toàn cục nếu cả nhóm đều NaN
    for col in ("study_hours", "score"):
        group_means = df.groupby("group")[col].transform("mean")
        df[col] = df[col].fillna(group_means)
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df["effective_hours"] = (df["study_hours"] * df["attendance"]).round(4)

    merged = pd.merge(df, df_groups, on="group", how="left")
    X = merged[["study_hours", "attendance", "effective_hours"]].to_numpy(dtype=np.float64)
    y = merged["score"].to_numpy(dtype=np.float64)
    return merged, X, y


if __name__ == "__main__":
    sample_students = pd.DataFrame(
        {
            "student_id": ["SV01", "SV02", "SV03", "SV04"],
            "group": ["A", "A", "B", "B"],
            "study_hours": [4.0, 6.0, 8.0, np.nan],
            "score": [6.0, np.nan, 8.0, 10.0],
            "attendance": [0.8, 0.9, 0.9, 1.0],
        }
    )
    sample_groups = pd.DataFrame(
        {
            "group": ["A", "B"],
            "mentor": ["Minh", "Lan"],
        }
    )
    merged_df, X_mat, y_vec = prepare_student_features(sample_students, sample_groups)
    print("Merged columns:", list(merged_df.columns))
    print("X shape:", X_mat.shape, "y shape:", y_vec.shape)
    print("X first two rows:", X_mat[:2].tolist())
    print("y:", y_vec.tolist())
