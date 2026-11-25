"""FND-03: Pandas và xử lý dữ liệu bảng."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42


# === SNIPPET: build_and_inspect | Tạo DataFrame và kiểm tra EDA cơ bản ===
def build_sample_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Khởi tạo bảng điểm sinh viên có giá trị thiếu và bảng thông tin nhóm."""
    students = pd.DataFrame(
        {
            "student_id": ["SV01", "SV02", "SV03", "SV04", "SV05", "SV06"],
            "group": ["A", "A", "A", "B", "B", "B"],
            "study_hours": [4.0, 6.0, 8.0, 6.0, np.nan, 10.0],
            "score": [6.0, np.nan, 8.0, 7.0, 9.0, 8.0],
            "attendance": [0.80, 0.85, 0.90, 0.85, 0.95, 0.90],
        }
    )
    groups = pd.DataFrame(
        {
            "group": ["A", "B"],
            "mentor": ["Minh", "Lan"],
            "track": ["Data", "AI"],
        }
    )
    return students, groups


# === SNIPPET: impute_and_engineer | Điền khuyết theo nhóm và tạo đặc trưng ===
def clean_and_enrich(df_students: pd.DataFrame, df_groups: pd.DataFrame) -> pd.DataFrame:
    """Sao chép dữ liệu, điền khuyết theo trung bình nhóm, tạo đặc trưng và ghép bảng."""
    if df_students.empty:
        raise ValueError("Bảng sinh viên đầu vào không được rỗng.")

    # Sao chép tường minh để tránh làm biến đổi DataFrame gốc bên ngoài hàm
    df = df_students.copy()

    # Điền khuyết theo nhóm giữ được đặc trưng riêng của từng phân nhóm;
    # dùng trung vị toàn cột làm phương án dự phòng nếu cả nhóm đều thiếu.
    for col in ("study_hours", "score"):
        group_means = df.groupby("group")[col].transform("mean")
        df[col] = df[col].fillna(group_means)
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Tạo đặc trưng số giờ học có chuyên cần từ các cột đầu vào (tránh rò rỉ biến mục tiêu score)
    df["effective_hours"] = (df["study_hours"] * df["attendance"]).round(4)

    # Dùng left join để giữ nguyên toàn bộ bản ghi sinh viên
    merged = pd.merge(df, df_groups, on="group", how="left")
    return merged


# === SNIPPET: to_numpy_matrix | Chuyển sang ma trận NumPy cho Machine Learning ===
def extract_ml_arrays(df_clean: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Trích xuất ma trận đặc trưng X (n, d) và vector mục tiêu y (n,)."""
    feature_cols = ["study_hours", "attendance", "effective_hours"]
    X = df_clean[feature_cols].to_numpy(dtype=np.float64)
    y = df_clean["score"].to_numpy(dtype=np.float64)
    return X, y


def main() -> None:
    rng = np.random.default_rng(SEED)
    _ = rng.random()  # Giữ chuẩn khởi tạo bộ sinh số ngẫu nhiên cố định

    df_raw, df_groups = build_sample_tables()
    print("=== 1. Kiểm tra dữ liệu thô ===")
    print("Shape ban đầu:", df_raw.shape)
    print("Số giá trị thiếu theo cột:")
    print(df_raw.isna().sum().to_dict())

    print("\n=== 2. Truy xuất .loc và .iloc ===")
    # .loc bao gồm cả nhãn đầu và cuối; .iloc lấy theo vị trí chỉ số nguyên
    print("Hai hàng vị trí 1 và 2 (SV02, SV03) qua .iloc[1:3]:")
    print(df_raw.iloc[1:3][["student_id", "group", "study_hours", "score"]].to_string(index=False))

    df_clean = clean_and_enrich(df_raw, df_groups)
    print("\n=== 3. Bảng sau điền khuyết theo nhóm và merge ===")
    print(df_clean.to_string(index=False))

    print("\n=== 4. Thống kê tổng hợp theo nhóm (groupby) ===")
    summary = (
        df_clean.groupby("group")[["study_hours", "score", "attendance"]]
        .mean()
        .round(4)
    )
    print(summary)

    # So sánh quy ước bậc tự do ddof=1 (Pandas) và ddof=0 (NumPy)
    hours_pd_var = round(float(df_clean["study_hours"].var()), 4)
    hours_pd_std = round(float(df_clean["study_hours"].std()), 4)
    hours_np_var = round(float(np.var(df_clean["study_hours"].to_numpy(), ddof=0)), 4)

    print("\n=== 5. Thống kê toàn bộ cột study_hours ===")
    print("Mean study_hours:", round(float(df_clean["study_hours"].mean()), 4))
    print("Pandas var (ddof=1):", hours_pd_var, "| std (ddof=1):", hours_pd_std)
    print("NumPy var (ddof=0):", hours_np_var)
    print("Mean score:", round(float(df_clean["score"].mean()), 4))

    X, y = extract_ml_arrays(df_clean)
    print("\n=== 6. Đầu ra cho mô hình Machine Learning ===")
    print("X shape:", X.shape, "| dtype:", X.dtype)
    print("y shape:", y.shape, "| dtype:", y.dtype)

    # Vẽ biểu đồ tóm tắt nhanh (không gọi plt.show() để chạy an toàn trên CPU/CI)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    summary["score"].plot(kind="bar", ax=ax, color=["#2563eb", "#16a34a"])
    ax.set_title("Điểm trung bình theo nhóm sau điền khuyết")
    ax.set_ylabel("Điểm trung bình")
    ax.set_xlabel("Nhóm")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
