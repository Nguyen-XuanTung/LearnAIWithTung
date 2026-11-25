"""FND-08: Trực quan hóa dữ liệu và phân tích khám phá (EDA) với Matplotlib."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42


# === SNIPPET: iqr_and_hist | Tính Histogram và phát hiện ngoại lai theo quy tắc IQR ===
def analyze_1d_distribution(values: np.ndarray, bins: int = 3) -> dict[str, object]:
    """Tính tần suất histogram và các ngưỡng tứ phân vị Tukey trên mảng 1 chiều."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Mảng đầu vào phải là vector 1 chiều khác rỗng.")
    if bins < 1:
        raise ValueError("Số khoảng chia bins phải >= 1.")

    counts, edges = np.histogram(arr, bins=bins)
    q1, median, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    iqr = float(q3 - q1)
    lower_fence = float(q1 - 1.5 * iqr)
    upper_fence = float(q3 + 1.5 * iqr)
    outliers = arr[(arr < lower_fence) | (arr > upper_fence)]

    return {
        "counts": counts.tolist(),
        "edges": [round(float(e), 4) for e in edges],
        "q1": round(float(q1), 4),
        "median": round(float(median), 4),
        "q3": round(float(q3), 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(lower_fence, 4),
        "upper_fence": round(upper_fence, 4),
        "outliers": [round(float(v), 4) for v in outliers],
    }


# === SNIPPET: pearson_corr | Tính hệ số tương quan Pearson từ công thức gốc ===
def pearson_correlation(u: np.ndarray, v: np.ndarray) -> float:
    """Tính hệ số tương quan tuyến tính Pearson giữa hai vector cùng độ dài."""
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if u_arr.shape != v_arr.shape or u_arr.ndim != 1 or u_arr.size < 2:
        raise ValueError("Hai vector phải có dạng 1 chiều cùng độ dài >= 2.")

    u_centered = u_arr - np.mean(u_arr)
    v_centered = v_arr - np.mean(v_arr)
    denom = float(np.sqrt(np.sum(u_centered ** 2)) * np.sqrt(np.sum(v_centered ** 2)))
    if denom == 0.0:
        raise ValueError("Không thể tính tương quan khi một biến có phương sai bằng 0.")
    return float(np.sum(u_centered * v_centered) / denom)


# === SNIPPET: eda_dashboard | Tạo dashboard 4 biểu đồ EDA bằng giao diện hướng đối tượng ===
def build_eda_dataset(seed: int = SEED, n_samples: int = 120) -> pd.DataFrame:
    """Sinh dữ liệu học tập mô phỏng có tương quan và hai điểm ngoại lai phục vụ EDA."""
    rng = np.random.default_rng(seed)
    study_hours = np.clip(rng.normal(loc=6.5, scale=2.0, size=n_samples), 1.5, 13.0)
    # Chèn hai điểm ngoại lai ở đầu mảng để kiểm chứng khả năng phát hiện bằng Boxplot
    study_hours[0] = 17.5
    study_hours[1] = 19.0

    practice_tasks = np.clip(1.6 * study_hours + rng.normal(0.0, 2.2, size=n_samples), 1.0, 35.0)
    screen_distraction = np.clip(5.0 - 0.35 * study_hours + rng.normal(0.0, 0.9, size=n_samples), 0.5, 7.0)
    exam_score = np.clip(
        2.5 + 0.45 * study_hours + 0.18 * practice_tasks - 0.35 * screen_distraction
        + rng.normal(0.0, 0.65, size=n_samples),
        0.0,
        10.0,
    )

    return pd.DataFrame(
        {
            "study_hours": np.round(study_hours, 2),
            "practice_tasks": np.round(practice_tasks, 2),
            "screen_distraction": np.round(screen_distraction, 2),
            "exam_score": np.round(exam_score, 2),
        }
    )


def create_eda_dashboard(df: pd.DataFrame) -> plt.Figure:
    """Vẽ bộ 4 biểu đồ EDA (Histogram, Boxplot, Scatter, Heatmap) trên cùng một Figure."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("Bảng trực quan hóa khám phá dữ liệu (EDA)", fontsize=13, fontweight="bold")

    # 1. Histogram kiểm tra hình dạng phân phối số giờ tự học
    ax_hist = axes[0, 0]
    hours = df["study_hours"].to_numpy()
    ax_hist.hist(hours, bins=12, color="#2563eb", edgecolor="#ffffff", alpha=0.85)
    ax_hist.axvline(float(np.mean(hours)), color="#dc2626", linestyle="--", linewidth=1.6, label="Trung bình")
    ax_hist.axvline(float(np.median(hours)), color="#16a34a", linestyle=":", linewidth=1.8, label="Trung vị")
    ax_hist.set_title("Phân phối số giờ tự học (Histogram)")
    ax_hist.set_xlabel("Số giờ tự học / tuần")
    ax_hist.set_ylabel("Tần suất")
    ax_hist.legend()

    # 2. Boxplot so sánh cùng một đơn vị (study_hours) theo mức độ xao nhãng màn hình
    ax_box = axes[0, 1]
    med_distraction = float(df["screen_distraction"].median())
    low_dist_hours = df.loc[df["screen_distraction"] <= med_distraction, "study_hours"].to_numpy()
    high_dist_hours = df.loc[df["screen_distraction"] > med_distraction, "study_hours"].to_numpy()
    ax_box.boxplot(
        [low_dist_hours, high_dist_hours],
        tick_labels=["Ít xao nhãng", "Xao nhãng cao"],
        patch_artist=True,
        boxprops={"facecolor": "#dbeafe", "edgecolor": "#1d4ed8"},
        medianprops={"color": "#dc2626", "linewidth": 2},
    )
    ax_box.set_title("Giờ tự học theo mức xao nhãng (Boxplot)")
    ax_box.set_ylabel("Số giờ tự học / tuần")

    # 3. Scatter plot quan sát quan hệ tuyến tính giữa giờ học và điểm thi
    ax_scat = axes[1, 0]
    r_val = pearson_correlation(df["study_hours"].to_numpy(), df["exam_score"].to_numpy())
    ax_scat.scatter(
        df["study_hours"],
        df["exam_score"],
        c=df["screen_distraction"],
        cmap="viridis_r",
        alpha=0.8,
        edgecolors="#1e293b",
        linewidths=0.4,
    )
    # Dùng np.polyfit(..., deg=1) để khớp đường hồi quy tuyến tính bậc 1 (slope và intercept)
    slope, intercept = np.polyfit(df["study_hours"], df["exam_score"], deg=1)
    x_line = np.linspace(float(df["study_hours"].min()), float(df["study_hours"].max()), 50)
    ax_scat.plot(x_line, slope * x_line + intercept, color="#dc2626", linewidth=1.8, label=f"Xu hướng (r={r_val:.3f})")
    ax_scat.set_title("Giờ tự học và điểm thi (Scatter)")
    ax_scat.set_xlabel("study_hours")
    ax_scat.set_ylabel("exam_score")
    ax_scat.legend()

    # 4. Heatmap ma trận tương quan giữa toàn bộ đặc trưng số
    ax_heat = axes[1, 1]
    cols = ["study_hours", "practice_tasks", "screen_distraction", "exam_score"]
    corr_matrix = df[cols].corr().to_numpy()
    im = ax_heat.imshow(corr_matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax_heat.set_xticks(range(len(cols)))
    ax_heat.set_yticks(range(len(cols)))
    ax_heat.set_xticklabels(cols, rotation=20, ha="right", fontsize=8)
    ax_heat.set_yticklabels(cols, fontsize=8)
    ax_heat.set_title("Ma trận tương quan (Heatmap)")
    for row_idx in range(len(cols)):
        for col_idx in range(len(cols)):
            val = corr_matrix[row_idx, col_idx]
            ax_heat.text(col_idx, row_idx, f"{val:.2f}", ha="center", va="center", color="#0f172a", fontsize=8)
    # fig.colorbar tự động tạo thêm một đối tượng Axes thứ 5 chứa thanh thang màu bên cạnh 4 ô biểu đồ
    fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig


def main() -> None:
    print("=== 1. Đối chiếu ví dụ tính bằng tay (Histogram & Boxplot IQR) ===")
    hand_hours = np.array([2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0, 20.0])
    dist_summary = analyze_1d_distribution(hand_hours, bins=3)
    print("Số phần tử n:", hand_hours.size)
    print("Histogram counts (bins=3):", dist_summary["counts"])
    print("Histogram bin edges:", dist_summary["edges"])
    print(
        f"Q1={dist_summary['q1']}, Median={dist_summary['median']}, Q3={dist_summary['q3']}, "
        f"IQR={dist_summary['iqr']}"
    )
    print(
        f"Ngưỡng Tukey: [{dist_summary['lower_fence']}, {dist_summary['upper_fence']}] | "
        f"Ngoại lai: {dist_summary['outliers']}"
    )

    print("\n=== 2. Đối chiếu tương quan Pearson tính bằng tay ===")
    u_hand = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    v_hand = np.array([5.0, 3.0, 7.0, 9.0, 11.0])
    r_hand = pearson_correlation(u_hand, v_hand)
    print(f"Pearson r(u, v) = {r_hand:.4f}")

    print("\n=== 3. Khám phá dữ liệu đa biến trên tập mô phỏng (n=120) ===")
    df = build_eda_dataset(seed=SEED, n_samples=120)
    print("Kích thước bảng dữ liệu:", df.shape)
    hours_info = analyze_1d_distribution(df["study_hours"].to_numpy(), bins=6)
    print("Ngoại lai phát hiện ở study_hours:", hours_info["outliers"])
    print("Ngưỡng trên study_hours:", hours_info["upper_fence"])
    print("Ma trận tương quan Pearson:")
    print(df.corr().round(4))

    # Tạo và đóng Figure an toàn mà không gọi plt.show() để chạy mượt trên CI/headless
    fig = create_eda_dashboard(df)
    print("\n=== 4. Kiểm tra đối tượng Figure Matplotlib ===")
    print("Số lượng Axes trong dashboard:", len(fig.axes))
    plt.close(fig)


if __name__ == "__main__":
    main()
