"""FND-02: NumPy và tính toán vector hóa (shape, dtype, axis, broadcasting, view vs copy)."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"


# === SNIPPET: standardize | Chuẩn hóa Z-score vector hóa với axis=0 và Broadcasting ===
def standardize_features(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chuẩn hóa từng cột đặc trưng về trung bình 0 và độ lệch chuẩn 1 (ddof=0)."""
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Ma trận X phải có 2 chiều và ít nhất 1 mẫu, 1 đặc trưng.")

    # axis=0 tổng hợp dọc theo các hàng để thu được vector thống kê kích thước (d,)
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)

    # Tránh chia cho 0 nếu một cột có toàn giá trị giống nhau
    safe_std = np.where(std == 0.0, 1.0, std)
    X_norm = (X - mean) / safe_std
    return X_norm, mean, std


# === SNIPPET: linear_predict | Suy luận tuyến tính theo batch và kiểm tra shape ===
def linear_predict(
    X: np.ndarray,
    weights: np.ndarray,
    bias: float,
) -> np.ndarray:
    """Tính y_hat = X @ w + b cho toàn bộ batch mẫu."""
    if X.ndim != 2 or weights.ndim != 1:
        raise ValueError("X phải là mảng 2D và weights phải là vector 1D.")
    if X.shape[1] != weights.shape[0]:
        raise ValueError(
            f"Số cột của X ({X.shape[1]}) không khớp số chiều weights ({weights.shape[0]})."
        )
    return X @ weights + bias


# === SNIPPET: view_vs_copy | Phân biệt View, Copy, Boolean Masking và dtype ===
def demonstrate_view_vs_copy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minh họa slicing trả về view dùng chung bộ nhớ, còn .copy() tạo mảng độc lập."""
    base = np.array([10, 20, 30, 40], dtype=np.int64)
    view_slice = base[1:3]
    safe_copy = base[1:3].copy()

    view_slice[0] = 99
    safe_copy[1] = -1
    return base, view_slice, safe_copy


# === SNIPPET: housing_and_benchmark | Ma trận giá nhà, mặt nạ boolean và đo tốc độ ===
def load_housing_numeric_matrix(csv_path: Path = DATA_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Trích xuất ma trận (600, 3) gồm [area_m2, bedrooms, floor] và vector price_billion."""
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        with urlopen(GITHUB_RAW_URL, timeout=15) as resp:
            lines = resp.read().decode("utf-8").splitlines()
            rows = list(csv.DictReader(lines))

    X_rows = [[float(r["area_m2"]), float(r["bedrooms"]), float(r["floor"])] for r in rows]
    y_rows = [float(r["price_billion"]) for r in rows]
    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.float64)


def benchmark_vectorization(n_samples: int = 100_000) -> tuple[float, float, float]:
    """Đo thời gian tính tổng bình phương giữa vòng lặp Python và vector hóa NumPy."""
    rng = np.random.default_rng(SEED)
    arr = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    py_list = arr.tolist()

    t0 = time.perf_counter()
    py_sum = 0.0
    for val in py_list:
        py_sum += val * val
    py_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    np_sum = float(np.sum(arr * arr))
    np_elapsed = time.perf_counter() - t1

    if not np.isclose(py_sum, np_sum, rtol=1e-9):
        raise AssertionError("Kết quả Python thuần và NumPy không khớp.")

    speedup = py_elapsed / max(np_elapsed, 1e-9)
    return py_elapsed, np_elapsed, speedup


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    # 1. Minh họa khớp với sơ đồ fnd-02.svg
    X = np.array(
        [
            [2.0, 5.0],
            [4.0, 7.0],
            [5.0, 9.0],
            [6.0, 13.0],
            [8.0, 16.0],
        ],
        dtype=np.float64,
    )
    X_norm, mean, std = standardize_features(X)
    preds = linear_predict(X_norm, weights=np.array([1.2, 0.8]), bias=6.5)

    print("=== 1. Chuẩn hóa Z-score và suy luận theo batch ===")
    print(f"X shape: {X.shape} | ndim: {X.ndim} | dtype: {X.dtype}")
    print("Mean (axis=0):", np.round(mean, 4).tolist(), "| Std (axis=0):", np.round(std, 4).tolist())
    print("X_norm hàng 0 và hàng 4:", np.round(X_norm[0], 4).tolist(), np.round(X_norm[4], 4).tolist())
    print("Dự đoán y_hat = X_norm @ w + b:", np.round(preds, 4).tolist())

    # 2. View vs Copy & Keepdims
    base, view_slice, safe_copy = demonstrate_view_vs_copy()
    row_centered = X - X.mean(axis=1, keepdims=True)
    print("\n=== 2. View vs Copy và keepdims=True ===")
    print("Base sau khi sửa view_slice:", base.tolist(), "| Safe copy:", safe_copy.tolist())
    print("Shape sau X - X.mean(axis=1, keepdims=True):", row_centered.shape)

    # 3. Thực hành trên ma trận housing_prices.csv và kiểm tra dtype
    X_house, y_house = load_housing_numeric_matrix()
    X_house_f32 = X_house.astype(np.float32)
    large_mask = X_house[:, 0] >= 120.0
    print("\n=== 3. Áp dụng lên ma trận giá nhà thực tế ===")
    print(
        f"X_house shape={X_house.shape} | float64 bytes={X_house.nbytes} vs float32 bytes={X_house_f32.nbytes}"
    )
    print(
        f"Số căn diện tích >= 120m2: {int(np.sum(large_mask))} | "
        f"Giá trung bình nhóm này: {float(np.mean(y_house[large_mask])):.3f} tỷ"
    )

    py_t, np_t, speedup = benchmark_vectorization()
    print(
        f"\nBenchmark 100,000 phần tử: Python={py_t:.5f}s, NumPy={np_t:.5f}s, tăng tốc={speedup:.1f}x"
    )


if __name__ == "__main__":
    main()
