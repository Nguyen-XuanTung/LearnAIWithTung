"""FND-02: NumPy và tính toán vector hóa."""

from __future__ import annotations

import time
import numpy as np

SEED = 42


# === SNIPPET: standardize | Chuẩn hóa Z-score vector hóa với Broadcasting ===
def standardize_features(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chuẩn hóa từng cột đặc trưng về trung bình 0 và độ lệch chuẩn 1."""
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Ma trận X phải có 2 chiều và ít nhất 1 mẫu, 1 đặc trưng.")

    # axis=0 tổng hợp dọc theo các hàng để thu được vector thống kê kích thước (d,)
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)

    # Thay độ lệch chuẩn bằng 1 ở cột hằng số để tránh chia cho 0 khi broadcast
    safe_std = np.where(std == 0.0, 1.0, std)
    X_norm = (X - mean) / safe_std
    return X_norm, mean, std


# === SNIPPET: linear_predict | Dự đoán tuyến tính bằng nhân ma trận ===
def linear_predict(
    X: np.ndarray,
    weights: np.ndarray,
    bias: float,
) -> np.ndarray:
    """Tính đầu ra tuyến tính y_hat = X @ w + b cho toàn bộ batch mẫu."""
    if X.ndim != 2 or weights.ndim != 1:
        raise ValueError("X phải là mảng 2D và weights phải là vector 1D.")
    if X.shape[1] != weights.shape[0]:
        raise ValueError(
            f"Số cột của X ({X.shape[1]}) không khớp số chiều weights ({weights.shape[0]})."
        )
    # Phép nhân @ nhân ma trận (n, d) với vector (d,) ra (n,), sau đó cộng vô hướng bias
    return X @ weights + bias


# === SNIPPET: view_vs_copy | Phân biệt View và Copy khi cắt lát mảng ===
def demonstrate_view_vs_copy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minh họa slicing tạo view dùng chung bộ nhớ còn .copy() tạo vùng nhớ mới."""
    base = np.array([10, 20, 30, 40], dtype=np.int64)
    view_slice = base[1:3]
    safe_copy = base[1:3].copy()

    # Sửa phần tử trên view làm thay đổi trực tiếp mảng base gốc
    view_slice[0] = 99
    # Sửa trên bản sao không ảnh hưởng tới mảng gốc
    safe_copy[1] = -1
    return base, view_slice, safe_copy


def benchmark_vectorization(n_samples: int = 100_000) -> tuple[float, float, float]:
    """So sánh thời gian tính tổng bình phương giữa vòng lặp Python và NumPy."""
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


def main() -> None:
    # Dữ liệu mẫu khớp với phần ví dụ tính bằng tay: 5 sinh viên, 2 đặc trưng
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

    print("Shape của X:", X.shape, "| ndim:", X.ndim, "| dtype:", X.dtype)

    X_norm, mean, std = standardize_features(X)
    print("Trung bình theo cột (axis=0):", np.round(mean, 4).tolist())
    print("Độ lệch chuẩn theo cột (axis=0):", np.round(std, 4).tolist())
    print("Ma trận X_norm sau chuẩn hóa:")
    print(np.round(X_norm, 4))

    weights = np.array([1.2, 0.8], dtype=np.float64)
    bias = 6.5
    preds = linear_predict(X_norm, weights, bias)
    print("Dự đoán y_hat = X_norm @ w + b:", np.round(preds, 4).tolist())

    base, view_slice, safe_copy = demonstrate_view_vs_copy()
    print("Base sau khi sửa view_slice:", base.tolist())
    print("View slice:", view_slice.tolist(), "| Safe copy:", safe_copy.tolist())

    py_t, np_t, speedup = benchmark_vectorization()
    print(
        f"Benchmark 100,000 phần tử: Python={py_t:.5f}s, "
        f"NumPy={np_t:.5f}s, tăng tốc={speedup:.1f}x"
    )


if __name__ == "__main__":
    main()
