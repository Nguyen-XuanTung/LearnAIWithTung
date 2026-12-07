"""Lời giải bài tập FND-02: NumPy và tính toán vector hóa."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def analyze_numpy_snippet() -> dict[str, object]:
    return {
        "axis0_shape": "(3,)",
        "view_mutates_base": True,
        "row_norm_needs_keepdims": True,
        "matmul_operator": "@",
    }


def fixed_numpy_predict(X: np.ndarray, w: np.ndarray, b: float) -> list[float]:
    if X.ndim != 2 or w.ndim != 1 or X.shape[1] != w.shape[0]:
        raise ValueError("Kích thước X hoặc w không hợp lệ.")
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    safe_std = np.where(std == 0.0, 1.0, std)
    X_norm = (X - mean) / safe_std
    preds = X_norm @ w + b
    return [round(float(v), 4) for v in preds]


def analyze_large_apartments(arr: np.ndarray) -> dict[str, float | int]:
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("Mảng đầu vào phải là 2D có ít nhất 3 cột.")
    mask = arr[:, 0] >= 100.0
    sub = arr[mask].copy()
    ppm = (sub[:, 2] * 1000.0) / sub[:, 0]
    return {
        "count_large": int(sub.shape[0]),
        "mean_price": round(float(np.mean(sub[:, 2])), 3),
        "mean_price_per_m2": round(float(np.mean(ppm)), 2),
        "f32_nbytes": int(arr.astype(np.float32).nbytes),
    }


if __name__ == "__main__":
    ex1 = analyze_numpy_snippet()
    X_sample = np.array([[1.0, 5.0], [1.0, 5.0], [5.0, 5.0], [5.0, 5.0]], dtype=np.float64)
    w_sample = np.array([1.5, 2.0], dtype=np.float64)
    ex2 = fixed_numpy_predict(X_sample, w_sample, 3.0)

    with (ROOT / "datasets" / "housing_prices.csv").open("r", encoding="utf-8") as f:
        rows = [[float(r["area_m2"]), float(r["floor"]), float(r["price_billion"])] for r in csv.DictReader(f)]
    arr = np.asarray(rows, dtype=np.float64)
    ex3 = analyze_large_apartments(arr)

    assert ex1 == {
        "axis0_shape": "(3,)",
        "view_mutates_base": True,
        "row_norm_needs_keepdims": True,
        "matmul_operator": "@",
    }
    assert ex2 == [1.5, 1.5, 4.5, 4.5]
    assert ex3 == {"count_large": 106, "mean_price": 10.662, "mean_price_per_m2": 88.91, "f32_nbytes": 7200}

    print("EX1:", ex1)
    print("EX2:", ex2)
    print("EX3:", ex3)
