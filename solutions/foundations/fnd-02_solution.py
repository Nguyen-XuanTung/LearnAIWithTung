"""Lời giải bài tập FND-02: Chuẩn hóa Min-Max theo từng cột bằng Broadcasting."""

from __future__ import annotations

import numpy as np


def min_max_scale_columns(X: np.ndarray) -> np.ndarray:
    """Chuẩn hóa từng cột của ma trận 2D về đoạn [0, 1] bằng vector hóa."""
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Đầu vào X phải là mảng 2D không rỗng.")

    X_float = X.astype(np.float64, copy=False)
    col_min = X_float.min(axis=0)
    col_max = X_float.max(axis=0)
    span = col_max - col_min

    # Nếu cột có tất cả phần tử bằng nhau (span == 0), thay mẫu số bằng 1.0
    # để tránh NaN; tử số (X_float - col_min) ở cột đó vốn đã bằng 0.0.
    safe_span = np.where(span == 0.0, 1.0, span)
    return (X_float - col_min) / safe_span


if __name__ == "__main__":
    sample = np.array(
        [
            [2.0, 10.0, 5.0],
            [4.0, 20.0, 5.0],
            [6.0, 50.0, 5.0],
        ],
        dtype=np.float64,
    )
    scaled = min_max_scale_columns(sample)
    print("Input shape:", sample.shape)
    print("Scaled matrix:")
    print(np.round(scaled, 4))
