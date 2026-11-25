"""Lời giải bài tập DL-02: Cài đặt thuật toán học Perceptron và kiểm tra khả năng tách biệt tuyến tính."""

from __future__ import annotations

import numpy as np


def train_perceptron(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 1.0,
    max_epochs: int = 20,
) -> tuple[np.ndarray, float, bool, float]:
    """Huấn luyện Perceptron trên dữ liệu nhị phân {0, 1} bằng quy tắc cập nhật PLA."""
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X phải là ma trận 2D không rỗng có shape (N, d).")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y phải là vector 1D có độ dài bằng số mẫu N của X.")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Nhãn y chỉ được chứa giá trị 0 hoặc 1.")
    if learning_rate <= 0:
        raise ValueError("learning_rate phải dương.")
    if max_epochs <= 0:
        raise ValueError("max_epochs phải là số nguyên dương.")

    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    converged = False

    for _ in range(max_epochs):
        errors = 0
        for i in range(n_samples):
            z = float(np.dot(w, X[i]) + b)
            y_hat = 1.0 if z >= 0.0 else 0.0
            err = float(y[i]) - y_hat
            if err != 0.0:
                w = w + learning_rate * err * X[i]
                b = b + learning_rate * err
                errors += 1
        if errors == 0:
            converged = True
            break

    preds = ((X @ w + b) >= 0.0).astype(np.int64)
    accuracy = round(float(np.mean(preds == y)), 6)
    return np.round(w, 6), round(float(b), 6), converged, accuracy


if __name__ == "__main__":
    X_logic = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_and = np.array([0, 0, 0, 1])
    y_xor = np.array([0, 1, 1, 0])

    print("AND:", train_perceptron(X_logic, y_and, learning_rate=1.0, max_epochs=20))
    print("XOR:", train_perceptron(X_logic, y_xor, learning_rate=1.0, max_epochs=20))
