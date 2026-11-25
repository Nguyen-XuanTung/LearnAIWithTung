"""Lời giải bài tập ML-15: Huấn luyện Linear Soft-Margin SVM bằng Subgradient Descent trên Hinge Loss."""

from __future__ import annotations

import numpy as np


def train_linear_svm_hinge(
    X: np.ndarray,
    y: np.ndarray,
    C: float = 1.0,
    lr: float = 0.01,
    n_iters: int = 500,
) -> tuple[np.ndarray, float, list[float]]:
    """Huấn luyện Linear Soft-Margin SVM bằng Subgradient Descent trên hàm mục tiêu gốc."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if X_arr.ndim != 2 or y_arr.ndim != 1:
        raise ValueError("X phải là ma trận 2D (n, d) và y phải là vector 1D (n,).")
    if X_arr.shape[0] == 0 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Số mẫu của X và y phải khớp nhau và lớn hơn 0.")
    if not np.all((y_arr == -1.0) | (y_arr == 1.0)):
        raise ValueError("Nhãn y của SVM chỉ được phép nhận giá trị -1 hoặc +1.")
    if C <= 0.0:
        raise ValueError("Siêu tham số phạt C phải lớn hơn 0.")
    if lr <= 0.0:
        raise ValueError("Tốc độ học lr phải lớn hơn 0.")
    if n_iters < 1:
        raise ValueError("Số vòng lặp n_iters phải >= 1.")

    _, n_features = X_arr.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    loss_history: list[float] = []

    for step in range(n_iters):
        margins = y_arr * (X_arr @ w + b)
        hinge = np.maximum(0.0, 1.0 - margins)
        loss = 0.5 * float(np.sum(w ** 2)) + C * float(np.sum(hinge))
        loss_history.append(loss)

        active = margins < 1.0
        if np.any(active):
            dw = w - C * (X_arr[active].T @ y_arr[active])
            db = -C * float(np.sum(y_arr[active]))
        else:
            dw = w.copy()
            db = 0.0

        step_lr = lr / (1.0 + 0.005 * step)
        w -= step_lr * dw
        b -= step_lr * db

    return w, (0.0 if abs(b) < 1e-12 else float(b)), loss_history


if __name__ == "__main__":
    X_sample = np.array([[1.0, 1.0], [3.0, 1.0], [4.0, 3.0]])
    y_sample = np.array([-1, 1, 1])

    w1, b1, hist1 = train_linear_svm_hinge(X_sample, y_sample, C=1.0, lr=0.1, n_iters=1)
    print("1 bước -> w:", np.round(w1, 4).tolist(), "b:", round(b1, 4), "loss_0:", round(hist1[0], 4))

    w_conv, b_conv, hist_conv = train_linear_svm_hinge(X_sample, y_sample, C=10.0, lr=0.02, n_iters=600)
    print("600 bước -> w:", np.round(w_conv, 4).tolist(), "b:", round(b_conv, 4), "loss_last:", round(hist_conv[-1], 4))
