"""Lời giải bài tập ML-06: Huấn luyện Hồi quy Logistic bằng Gradient Descent có điều chuẩn L2."""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Tính hàm Sigmoid ổn định số học cho mảng đầu vào z."""
    z_arr = np.asarray(z, dtype=np.float64)
    pos_mask = z_arr >= 0.0
    out = np.empty_like(z_arr, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z_arr[pos_mask]))
    exp_z = np.exp(z_arr[~pos_mask])
    out[~pos_mask] = exp_z / (1.0 + exp_z)
    return out


def train_logistic_gd(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.5,
    n_iters: int = 300,
    l2_lambda: float = 0.0,
) -> tuple[np.ndarray, float, list[float]]:
    """Huấn luyện Hồi quy Logistic nhị phân bằng Batch Gradient Descent."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if X_arr.ndim != 2 or y_arr.ndim != 1:
        raise ValueError("X phải là ma trận 2D (n, d) và y phải là vector 1D (n,).")
    if X_arr.shape[0] == 0 or X_arr.shape[1] == 0 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Số mẫu và số đặc trưng của X phải lớn hơn 0, khớp số hàng với y.")
    if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
        raise ValueError("Nhãn y chỉ được phép nhận giá trị 0 hoặc 1.")
    if lr <= 0.0:
        raise ValueError("Tốc độ học lr phải lớn hơn 0.")
    if n_iters < 1:
        raise ValueError("Số vòng lặp n_iters phải >= 1.")
    if l2_lambda < 0.0:
        raise ValueError("Hệ số điều chuẩn l2_lambda phải >= 0.")

    n_samples, n_features = X_arr.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    loss_history: list[float] = []

    for _ in range(n_iters):
        logits = X_arr @ w + b
        probs = sigmoid(logits)
        bce = float(np.mean(np.maximum(logits, 0.0) - y_arr * logits + np.log1p(np.exp(-np.abs(logits)))))
        reg = (l2_lambda / (2.0 * n_samples)) * float(np.sum(w ** 2))
        loss_history.append(bce + reg)

        error = probs - y_arr
        dw = (X_arr.T @ error) / n_samples + (l2_lambda / n_samples) * w
        db = float(np.mean(error))

        w -= lr * dw
        b -= lr * db

    b_clean = 0.0 if abs(b) < 1e-12 else float(b)
    return w, b_clean, loss_history


if __name__ == "__main__":
    X_sample = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y_sample = np.array([0, 0, 1, 1])
    w_hat, b_hat, history = train_logistic_gd(X_sample, y_sample, lr=1.0, n_iters=50, l2_lambda=0.0)
    print("w:", np.round(w_hat, 6).tolist(), "b:", round(b_hat, 6))
    print("loss_0:", round(history[0], 6), "loss_last:", round(history[-1], 6))
