"""Lời giải bài tập ML-03: Huấn luyện và đánh giá Hồi quy tuyến tính bằng SVD/lstsq."""

from __future__ import annotations

import numpy as np


def fit_and_evaluate_ols(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, object]:
    """Ước lượng mô hình OLS bằng np.linalg.lstsq và đánh giá trên tập kiểm thử."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    X_te = np.asarray(X_test, dtype=np.float64)
    y_te = np.asarray(y_test, dtype=np.float64)

    if X_tr.ndim != 2 or X_te.ndim != 2:
        raise ValueError("X_train và X_test phải là ma trận 2 chiều.")
    if X_tr.shape[0] == 0 or X_tr.shape[1] == 0 or X_te.shape[0] == 0:
        raise ValueError("Ma trận đặc trưng không được rỗng.")
    if X_tr.shape[1] != X_te.shape[1]:
        raise ValueError("Số đặc trưng của X_train và X_test phải bằng nhau.")
    if y_tr.ndim != 1 or y_tr.shape[0] != X_tr.shape[0]:
        raise ValueError("y_train phải là vector 1 chiều khớp số hàng của X_train.")
    if y_te.ndim != 1 or y_te.shape[0] != X_te.shape[0]:
        raise ValueError("y_test phải là vector 1 chiều khớp số hàng của X_test.")

    X_tr_aug = np.column_stack([np.ones(X_tr.shape[0], dtype=np.float64), X_tr])
    theta, _, _, _ = np.linalg.lstsq(X_tr_aug, y_tr, rcond=None)
    intercept = float(theta[0])
    weights = theta[1:]

    y_pred = X_te @ weights + intercept
    residuals = y_te - y_pred
    rss = float(np.sum(residuals ** 2))
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))

    tss = float(np.sum((y_te - np.mean(y_te)) ** 2))
    if np.isclose(tss, 0.0):
        raise ValueError("Phương sai của y_test bằng 0 nên R^2 không xác định.")
    r2 = float(1.0 - rss / tss)

    return {
        "intercept": round(intercept, 6),
        "weights": np.round(weights, 6),
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 6),
    }


if __name__ == "__main__":
    X_tr_sample = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_tr_sample = np.array([2.0, 3.0, 5.0, 6.0])
    X_te_sample = np.array([[5.0], [6.0]])
    y_te_sample = np.array([7.5, 9.0])

    result = fit_and_evaluate_ols(X_tr_sample, y_tr_sample, X_te_sample, y_te_sample)
    print("intercept:", result["intercept"])
    print("weights:", result["weights"].tolist())
    print("mse:", result["mse"], "| rmse:", result["rmse"], "| r2:", result["r2"])
