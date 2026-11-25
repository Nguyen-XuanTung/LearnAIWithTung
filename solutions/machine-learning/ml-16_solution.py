"""Lời giải bài tập ML-16: Cài đặt Ridge và Lasso (Coordinate Descent) bằng NumPy."""

from __future__ import annotations

import numpy as np


def _soft_thresholding(z: float, gamma: float) -> float:
    """Toán tử ngưỡng mềm S(z, gamma) = sign(z) * max(|z| - gamma, 0)."""
    if z > gamma:
        return z - gamma
    if z < -gamma:
        return z + gamma
    return 0.0


def fit_regularized_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alpha_ridge: float,
    alpha_lasso: float,
    standardize: bool = True,
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> dict[str, dict[str, object]]:
    """Huấn luyện và đánh giá Ridge (nghiệm đóng) và Lasso (Coordinate Descent) bằng NumPy."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    X_va = np.asarray(X_val, dtype=np.float64)
    y_va = np.asarray(y_val, dtype=np.float64)

    if X_tr.ndim != 2 or X_tr.shape[0] == 0 or X_tr.shape[1] == 0:
        raise ValueError("X_train phải là ma trận 2 chiều khác rỗng.")
    if X_va.ndim != 2 or X_va.shape[0] == 0 or X_va.shape[1] != X_tr.shape[1]:
        raise ValueError("X_val phải là ma trận 2 chiều khác rỗng và cùng số cột với X_train.")
    if y_tr.ndim != 1 or y_tr.shape[0] != X_tr.shape[0]:
        raise ValueError("y_train phải là mảng 1 chiều khớp số mẫu với X_train.")
    if y_va.ndim != 1 or y_va.shape[0] != X_va.shape[0]:
        raise ValueError("y_val phải là mảng 1 chiều khớp số mẫu với X_val.")
    if alpha_ridge < 0.0 or alpha_lasso < 0.0:
        raise ValueError("Các hệ số điều chuẩn alpha_ridge và alpha_lasso phải không âm.")

    if standardize:
        # Chỉ tính thống kê chuẩn hóa trên tập train để tránh rò rỉ dữ liệu từ tập validation
        feat_mean = X_tr.mean(axis=0)
        raw_std = X_tr.std(axis=0)
        feat_std = np.where(raw_std > 1e-12, raw_std, 1.0)
        X_tr_proc = (X_tr - feat_mean) / feat_std
        X_va_proc = (X_va - feat_mean) / feat_std
    else:
        X_tr_proc = X_tr.copy()
        X_va_proc = X_va.copy()

    # Tâm hóa X và y trên tập train để tách riêng hệ số chặn, không đưa bias vào thành phần phạt
    x_mean = X_tr_proc.mean(axis=0)
    y_mean = float(y_tr.mean())
    X_c = X_tr_proc - x_mean
    y_c = y_tr - y_mean
    n, d = X_c.shape

    # 1. Ridge: giải hệ (X_c^T X_c + alpha_ridge * I) w = X_c^T y_c
    if alpha_ridge == 0.0:
        w_ridge, _, _, _ = np.linalg.lstsq(X_c, y_c, rcond=None)
    else:
        gram = X_c.T @ X_c + float(alpha_ridge) * np.eye(d, dtype=np.float64)
        w_ridge = np.linalg.solve(gram, X_c.T @ y_c)
    b_ridge = y_mean - float(x_mean @ w_ridge)
    ridge_tr_mse = float(np.mean((y_tr - (X_tr_proc @ w_ridge + b_ridge)) ** 2))
    ridge_va_mse = float(np.mean((y_va - (X_va_proc @ w_ridge + b_ridge)) ** 2))

    # 2. Lasso: thuật toán Coordinate Descent tối ưu (1/(2n))||y_c - X_c w||_2^2 + alpha_lasso ||w||_1
    w_lasso = np.zeros(d, dtype=np.float64)
    residual = y_c.copy()
    col_sq_norm = np.sum(X_c * X_c, axis=0) / n

    for _ in range(max_iter):
        max_change = 0.0
        for j in range(d):
            w_old = w_lasso[j]
            col_j = X_c[:, j]
            r_partial = residual + col_j * w_old
            rho_j = float(col_j @ r_partial) / n
            denom = float(col_sq_norm[j])
            w_new = 0.0 if denom <= 1e-12 else _soft_thresholding(rho_j, float(alpha_lasso)) / denom
            if w_new != w_old:
                w_lasso[j] = w_new
                residual = r_partial - col_j * w_new
                max_change = max(max_change, abs(w_new - w_old))
        if max_change < tol:
            break

    b_lasso = y_mean - float(x_mean @ w_lasso)
    lasso_tr_mse = float(np.mean((y_tr - (X_tr_proc @ w_lasso + b_lasso)) ** 2))
    lasso_va_mse = float(np.mean((y_va - (X_va_proc @ w_lasso + b_lasso)) ** 2))

    return {
        "ridge": {
            "weights": [round(float(v), 6) for v in w_ridge],
            "bias": round(b_ridge, 6),
            "train_mse": round(ridge_tr_mse, 6),
            "val_mse": round(ridge_va_mse, 6),
            "l2_norm": round(float(np.linalg.norm(w_ridge)), 6),
        },
        "lasso": {
            "weights": [round(float(v), 6) for v in w_lasso],
            "bias": round(b_lasso, 6),
            "train_mse": round(lasso_tr_mse, 6),
            "val_mse": round(lasso_va_mse, 6),
            "nonzero_count": int(np.sum(np.abs(w_lasso) > 1e-8)),
        },
    }


if __name__ == "__main__":
    X_tr_sample = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    y_tr_sample = np.array([4.0, 0.0, -2.0, -2.0])
    X_va_sample = np.array([[1.0, 1.0], [-1.0, -1.0]])
    y_va_sample = np.array([3.0, -3.0])

    res = fit_regularized_models(
        X_tr_sample,
        y_tr_sample,
        X_va_sample,
        y_va_sample,
        alpha_ridge=4.0,
        alpha_lasso=1.2,
        standardize=True,
    )
    print("ridge:", res["ridge"])
    print("lasso:", res["lasso"])
