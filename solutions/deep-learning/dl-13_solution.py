"""Lời giải bài tập DL-13: Cài đặt BatchNorm1d ở chế độ train và eval bằng NumPy."""

from __future__ import annotations

import numpy as np


def batchnorm1d_step(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    training: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thực hiện một lượt xuôi BatchNorm1d trên tensor 2D (N, d) và cập nhật running stats nếu training=True."""
    x_arr = np.asarray(x, dtype=np.float64)
    gamma_arr = np.asarray(gamma, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)
    rm_arr = np.asarray(running_mean, dtype=np.float64).copy()
    rv_arr = np.asarray(running_var, dtype=np.float64).copy()

    if x_arr.ndim != 2 or x_arr.shape[0] < 1 or x_arr.shape[1] < 1:
        raise ValueError("Đầu vào x phải là mảng 2 chiều (N, d) với N >= 1 và d >= 1.")
    n_samples, n_features = x_arr.shape
    for name, vec in (
        ("gamma", gamma_arr),
        ("beta", beta_arr),
        ("running_mean", rm_arr),
        ("running_var", rv_arr),
    ):
        if vec.shape != (n_features,):
            raise ValueError(f"Vector {name} phải có kích thước ({n_features},).")

    if not (0.0 <= momentum <= 1.0):
        raise ValueError("momentum phải nằm trong đoạn [0.0, 1.0].")
    if eps <= 0.0:
        raise ValueError("eps phải lớn hơn 0.")

    if training:
        if n_samples < 2:
            raise ValueError("Chế độ training của BatchNorm1d yêu cầu N >= 2 để ước lượng phương sai.")
        # Chuẩn hóa batch dùng phương sai chệch (ddof=0)
        batch_mean = np.mean(x_arr, axis=0)
        batch_var_biased = np.var(x_arr, axis=0, ddof=0)
        # Cập nhật running_var theo quy ước phương sai không chệch (ddof=1) của PyTorch
        batch_var_unbiased = np.var(x_arr, axis=0, ddof=1)

        new_running_mean = (1.0 - momentum) * rm_arr + momentum * batch_mean
        new_running_var = (1.0 - momentum) * rv_arr + momentum * batch_var_unbiased
        mean_use = batch_mean
        var_use = batch_var_biased
    else:
        # Chế độ eval giữ nguyên running stats và chuẩn hóa trực tiếp bằng thống kê đã tích lũy
        new_running_mean = rm_arr
        new_running_var = rv_arr
        mean_use = rm_arr
        var_use = rv_arr

    x_hat = (x_arr - mean_use) / np.sqrt(var_use + eps)
    y = gamma_arr * x_hat + beta_arr
    return (
        np.round(y, 6),
        np.round(new_running_mean, 6),
        np.round(new_running_var, 6),
    )


if __name__ == "__main__":
    X_sample = np.array([[1.0, 1.0, 5.0, 5.0], [3.0, 7.0, 3.0, 7.0]])
    gamma_sample = np.array([2.0, 2.0, 2.0, 2.0])
    beta_sample = np.array([1.0, 0.0, -1.0, 0.5])
    rm_init = np.zeros(4)
    rv_init = np.ones(4)

    y_train, rm_next, rv_next = batchnorm1d_step(
        X_sample, gamma_sample, beta_sample, rm_init, rv_init, training=True
    )
    print("y_train =", y_train.tolist())
    print("running_mean =", rm_next.tolist())
    print("running_var  =", rv_next.tolist())

    x_single = np.array([[1.2, 0.4, 1.4, 1.6]])
    y_eval, _, _ = batchnorm1d_step(
        x_single, gamma_sample, beta_sample, rm_next, rv_next, training=False
    )
    print("y_eval  =", y_eval.tolist())
