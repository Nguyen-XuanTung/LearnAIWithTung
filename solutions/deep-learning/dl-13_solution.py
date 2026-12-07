"""Lời giải bài tập DL-13: Cài đặt BatchNorm1d ở chế độ train và eval bằng NumPy."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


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


def fixed_bn_eval_and_layernorm(X_tr: torch.Tensor, X_single: torch.Tensor) -> dict[str, object]:
    """Dạng C (Debug): Sửa lỗi bias thừa trước BatchNorm1d, quên model.eval() khi N=1 và đối chiếu LayerNorm."""
    torch.manual_seed(42)
    bn_net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 8, bias=False),
        nn.BatchNorm1d(8),
        nn.ReLU(),
        nn.Linear(8, 3),
    )
    bn_net.train()
    for _ in range(3):
        _ = bn_net(X_tr)
    bn_net.eval()
    with torch.no_grad():
        bn_single_out = bn_net(X_single)

    torch.manual_seed(42)
    ln_net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 8, bias=True),
        nn.LayerNorm(8),
        nn.ReLU(),
        nn.Linear(8, 3),
    )
    ln_net.train()
    with torch.no_grad():
        ln_train_out = ln_net(X_single)
    ln_net.eval()
    with torch.no_grad():
        ln_eval_out = ln_net(X_single)
    ln_gap = float(torch.max(torch.abs(ln_train_out - ln_eval_out)).item())
    return {
        "bn_first_linear_has_bias": bn_net[0].bias is not None,
        "bn_single_shape": tuple(bn_single_out.shape),
        "ln_train_eval_max_diff": round(ln_gap, 6),
    }


def compare_bn_vs_ln_axes(X_batch: np.ndarray, X_seq: np.ndarray) -> dict[str, object]:
    """Dạng D (So sánh): Đối chiếu trục chuẩn hóa và hành vi train() vs eval() giữa BatchNorm1d và LayerNorm."""
    x_b = torch.from_numpy(np.asarray(X_batch, dtype=np.float32))
    x_s = torch.from_numpy(np.asarray(X_seq, dtype=np.float32))
    bn = nn.BatchNorm1d(x_b.shape[1])
    ln_b = nn.LayerNorm(x_b.shape[1])
    bn.train()
    y_bn_train = bn(x_b)
    y_ln_b = ln_b(x_b)

    sub = x_b[:2]
    bn.eval()
    with torch.no_grad():
        bn_eval_sub = bn(sub)
        ln_eval_sub = ln_b(sub)
    bn.train()
    with torch.no_grad():
        bn_train_sub = bn(sub)
        ln_train_sub = ln_b(sub)

    ln_s = nn.LayerNorm(x_s.shape[-1])
    y_ln_s = ln_s(x_s)
    return {
        "bn_running_mean_shape": tuple(bn.running_mean.shape),
        "bn_col0_mean": round(float(y_bn_train[:, 0].mean().item()), 6),
        "ln_row0_mean": round(float(y_ln_b[0].mean().item()), 6),
        "bn_subbatch_mode_gap": round(float((bn_train_sub - bn_eval_sub).abs().max().item()), 4),
        "ln_subbatch_mode_gap": round(float((ln_train_sub - ln_eval_sub).abs().max().item()), 6),
        "ln_seq_out_shape": tuple(y_ln_s.shape),
    }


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

    torch.manual_seed(42)
    print("EX2_DEBUG:", fixed_bn_eval_and_layernorm(torch.randn(16, 4), torch.randn(1, 4)))
    rng13 = np.random.default_rng(42)
    print(
        "EX3_COMPARE:",
        compare_bn_vs_ln_axes(
            rng13.normal(5.0, 2.0, size=(6, 4)),
            rng13.normal(-3.0, 4.0, size=(2, 3, 8)),
        ),
    )
