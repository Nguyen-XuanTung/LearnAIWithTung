"""FND-05: Đạo hàm, quy tắc dây chuyền và gradient trong AI."""

from __future__ import annotations

from typing import Callable

import numpy as np

SEED = 42


# === SNIPPET: finite_diff | Đạo hàm vô hướng và sai phân trung tâm ===
def central_difference_scalar(
    fn: Callable[[float], float], x: float, h: float = 1e-4
) -> float:
    """Xấp xỉ đạo hàm f'(x) bằng sai phân trung tâm với độ chính xác O(h^2)."""
    if h <= 0.0:
        raise ValueError("Bước sai phân h phải dương.")
    # Đánh giá đối xứng hai bên x giúp triệt tiêu sai số bậc một trong khai triển Taylor
    return (fn(x + h) - fn(x - h)) / (2.0 * h)


# === SNIPPET: chain_rule_single | Quy tắc dây chuyền cho mất mát trên một mẫu ===
def single_sample_backward(
    x: float, y: float, w: float, b: float
) -> dict[str, float]:
    """Tính lượt xuôi và lượt ngược cho L = 0.5 * (w * x + b - y)^2."""
    # Lượt xuôi (forward pass): lưu các giá trị trung gian để dùng lại khi tính đạo hàm
    y_hat = w * x + b
    # Sai số dự đoán (prediction error): y_hat - y (ngược dấu với phần dư thống kê y - y_hat)
    pred_error = y_hat - y
    loss = 0.5 * (pred_error ** 2)

    # Lượt ngược (backward pass): áp dụng quy tắc dây chuyền từ cuối đồ thị về đầu
    dloss_dy_hat = pred_error
    dloss_dw = dloss_dy_hat * x
    dloss_db = dloss_dy_hat * 1.0

    return {
        "y_hat": y_hat,
        "pred_error": pred_error,
        "loss": loss,
        "grad_w": dloss_dw,
        "grad_b": dloss_db,
    }


# === SNIPPET: batch_grad_check | Gradient giải tích theo batch và kiểm tra bằng số ===
def mse_loss_and_grad(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float
) -> tuple[float, np.ndarray, float]:
    """Tính mất mát L = (1 / 2n) ||Xw + b - y||_2^2 cùng gradient theo w và b."""
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("Ma trận X phải là mảng 2 chiều khác rỗng.")
    if y.shape != (X.shape[0],) or w.shape != (X.shape[1],):
        raise ValueError("Kích thước y hoặc w không khớp với X.")

    n_samples = X.shape[0]
    y_hat = X @ w + b
    pred_error = y_hat - y
    loss = float(0.5 * np.mean(pred_error ** 2))

    # Chia cho n_samples để khớp hệ số trung bình trong hàm mất mát
    grad_w = (X.T @ pred_error) / n_samples
    grad_b = float(np.mean(pred_error))
    return loss, grad_w, grad_b


def numerical_gradient_vector(
    fn: Callable[[np.ndarray], float], theta: np.ndarray, h: float = 1e-5
) -> np.ndarray:
    """Tính gradient xấp xỉ theo từng tọa độ bằng sai phân trung tâm."""
    arr = np.asarray(theta, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Tham số theta phải là mảng 1 chiều khác rỗng.")
    if h <= 0.0:
        raise ValueError("Bước sai phân h phải lớn hơn 0.")

    grad = np.zeros_like(arr, dtype=np.float64)
    for idx in range(arr.size):
        step = np.zeros_like(arr, dtype=np.float64)
        step[idx] = h
        grad[idx] = (fn(arr + step) - fn(arr - step)) / (2.0 * h)
    return grad


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Đạo hàm vô hướng của f(x) = x^2 - 4x + 5 tại x = 3.0 và x = 2.0
    def quad_fn(val: float) -> float:
        return val ** 2 - 4.0 * val + 5.0

    x_eval = 3.0
    analytic_scalar = 2.0 * x_eval - 4.0
    numeric_scalar = central_difference_scalar(quad_fn, x_eval, h=1e-4)

    print("=== 1. Đạo hàm vô hướng và sai phân trung tâm ===")
    print(f"Tại x = {x_eval}: đạo hàm giải tích = {analytic_scalar:.6f}, sai phân = {numeric_scalar:.6f}")
    print(f"Tại cực tiểu x = 2.0: sai phân = {central_difference_scalar(quad_fn, 2.0):.6f}")

    # 2. Quy tắc dây chuyền cho một mẫu (khớp ví dụ tính bằng tay)
    single_res = single_sample_backward(x=2.0, y=5.0, w=1.5, b=1.0)
    print("\n=== 2. Quy tắc dây chuyền trên một mẫu ===")
    print(f"y_hat = {single_res['y_hat']:.2f}, pred_error = {single_res['pred_error']:.2f}, loss = {single_res['loss']:.2f}")
    print(f"grad_w = {single_res['grad_w']:.2f}, grad_b = {single_res['grad_b']:.2f}")

    # 3. Gradient giải tích trên batch nhỏ và kiểm tra bằng số
    X = np.array([[1.0, 2.0], [2.0, 0.0]])
    y = np.array([5.0, 3.0])
    w = np.array([1.0, 1.0])
    b = 0.0

    loss, grad_w, grad_b = mse_loss_and_grad(X, y, w, b)
    num_grad_w = numerical_gradient_vector(
        lambda weights: mse_loss_and_grad(X, y, weights, b)[0], w, h=1e-5
    )
    rel_error = float(
        np.linalg.norm(grad_w - num_grad_w)
        / max(np.linalg.norm(grad_w) + np.linalg.norm(num_grad_w), 1e-12)
    )

    print("\n=== 3. Gradient theo batch và kiểm tra bằng số ===")
    print(f"Loss = {loss:.4f}")
    print("grad_w giải tích:", np.round(grad_w, 6).tolist())
    print("grad_w bằng số  :", np.round(num_grad_w, 6).tolist())
    print(f"grad_b giải tích: {grad_b:.4f}")
    print(f"Sai số tương đối: {rel_error:.2e}")

    # 4. Kiểm chứng một bước giảm nhẹ theo hướng ngược gradient trên dữ liệu ngẫu nhiên
    X_rand = rng.normal(loc=0.0, scale=1.0, size=(20, 3))
    w_true = np.array([2.0, -1.0, 0.5])
    y_rand = X_rand @ w_true + 1.5
    w_init = np.zeros(3)
    b_init = 0.0

    loss_before, gw, gb = mse_loss_and_grad(X_rand, y_rand, w_init, b_init)
    eta = 0.1
    loss_after, _, _ = mse_loss_and_grad(X_rand, y_rand, w_init - eta * gw, b_init - eta * gb)

    print("\n=== 4. Kiểm chứng hướng giảm hàm mất mát ===")
    print(f"Loss trước khi bước theo -grad: {loss_before:.4f}")
    print(f"Loss sau 1 bước (eta = {eta}): {loss_after:.4f}")


if __name__ == "__main__":
    main()
