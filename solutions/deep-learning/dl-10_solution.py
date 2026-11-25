"""Lời giải bài tập DL-10: Cài đặt một bước cập nhật AdamW bằng NumPy."""

from __future__ import annotations

import numpy as np


def adamw_step(
    theta: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step: int,
    lr: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thực hiện một bước cập nhật AdamW (decoupled weight decay) ở kiểu float64."""
    theta_arr = np.asarray(theta, dtype=np.float64)
    grad_arr = np.asarray(grad, dtype=np.float64)
    m_arr = np.asarray(m, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    if theta_arr.shape != grad_arr.shape or theta_arr.shape != m_arr.shape or theta_arr.shape != v_arr.shape:
        raise ValueError("Kích thước của theta, grad, m và v phải giống hệt nhau.")
    if step < 1:
        raise ValueError("Chỉ số bước step phải là số nguyên >= 1.")
    if lr <= 0.0 or eps <= 0.0:
        raise ValueError("Tốc độ học lr và hằng số eps phải dương.")
    if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
        raise ValueError("Các hệ số beta1 và beta2 phải nằm trong [0, 1).")
    if weight_decay < 0.0:
        raise ValueError("Hệ số weight_decay phải không âm.")

    # 1. Decoupled weight decay: thu nhỏ trọng số độc lập với bước thích nghi gradient
    theta_decayed = theta_arr * (1.0 - lr * weight_decay)

    # 2. Cập nhật moment bậc 1 (trung bình trượt) và bậc 2 (phương sai trượt chưa quy tâm)
    m_new = beta1 * m_arr + (1.0 - beta1) * grad_arr
    v_new = beta2 * v_arr + (1.0 - beta2) * (grad_arr ** 2)

    # 3. Hiệu chỉnh độ chệch do khởi tạo m_0 = 0, v_0 = 0
    m_hat = m_new / (1.0 - (beta1 ** step))
    v_hat = v_new / (1.0 - (beta2 ** step))

    # 4. Cập nhật tham số bằng bước thích nghi chuẩn hóa theo sqrt(v_hat)
    theta_new = theta_decayed - lr * m_hat / (np.sqrt(v_hat) + eps)

    return np.round(theta_new, 6), np.round(m_new, 6), np.round(v_new, 6)


if __name__ == "__main__":
    theta_0 = np.array([4.0, 1.0])
    grad_1 = np.array([4.0, 18.0])
    m_0 = np.zeros(2)
    v_0 = np.zeros(2)

    theta_1, m_1, v_1 = adamw_step(
        theta_0, grad_1, m_0, v_0, step=1, lr=0.1, weight_decay=0.1
    )
    print("theta_1 =", theta_1.tolist())
    print("m_1 =", m_1.tolist())
    print("v_1 =", v_1.tolist())
