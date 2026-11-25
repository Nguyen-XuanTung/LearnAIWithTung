"""Lời giải bài tập ML-12: Cập nhật trọng số một vòng AdaBoost và bầu chọn có trọng số."""

from __future__ import annotations

import numpy as np


def adaboost_step_update(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray,
    learning_rate: float = 1.0,
) -> tuple[float, float, np.ndarray]:
    """Tính sai số có trọng số, hệ số alpha (SAMME) và cập nhật trọng số mẫu sau 1 vòng."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    w = np.asarray(sample_weight, dtype=np.float64)

    if y_t.ndim != 1 or y_p.ndim != 1 or w.ndim != 1:
        raise ValueError("y_true, y_pred và sample_weight phải là mảng 1 chiều.")
    if not (y_t.shape[0] == y_p.shape[0] == w.shape[0]) or y_t.shape[0] == 0:
        raise ValueError("Các mảng đầu vào phải khác rỗng và có cùng độ dài.")
    if not np.all(np.isin(y_t, [-1.0, 1.0])) or not np.all(np.isin(y_p, [-1.0, 1.0])):
        raise ValueError("y_true và y_pred chỉ được chứa nhãn -1 hoặc +1.")
    if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("sample_weight phải không âm và có tổng dương.")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate phải dương (> 0).")

    w_norm = w / float(np.sum(w))
    incorrect = y_p != y_t
    eps = float(np.sum(w_norm[incorrect]))

    if eps >= 0.5:
        return eps, 0.0, w_norm.copy()
    if eps <= 1e-12:
        # Tránh chia cho 0 khi bộ học phân loại đúng toàn bộ mẫu
        return 0.0, float(learning_rate * 10.0), w_norm.copy()

    alpha = float(learning_rate * np.log((1.0 - eps) / eps))
    w_next = w_norm * np.exp(alpha * incorrect.astype(np.float64))
    w_next = w_next / float(np.sum(w_next))
    return eps, alpha, w_next


def adaboost_weighted_vote(preds_matrix: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Tổng hợp dự đoán từ M bộ học yếu (M, m) với vector trọng số alpha (M,)."""
    P = np.asarray(preds_matrix, dtype=np.float64)
    a = np.asarray(alphas, dtype=np.float64)
    if P.ndim != 2 or a.ndim != 1 or P.shape[0] != a.shape[0]:
        raise ValueError("preds_matrix phải có shape (M, m) và alphas phải có shape (M,).")
    if P.shape[0] == 0 or P.shape[1] == 0:
        raise ValueError("preds_matrix không được rỗng.")
    scores = a @ P
    return np.where(scores >= 0.0, 1, -1)


if __name__ == "__main__":
    y_true_ex = np.array([1, 1, 1, -1, -1, -1])
    y_p1 = np.array([1, 1, 1, -1, 1, -1])
    w1 = np.full(6, 1.0 / 6.0)
    eps1, a1, w2 = adaboost_step_update(y_true_ex, y_p1, w1, learning_rate=1.0)

    y_p2 = np.array([1, 1, -1, 1, -1, -1])
    eps2, a2, w3 = adaboost_step_update(y_true_ex, y_p2, w2, learning_rate=1.0)

    y_p3 = np.array([-1, -1, 1, -1, -1, -1])
    eps3, a3, w4 = adaboost_step_update(y_true_ex, y_p3, w3, learning_rate=1.0)

    final_preds = adaboost_weighted_vote(np.vstack([y_p1, y_p2, y_p3]), np.array([a1, a2, a3]))

    print(f"Vòng 1: eps={eps1:.4f}, alpha={a1:.4f}, w_next={np.round(w2, 4).tolist()}")
    print(f"Vòng 2: eps={eps2:.4f}, alpha={a2:.4f}, w_next={np.round(w3, 4).tolist()}")
    print(f"Vòng 3: eps={eps3:.4f}, alpha={a3:.4f}, w_next={np.round(w4, 4).tolist()}")
    print("Dự đoán tổ hợp:", final_preds.tolist())
