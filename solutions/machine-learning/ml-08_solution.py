"""Lời giải bài tập ML-08: Cài đặt Multinomial Naive Bayes ổn định trong không gian Log."""

from __future__ import annotations

import numpy as np


def fit_multinomial_nb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ước lượng tham số (classes, class_log_prior, feature_log_prob) của Multinomial Naive Bayes."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train)

    if X_arr.ndim != 2 or y_arr.ndim != 1:
        raise ValueError("X_train phải là mảng 2 chiều (n, d) và y_train phải là mảng 1 chiều (n,).")
    if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X_train không được rỗng và phải có ít nhất 1 đặc trưng.")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Số mẫu của X_train và y_train phải khớp nhau.")
    if np.any(X_arr < 0.0):
        raise ValueError("X_train không được chứa giá trị âm.")
    if alpha <= 0.0:
        raise ValueError("Tham số làm mịn alpha phải dương (> 0).")

    classes = np.unique(y_arr)
    num_classes = len(classes)
    num_features = X_arr.shape[1]

    class_counts = np.zeros(num_classes, dtype=np.float64)
    feature_counts = np.zeros((num_classes, num_features), dtype=np.float64)
    for idx, cls in enumerate(classes):
        mask = y_arr == cls
        class_counts[idx] = float(np.sum(mask))
        feature_counts[idx] = np.sum(X_arr[mask], axis=0)

    class_log_prior = np.log(class_counts / float(X_arr.shape[0]))
    smoothed_counts = feature_counts + alpha
    smoothed_totals = np.sum(smoothed_counts, axis=1, keepdims=True)
    if np.any(smoothed_totals == 0.0):
        raise ValueError("Tổng tần suất bằng 0 và alpha=0 gây chia cho 0.")
    feature_log_prob = np.log(smoothed_counts / smoothed_totals)
    return classes, class_log_prior, feature_log_prob


def predict_proba_multinomial_nb(
    X_query: np.ndarray,
    classes: np.ndarray,
    class_log_prior: np.ndarray,
    feature_log_prob: np.ndarray,
) -> np.ndarray:
    """Tính xác suất hậu nghiệm chuẩn hóa bằng cộng log-likelihood và Log-Sum-Exp."""
    q = np.asarray(X_query, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] == 0:
        raise ValueError("X_query phải là mảng 2 chiều khác rỗng.")
    if np.any(q < 0.0):
        raise ValueError("X_query không được chứa giá trị âm.")
    if q.shape[1] != feature_log_prob.shape[1]:
        raise ValueError("Số đặc trưng của X_query không khớp với feature_log_prob.")
    if len(classes) != len(class_log_prior) or len(classes) != feature_log_prob.shape[0]:
        raise ValueError("Kích thước các mảng tham số không nhất quán.")

    joint_log = q @ feature_log_prob.T + class_log_prior
    # Trừ max theo từng hàng trước khi exp để tránh tràn số dưới hoặc tràn số trên
    max_log = np.max(joint_log, axis=1, keepdims=True)
    log_norm = max_log + np.log(np.sum(np.exp(joint_log - max_log), axis=1, keepdims=True))
    return np.exp(joint_log - log_norm)


if __name__ == "__main__":
    X_tr = np.array([
        [2, 1, 0, 0],
        [1, 2, 0, 1],
        [0, 0, 2, 1],
        [0, 1, 1, 2],
        [0, 0, 3, 1],
    ])
    y_tr = np.array([1, 1, 0, 0, 0])
    X_q = np.array([[1, 1, 0, 1], [0, 0, 2, 1]])

    classes, log_prior, feat_log_prob = fit_multinomial_nb(X_tr, y_tr, alpha=1.0)
    probs = predict_proba_multinomial_nb(X_q, classes, log_prior, feat_log_prob)
    preds = classes[np.argmax(probs, axis=1)]

    print("Probs:", np.round(probs, 4).tolist())
    print("Preds:", preds.tolist())
