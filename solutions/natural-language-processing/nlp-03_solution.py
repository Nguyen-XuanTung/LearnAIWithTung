"""Lời giải bài tập NLP-03: Cài đặt hàm huấn luyện và suy luận Multinomial Naive Bayes."""

from __future__ import annotations

import numpy as np


def train_and_predict_mnb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Huấn luyện Multinomial Naive Bayes với làm mịn Laplace/Lidstone và suy luận trên X_test."""
    if alpha <= 0.0:
        raise ValueError("Tham số làm mịn alpha phải lớn hơn 0.")

    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train)
    X_te = np.asarray(X_test, dtype=np.float64)

    if X_tr.ndim != 2 or X_te.ndim != 2 or y_tr.ndim != 1:
        raise ValueError("X_train, X_test phải là ma trận 2D và y_train phải là vector 1D.")
    if X_tr.shape[0] == 0 or X_te.shape[0] == 0 or X_tr.shape[1] == 0:
        raise ValueError("Tập huấn luyện và tập kiểm tra phải có ít nhất 1 mẫu và 1 đặc trưng.")
    if X_tr.shape[0] != y_tr.shape[0]:
        raise ValueError("Số mẫu của X_train và y_train phải bằng nhau.")
    if X_tr.shape[1] != X_te.shape[1]:
        raise ValueError("Số đặc trưng của X_train và X_test phải bằng nhau.")
    if np.any(X_tr < 0.0) or np.any(X_te < 0.0):
        raise ValueError("Ma trận đặc trưng đầu vào không được chứa giá trị âm.")

    classes, counts = np.unique(y_tr, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Cần ít nhất 2 lớp khác nhau trong y_train.")

    n_samples, n_features = X_tr.shape
    n_classes = len(classes)

    log_prior = np.log(counts / n_samples)
    feature_counts = np.zeros((n_classes, n_features), dtype=np.float64)
    for idx, cls in enumerate(classes):
        feature_counts[idx] = np.sum(X_tr[y_tr == cls], axis=0)

    smoothed = feature_counts + float(alpha)
    totals = np.sum(smoothed, axis=1, keepdims=True)
    feature_log_prob = np.log(smoothed) - np.log(totals)

    joint_log = X_te @ feature_log_prob.T + log_prior
    max_log = np.max(joint_log, axis=1, keepdims=True)
    log_norm = max_log + np.log(np.sum(np.exp(joint_log - max_log), axis=1, keepdims=True))
    probs = np.exp(joint_log - log_norm)
    preds = classes[np.argmax(joint_log, axis=1)]

    return preds, probs


if __name__ == "__main__":
    # Từ vựng 8 từ theo thứ tự: ['chậm', 'giao', 'hàng', 'lỗi', 'nhanh', 'tệ', 'tốt', 'đẹp']
    X_tr_sample = np.array([
        [0, 1, 1, 0, 1, 0, 1, 0],  # "giao nhanh hàng tốt" -> 1
        [0, 1, 1, 0, 0, 0, 1, 1],  # "hàng đẹp giao tốt" -> 1
        [1, 1, 1, 1, 0, 0, 0, 0],  # "giao chậm hàng lỗi" -> 0
        [0, 1, 1, 1, 0, 1, 0, 0],  # "hàng tệ giao lỗi" -> 0
    ])
    y_tr_sample = np.array([1, 1, 0, 0])
    # Câu kiểm tra: "giao nhanh nhưng lỗi" -> giao(1), lỗi(1), nhanh(1)
    X_te_sample = np.array([
        [0, 1, 0, 1, 1, 0, 0, 0],
    ])
    preds_out, probs_out = train_and_predict_mnb(X_tr_sample, y_tr_sample, X_te_sample, alpha=1.0)
    print("preds:", preds_out.tolist())
    print("probs:", np.round(probs_out, 6).tolist())
