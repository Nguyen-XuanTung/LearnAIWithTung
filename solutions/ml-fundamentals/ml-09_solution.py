"""Lời giải bài tập ML-09: Cài đặt LDA và QDA với dự đoán xác suất ổn định số học."""

from __future__ import annotations

import numpy as np


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Tính log-softmax ổn định số học theo hàng bằng cách trừ giá trị cực đại."""
    max_val = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_val
    return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))


def fit_predict_discriminant(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    mode: str = "lda",
    reg_param: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Huấn luyện LDA hoặc QDA trên (X_train, y_train) và trả về (probs, y_pred) cho X_test."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train)
    X_te = np.asarray(X_test, dtype=np.float64)

    if X_tr.ndim != 2 or X_te.ndim != 2 or y_tr.ndim != 1:
        raise ValueError("X_train, X_test phải là ma trận 2D và y_train phải là vector 1D.")
    if X_tr.shape[0] == 0 or X_te.shape[0] == 0 or X_tr.shape[0] != y_tr.shape[0]:
        raise ValueError("Số mẫu không hợp lệ hoặc không khớp giữa X_train và y_train.")
    if X_tr.shape[1] != X_te.shape[1]:
        raise ValueError("Số đặc trưng của X_train và X_test phải bằng nhau.")
    if mode not in ("lda", "qda"):
        raise ValueError("mode phải là 'lda' hoặc 'qda'.")
    if not 0.0 <= reg_param <= 1.0:
        raise ValueError("reg_param phải nằm trong đoạn [0, 1].")

    n_samples, n_features = X_tr.shape
    classes, counts = np.unique(y_tr, return_counts=True)
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError("Cần ít nhất 2 lớp để phân loại.")
    if mode == "lda" and n_samples <= n_classes:
        raise ValueError("Số mẫu huấn luyện phải lớn hơn số lớp K cho LDA.")
    if mode == "qda" and np.any(counts < 2):
        raise ValueError("Mỗi lớp cần ít nhất 2 mẫu để ước lượng hiệp phương sai QDA.")

    priors = counts / float(n_samples)
    means = np.zeros((n_classes, n_features), dtype=np.float64)
    eye = np.eye(n_features, dtype=np.float64)
    n_test = X_te.shape[0]
    deltas = np.zeros((n_test, n_classes), dtype=np.float64)

    if mode == "lda":
        scatter_within = np.zeros((n_features, n_features), dtype=np.float64)
        for idx, cls in enumerate(classes):
            X_k = X_tr[y_tr == cls]
            mu_k = np.mean(X_k, axis=0)
            means[idx] = mu_k
            centered = X_k - mu_k
            scatter_within += centered.T @ centered

        cov = scatter_within / float(n_samples - n_classes)
        if reg_param > 0.0:
            cov = (1.0 - reg_param) * cov + reg_param * eye

        weights = np.linalg.solve(cov, means.T).T
        biases = -0.5 * np.sum(means * weights, axis=1) + np.log(priors)
        deltas = X_te @ weights.T + biases
    else:
        for idx, cls in enumerate(classes):
            X_k = X_tr[y_tr == cls]
            mu_k = np.mean(X_k, axis=0)
            centered = X_k - mu_k
            cov_k = (centered.T @ centered) / float(len(X_k) - 1)
            if reg_param > 0.0:
                cov_k = (1.0 - reg_param) * cov_k + reg_param * eye

            sign, logdet = np.linalg.slogdet(cov_k)
            if sign <= 0:
                raise ValueError(f"Ma trận hiệp phương sai của lớp {cls} suy biến.")
            diff = X_te - mu_k
            solved = np.linalg.solve(cov_k, diff.T).T
            quad_form = np.sum(diff * solved, axis=1)
            deltas[:, idx] = -0.5 * logdet - 0.5 * quad_form + np.log(priors[idx])

    probs = np.exp(_log_softmax(deltas))
    y_pred = classes[np.argmax(probs, axis=1)]
    return probs, y_pred


if __name__ == "__main__":
    X_tr = np.array([
        [1.0, 2.0], [3.0, 2.0], [2.0, 1.0], [2.0, 3.0], [2.0, 2.0],
        [4.0, 2.0], [8.0, 6.0], [4.0, 6.0], [8.0, 2.0], [6.0, 4.0],
    ])
    y_tr = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    X_te = np.array([[3.5, 2.5], [-1.0, 2.0]])

    probs_lda, pred_lda = fit_predict_discriminant(X_tr, y_tr, X_te, mode="lda")
    probs_qda, pred_qda = fit_predict_discriminant(X_tr, y_tr, X_te, mode="qda")
    print("LDA probs:", np.round(probs_lda, 6).tolist(), "preds:", pred_lda.tolist())
    print("QDA probs:", np.round(probs_qda, 6).tolist(), "preds:", pred_qda.tolist())
