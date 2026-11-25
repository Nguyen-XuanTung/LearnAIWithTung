"""Lời giải bài tập DL-20: Chuẩn hóa ảnh chống rò rỉ và phân tích sai số từ logits."""

from __future__ import annotations

import numpy as np


def normalize_image_splits(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Chuẩn hóa bộ ba tập ảnh (N, C, H, W) chỉ bằng mean và std của tập Train."""
    if eps <= 0.0:
        raise ValueError("eps phải lớn hơn 0.")

    tr = np.asarray(x_train, dtype=np.float64)
    va = np.asarray(x_val, dtype=np.float64)
    te = np.asarray(x_test, dtype=np.float64)

    for name, arr in (("x_train", tr), ("x_val", va), ("x_test", te)):
        if arr.ndim != 4 or arr.size == 0:
            raise ValueError(f"{name} phải là tensor 4 chiều khác rỗng dạng (N, C, H, W).")

    if tr.shape[1:] != va.shape[1:] or tr.shape[1:] != te.shape[1:]:
        raise ValueError("Kích thước (C, H, W) của x_train, x_val và x_test phải khớp nhau.")

    train_mean = float(np.mean(tr))
    train_std = float(np.std(tr))
    denom = train_std + eps

    return (
        (tr - train_mean) / denom,
        (va - train_mean) / denom,
        (te - train_mean) / denom,
        train_mean,
        train_std,
    )


def summarize_classification_errors(
    y_true: np.ndarray,
    logits: np.ndarray,
    num_classes: int,
    top_k: int = 2,
) -> dict[str, object]:
    """Tính độ chính xác, ma trận nhầm lẫn và top_k mẫu sai có độ tự tin cao nhất."""
    if num_classes < 2 or top_k < 1:
        raise ValueError("num_classes phải >= 2 và top_k phải >= 1.")

    y_arr = np.asarray(y_true, dtype=np.int64)
    logits_arr = np.asarray(logits, dtype=np.float64)
    if y_arr.ndim != 1 or logits_arr.ndim != 2:
        raise ValueError("y_true phải là vector 1D và logits phải là ma trận 2D (N, K).")
    if y_arr.shape[0] == 0 or y_arr.shape[0] != logits_arr.shape[0]:
        raise ValueError("Số lượng mẫu giữa y_true và logits phải khác 0 và bằng nhau.")
    if logits_arr.shape[1] != num_classes:
        raise ValueError("Số cột của logits phải bằng num_classes.")
    if np.any(y_arr < 0) or np.any(y_arr >= num_classes):
        raise ValueError("Nhãn trong y_true phải nằm trong đoạn [0, num_classes - 1].")

    # Dùng mẹo dịch chuyển theo giá trị cực đại từng hàng để tránh tràn số khi tính exp
    shifted = logits_arr - np.max(logits_arr, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    y_pred = np.argmax(probs, axis=1)

    accuracy = float(np.mean(y_pred == y_arr))
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_lbl, p_lbl in zip(y_arr, y_pred):
        cm[int(t_lbl), int(p_lbl)] += 1

    wrong_indices = np.where(y_pred != y_arr)[0]
    top_errors: list[dict[str, float | int]] = []
    if len(wrong_indices) > 0:
        wrong_conf = probs[wrong_indices, y_pred[wrong_indices]]
        order = np.argsort(-wrong_conf, kind="mergesort")
        for idx in wrong_indices[order[:top_k]]:
            i = int(idx)
            t_lbl = int(y_arr[i])
            p_lbl = int(y_pred[i])
            top_errors.append(
                {
                    "index": i,
                    "true_label": t_lbl,
                    "pred_label": p_lbl,
                    "pred_prob": round(float(probs[i, p_lbl]), 4),
                    "true_prob": round(float(probs[i, t_lbl]), 4),
                }
            )

    return {
        "accuracy": round(accuracy, 4),
        "confusion_matrix": cm.tolist(),
        "top_errors": top_errors,
    }


if __name__ == "__main__":
    x_tr = np.array([[[[0.0, 0.5], [0.5, 1.0]]], [[[0.0, 0.0], [1.0, 1.0]]]])
    x_va = np.array([[[[0.25, 0.75], [0.25, 0.75]]]])
    x_te = np.array([[[[1.0, 1.0], [0.0, 0.0]]]])

    tr_n, va_n, te_n, mu, sigma = normalize_image_splits(x_tr, x_va, x_te)
    print(f"train_mean={mu:.4f}, train_std={sigma:.4f}")
    print("val_norm_mean:", round(float(np.mean(va_n)), 4))
    print("test_norm_row0:", np.round(te_n[0, 0, 0], 4).tolist())

    y_sample = np.array([0, 1, 2, 2, 1])
    logits_sample = np.array(
        [
            [3.0, 0.2, 0.1],
            [0.1, 2.8, 0.3],
            [2.5, 0.2, 0.5],
            [0.2, 1.4, 1.0],
            [0.3, 2.2, 0.4],
        ]
    )
    summary = summarize_classification_errors(y_sample, logits_sample, num_classes=3, top_k=2)
    print("accuracy:", summary["accuracy"])
    print("cm:", summary["confusion_matrix"])
    print("top_errors:", summary["top_errors"])
