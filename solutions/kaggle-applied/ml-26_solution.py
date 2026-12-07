"""Lời giải tham khảo ML-26 (Dạng A-F): Phát hiện gian lận lệch lớp, TE OOF và tối ưu chi phí."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, precision_recall_curve, recall_score


def smoothed_target_encoding_fold(
    train_cats: np.ndarray | list[str],
    y_train: np.ndarray | list[int],
    val_cats: np.ndarray | list[str],
    smoothing: float = 10.0,
) -> np.ndarray:
    """Dạng D: Tính Smoothed Target Encoding từ tập train fold để ánh xạ sang tập val/test."""
    tr_c = np.asarray(train_cats)
    y_arr = np.asarray(y_train, dtype=np.float64)
    va_c = np.asarray(val_cats)

    if tr_c.ndim != 1 or y_arr.ndim != 1 or va_c.ndim != 1:
        raise ValueError("train_cats, y_train và val_cats phải là mảng 1 chiều.")
    if len(tr_c) == 0 or len(tr_c) != len(y_arr):
        raise ValueError("train_cats và y_train phải có cùng độ dài khác 0.")
    if len(va_c) == 0:
        raise ValueError("val_cats không được rỗng.")
    if smoothing <= 0.0:
        raise ValueError("Tham số làm mịn smoothing phải dương (> 0).")

    global_mean = float(np.mean(y_arr))
    mapping: dict[object, float] = {}
    for cat in np.unique(tr_c):
        mask = tr_c == cat
        n_c = float(np.sum(mask))
        s_c = float(np.sum(y_arr[mask]))
        mapping[cat.item() if hasattr(cat, "item") else cat] = (s_c + smoothing * global_mean) / (n_c + smoothing)

    return np.array(
        [mapping.get(v.item() if hasattr(v, "item") else v, global_mean) for v in va_c],
        dtype=np.float64,
    )


def select_cost_optimal_threshold(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    cost_fn: float = 200.0,
    cost_fp: float = 10.0,
) -> tuple[float, float, float]:
    """Dạng E: Tìm ngưỡng phân loại tối thiểu hóa tổng chi phí (FN * cost_fn + FP * cost_fp)."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)

    if y_arr.ndim != 1 or p_arr.ndim != 1 or len(y_arr) != len(p_arr):
        raise ValueError("y_true và y_prob phải là mảng 1 chiều có cùng độ dài.")
    if len(y_arr) == 0:
        raise ValueError("Dữ liệu đầu vào không được rỗng.")
    if cost_fn <= 0.0 or cost_fp <= 0.0:
        raise ValueError("cost_fn và cost_fp phải dương (> 0).")

    no_model_cost = float(np.sum(y_arr == 1) * cost_fn)
    _, _, thresholds = precision_recall_curve(y_arr, p_arr)
    if len(thresholds) == 0:
        return 0.5, no_model_cost, 0.0

    best_tau = 0.5
    min_cost = float("inf")
    for tau in thresholds:
        y_pred = (p_arr >= tau).astype(np.int64)
        _, fp, fn, _ = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        cost = float(fn * cost_fn + fp * cost_fp)
        if cost < min_cost:
            min_cost = cost
            best_tau = float(tau)

    net_savings = no_model_cost - min_cost
    return best_tau, min_cost, net_savings


def audit_accuracy_trap(y_true: list[int] | np.ndarray) -> dict[str, float]:
    """Dạng A: Chứng minh DummyClassifier đạt Accuracy cao giả tạo nhưng Recall = 0 và PR-AUC = tỷ lệ nền."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    X_dummy = np.zeros((len(y_arr), 1), dtype=np.float64)
    clf = DummyClassifier(strategy="most_frequent").fit(X_dummy, y_arr)
    probs = clf.predict_proba(X_dummy)[:, 1]
    preds = clf.predict(X_dummy)
    return {
        "accuracy": round(float(accuracy_score(y_arr, preds)), 4),
        "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_arr, probs)), 4),
    }


def fix_cost_calculation_bug(
    y_true: list[int] | np.ndarray,
    y_prob: list[float] | np.ndarray,
    tau: float = 0.05,
    cost_fn: float = 200.0,
    cost_fp: float = 10.0,
) -> dict[str, float]:
    """Dạng C: Sửa lỗi hoán đổi vị trí FN/FP trong confusion_matrix.ravel() và dùng ngưỡng tau đúng."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (p_arr >= tau).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fn * cost_fn + fp * cost_fp)
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "cost": total_cost}


if __name__ == "__main__":
    tr_cats = ["electronics", "electronics", "electronics", "grocery", "grocery", "dining"]
    y_tr = [1, 0, 0, 0, 0, 0]
    va_cats = ["electronics", "grocery", "travel"]
    val_te = smoothed_target_encoding_fold(tr_cats, y_tr, va_cats, smoothing=10.0)
    print("EX1 val_te:", np.round(val_te, 4).tolist())

    y_oof = [1, 0, 1, 0, 0, 0, 0, 0]
    p_oof = [0.85, 0.55, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]
    tau_star, min_cost, savings = select_cost_optimal_threshold(y_oof, p_oof, cost_fn=200.0, cost_fp=10.0)
    print(f"EX2: tau*={tau_star:.2f}, min_cost={min_cost:.1f}, savings={savings:.1f}")

    y_imb = [1] * 2 + [0] * 98
    print("EX3:", audit_accuracy_trap(y_imb))
    print("EX4:", fix_cost_calculation_bug([1, 0, 1, 0, 0], [0.08, 0.06, 0.04, 0.02, 0.01], tau=0.05))
