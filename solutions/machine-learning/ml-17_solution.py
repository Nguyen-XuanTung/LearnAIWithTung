"""Lời giải bài tập ML-17: Tính ROC-AUC và chọn ngưỡng quyết định tối ưu theo chi phí."""

from __future__ import annotations

import numpy as np


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tính ROC-AUC chính xác bằng so sánh cặp (dương, âm), xử lý trường hợp bằng điểm."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_prob, dtype=np.float64)

    if yt.ndim != 1 or yp.ndim != 1 or yt.shape[0] == 0 or yt.shape[0] != yp.shape[0]:
        raise ValueError("y_true và y_prob phải là vector 1D cùng kích thước và khác rỗng.")
    if not np.all((yt == 0) | (yt == 1)):
        raise ValueError("y_true chỉ được phép nhận giá trị 0 hoặc 1.")
    if np.any(np.isnan(yp)) or np.any((yp < 0.0) | (yp > 1.0)):
        raise ValueError("y_prob phải nằm trong đoạn [0, 1] và không chứa NaN.")

    pos_scores = yp[yt == 1]
    neg_scores = yp[yt == 0]
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        raise ValueError("y_true phải chứa ít nhất một mẫu lớp 1 và một mẫu lớp 0.")

    diff = pos_scores[:, None] - neg_scores[None, :]
    concordant = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return concordant / float(len(pos_scores) * len(neg_scores))


def select_cost_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fp_cost: float = 1.0,
    fn_cost: float = 5.0,
    thresholds: np.ndarray | list[float] | None = None,
) -> tuple[float, float, dict[str, float]]:
    """Chọn ngưỡng tối thiểu hóa chi phí sai lầm fp_cost * FP + fn_cost * FN."""
    yt_raw = np.asarray(y_true)
    yp = np.asarray(y_prob, dtype=np.float64)

    if yt_raw.ndim != 1 or yp.ndim != 1 or yt_raw.shape[0] == 0 or yt_raw.shape[0] != yp.shape[0]:
        raise ValueError("y_true và y_prob phải là vector 1D cùng kích thước và khác rỗng.")
    if not np.all((yt_raw == 0) | (yt_raw == 1)):
        raise ValueError("y_true chỉ được phép nhận giá trị 0 hoặc 1.")
    yt = yt_raw.astype(np.int64)
    if np.any(np.isnan(yp)) or np.any((yp < 0.0) | (yp > 1.0)):
        raise ValueError("y_prob phải nằm trong đoạn [0, 1] và không chứa NaN.")
    if np.isnan(fp_cost) or np.isnan(fn_cost) or fp_cost < 0.0 or fn_cost < 0.0:
        raise ValueError("fp_cost và fn_cost phải không âm và khác NaN.")

    if thresholds is None:
        cand_arr = np.round(np.linspace(0.05, 0.95, 19), 4)
    else:
        cand_arr = np.asarray(thresholds, dtype=np.float64)
        if cand_arr.ndim != 1 or cand_arr.shape[0] == 0:
            raise ValueError("thresholds phải là danh sách hoặc mảng 1D khác rỗng.")
        if np.any(np.isnan(cand_arr)) or np.any((cand_arr < 0.0) | (cand_arr > 1.0)):
            raise ValueError("Mỗi ngưỡng trong thresholds phải thuộc đoạn [0, 1] và khác NaN.")

    best_tau = float(cand_arr[0])
    min_cost = float("inf")
    best_metrics: dict[str, float] = {}

    for tau in cand_arr:
        tau_val = float(tau)
        y_pred = (yp >= tau_val).astype(np.int64)
        tp = int(np.sum((yt == 1) & (y_pred == 1)))
        fp = int(np.sum((yt == 0) & (y_pred == 1)))
        tn = int(np.sum((yt == 0) & (y_pred == 0)))
        fn = int(np.sum((yt == 1) & (y_pred == 0)))

        acc = (tp + tn) / len(yt)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        cost = fp_cost * float(fp) + fn_cost * float(fn)

        metrics = {
            "tp": float(tp),
            "fp": float(fp),
            "tn": float(tn),
            "fn": float(fn),
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "fpr": float(fpr),
            "f1": float(f1),
        }

        # Nếu bằng chi phí tối thiểu, ưu tiên F1 cao hơn, rồi đến ngưỡng gần 0.5 hơn
        is_better = False
        if cost < min_cost - 1e-12:
            is_better = True
        elif abs(cost - min_cost) <= 1e-12:
            if f1 > best_metrics.get("f1", -1.0) + 1e-12:
                is_better = True
            elif abs(f1 - best_metrics.get("f1", -1.0)) <= 1e-12:
                if abs(tau_val - 0.5) < abs(best_tau - 0.5) - 1e-12:
                    is_better = True

        if is_better:
            min_cost = cost
            best_tau = tau_val
            best_metrics = metrics

    return best_tau, float(min_cost), best_metrics


if __name__ == "__main__":
    y_sample = np.array([1, 0, 1, 0, 0, 0])
    p_sample = np.array([0.90, 0.70, 0.60, 0.40, 0.30, 0.10])
    auc_val = compute_roc_auc(y_sample, p_sample)
    tau_opt, cost_opt, metrics_opt = select_cost_optimal_threshold(
        y_sample, p_sample, fp_cost=2.0, fn_cost=10.0
    )
    print(f"ROC-AUC: {round(auc_val, 6)}")
    print(f"best_tau: {round(tau_opt, 4)}, min_cost: {round(cost_opt, 2)}")
    print(
        f"precision: {round(metrics_opt['precision'], 6)}, "
        f"recall: {round(metrics_opt['recall'], 6)}, "
        f"f1: {round(metrics_opt['f1'], 6)}"
    )
