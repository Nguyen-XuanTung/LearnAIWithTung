"""Lời giải bài tập ML-14: Tìm ngưỡng chia tối ưu theo Split Gain bậc hai của XGBoost."""

from __future__ import annotations

import numpy as np


def xgb_find_best_split(
    feature_values: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    reg_lambda: float = 1.0,
    gamma: float = 0.0,
    min_child_weight: float = 1.0,
) -> tuple[float | None, float, float, float]:
    """Tìm ngưỡng chia tối ưu theo công thức Split Gain bậc hai của XGBoost.

    Trả về: (best_threshold, best_gain, w_left, w_right).
    Nếu không có ngưỡng hợp lệ đạt Gain > 0, trả về (None, 0.0, w_parent, w_parent).
    """
    x = np.asarray(feature_values, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64)
    h = np.asarray(hess, dtype=np.float64)

    if x.ndim != 1 or g.ndim != 1 or h.ndim != 1:
        raise ValueError("feature_values, grad và hess phải là mảng 1 chiều.")
    if x.shape[0] == 0 or x.shape[0] != g.shape[0] or x.shape[0] != h.shape[0]:
        raise ValueError("Các mảng đầu vào phải khác rỗng và có cùng độ dài.")
    if np.any(h < 0.0):
        raise ValueError("Giá trị Hessian phải không âm.")
    if reg_lambda < 0.0 or gamma < 0.0 or min_child_weight < 0.0:
        raise ValueError("reg_lambda, gamma và min_child_weight phải >= 0.")

    G_total = float(np.sum(g))
    H_total = float(np.sum(h))
    denom_parent = H_total + reg_lambda
    w_parent = -G_total / denom_parent if denom_parent > 0.0 else 0.0
    if abs(w_parent) < 1e-15:
        w_parent = 0.0
    score_parent = (G_total**2) / denom_parent if denom_parent > 0.0 else 0.0

    unique_vals = np.unique(x)
    if unique_vals.shape[0] < 2:
        return None, 0.0, w_parent, w_parent

    best_gain = 0.0
    best_thresh: float | None = None
    best_w_left = w_parent
    best_w_right = w_parent

    thresholds = 0.5 * (unique_vals[:-1] + unique_vals[1:])
    for thresh in thresholds:
        left_mask = x <= thresh
        right_mask = ~left_mask

        H_L = float(np.sum(h[left_mask]))
        H_R = float(np.sum(h[right_mask]))
        # Bỏ qua phép chia nếu tổng Hessian ở một trong hai nhánh nhỏ hơn min_child_weight
        if H_L < min_child_weight or H_R < min_child_weight:
            continue

        G_L = float(np.sum(g[left_mask]))
        G_R = float(np.sum(g[right_mask]))
        denom_L = H_L + reg_lambda
        denom_R = H_R + reg_lambda
        if denom_L <= 0.0 or denom_R <= 0.0:
            continue

        gain = 0.5 * ((G_L**2) / denom_L + (G_R**2) / denom_R - score_parent) - gamma
        if gain > best_gain + 1e-12:
            best_gain = float(gain)
            best_thresh = float(thresh)
            best_w_left = float(-G_L / denom_L)
            best_w_right = float(-G_R / denom_R)

    if best_thresh is None:
        return None, 0.0, float(w_parent), float(w_parent)
    return best_thresh, best_gain, best_w_left, best_w_right


if __name__ == "__main__":
    x_ex = np.array([10.0, 20.0, 30.0, 40.0])
    g_ex = np.array([2.0, 1.0, -1.0, -2.0])
    h_ex = np.array([1.0, 1.0, 1.0, 1.0])

    t1, gain1, wl1, wr1 = xgb_find_best_split(x_ex, g_ex, h_ex, reg_lambda=1.0, gamma=0.5, min_child_weight=1.0)
    t2, gain2, wl2, wr2 = xgb_find_best_split(x_ex, g_ex, h_ex, reg_lambda=1.0, gamma=3.5, min_child_weight=1.0)
    print(f"gamma=0.5 -> thresh={t1}, gain={round(gain1, 4)}, w_L={round(wl1, 4)}, w_R={round(wr1, 4)}")
    print(f"gamma=3.5 -> thresh={t2}, gain={round(gain2, 4)}, w_L={round(wl2, 4)}, w_R={round(wr2, 4)}")
