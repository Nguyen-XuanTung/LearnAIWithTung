"""Lời giải bài tập ML-21: Cài đặt Out-of-Fold Smoothed Target Encoding và Permutation Importance."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np


def _fit_category_mapping(
    cat_train: np.ndarray,
    y_train: np.ndarray,
    smoothing: float,
) -> tuple[dict[object, float], float]:
    """Tính bảng ánh xạ Target Encoding có làm trơn trên một tập huấn luyện."""
    global_mean = float(np.mean(y_train))
    mapping: dict[object, float] = {}
    unique_cats = np.unique(cat_train)
    for cat in unique_cats:
        mask = cat_train == cat
        count = float(np.sum(mask))
        cat_mean = float(np.mean(y_train[mask]))
        mapping[cat.item() if hasattr(cat, "item") else cat] = (
            count * cat_mean + smoothing * global_mean
        ) / (count + smoothing)
    return mapping, global_mean


def smoothed_oof_target_encode(
    categories: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    smoothing: float = 2.0,
) -> tuple[np.ndarray, dict[object, float], float]:
    """Tính đặc trưng Out-of-Fold Target Encoding có làm trơn và bảng ánh xạ toàn tập."""
    cat_arr = np.asarray(categories, dtype=object)
    y_arr = np.asarray(y, dtype=np.float64)
    if cat_arr.ndim != 1 or y_arr.ndim != 1 or cat_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("categories và y phải là mảng 1 chiều có cùng độ dài.")
    if cat_arr.shape[0] < 2:
        raise ValueError("Cần ít nhất 2 mẫu dữ liệu (n >= 2).")
    if smoothing < 0.0:
        raise ValueError("Tham số làm trơn smoothing phải không âm (>= 0).")
    if not folds:
        raise ValueError("Danh sách folds không được rỗng.")

    oof_encoded = np.full(cat_arr.shape[0], np.nan, dtype=np.float64)
    for tr_idx, val_idx in folds:
        tr_idx_arr = np.asarray(tr_idx, dtype=int)
        val_idx_arr = np.asarray(val_idx, dtype=int)
        if tr_idx_arr.size == 0 or val_idx_arr.size == 0:
            raise ValueError("Mỗi fold phải có cả chỉ số train và validation khác rỗng.")
        fold_map, fold_global = _fit_category_mapping(cat_arr[tr_idx_arr], y_arr[tr_idx_arr], smoothing)
        oof_encoded[val_idx_arr] = [
            fold_map.get(v.item() if hasattr(v, "item") else v, fold_global) for v in cat_arr[val_idx_arr]
        ]

    if np.any(np.isnan(oof_encoded)):
        raise ValueError("Danh sách folds phải phủ kín toàn bộ các mẫu từ 0 đến n - 1.")

    full_mapping, full_global = _fit_category_mapping(cat_arr, y_arr, smoothing)
    return oof_encoded, full_mapping, full_global


def compute_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_val: np.ndarray,
    y_val: np.ndarray,
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    n_repeats: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn độ sụt giảm điểm số khi hoán vị từng cột đặc trưng."""
    X_arr = np.asarray(X_val, dtype=np.float64)
    y_arr = np.asarray(y_val, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] < 1:
        raise ValueError("X_val phải là mảng 2 chiều (n_val, d) với n_val >= 1 và d >= 1.")
    if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("y_val phải là mảng 1 chiều khớp số hàng của X_val.")
    if n_repeats < 1:
        raise ValueError("n_repeats phải >= 1.")

    base_score = float(score_fn(y_arr, predict_fn(X_arr)))
    n_features = X_arr.shape[1]
    drops = np.empty((n_features, n_repeats), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for j in range(n_features):
        for r in range(n_repeats):
            X_perm = X_arr.copy()
            X_perm[:, j] = rng.permutation(X_arr[:, j])
            perm_score = float(score_fn(y_arr, predict_fn(X_perm)))
            drops[j, r] = base_score - perm_score

    return np.mean(drops, axis=1), np.std(drops, axis=1, ddof=0)


if __name__ == "__main__":
    cities = np.array(["HN", "HN", "HCM", "HN", "HCM", "DN"], dtype=object)
    y_bin = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    folds_demo = [
        (np.array([3, 4, 5]), np.array([0, 1, 2])),
        (np.array([0, 1, 2]), np.array([3, 4, 5])),
    ]
    oof_vals, full_map, full_g = smoothed_oof_target_encode(cities, y_bin, folds_demo, smoothing=2.0)
    print("OOF encoded:", np.round(oof_vals, 4).tolist())
    print(
        "Full mapping:",
        {k: round(v, 4) for k, v in sorted(full_map.items())},
        "| global:",
        round(full_g, 4),
    )

    X_v = np.array([[1.0, 5.0, 0.2], [2.0, 3.0, 0.9], [3.0, 8.0, 0.1], [4.0, 2.0, 0.7]])
    y_v = np.array([2.0, 4.0, 6.0, 8.0])

    def lin_pred(X_in: np.ndarray) -> np.ndarray:
        return 2.0 * X_in[:, 0]

    def neg_mse(y_t: np.ndarray, y_p: np.ndarray) -> float:
        return -float(np.mean((y_t - y_p) ** 2))

    pi_mean, pi_std = compute_permutation_importance(lin_pred, X_v, y_v, neg_mse, n_repeats=10, seed=42)
    print("PI mean:", np.round(pi_mean, 4).tolist())
    print("PI std:", np.round(pi_std, 4).tolist())
