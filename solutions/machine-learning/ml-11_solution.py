"""Lời giải bài tập ML-11: Cài đặt Bagging / Random Forest phân loại kèm đánh giá OOB."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class _Node:
    feature: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None
    prob_one: float | None = None


def _gini_binary(y_node: np.ndarray) -> float:
    if len(y_node) == 0:
        return 0.0
    p1 = float(np.mean(y_node == 1))
    return 1.0 - p1 * p1 - (1.0 - p1) * (1.0 - p1)


def _best_split(
    X_node: np.ndarray,
    y_node: np.ndarray,
    cand_features: np.ndarray,
) -> tuple[int, float, np.ndarray, np.ndarray] | None:
    n_node = len(y_node)
    parent_gini = _gini_binary(y_node)
    if n_node < 2 or parent_gini == 0.0:
        return None

    best_gain = 0.0
    best_feat = -1
    best_thr = 0.0

    y_float = y_node.astype(np.float64)
    n_left = np.arange(1, n_node, dtype=np.float64)
    n_right = float(n_node) - n_left

    for feat in cand_features:
        col = X_node[:, feat]
        order = np.argsort(col, kind="mergesort")
        x_sorted = col[order]
        valid = x_sorted[:-1] < x_sorted[1:] - 1e-12
        if not np.any(valid):
            continue

        ones_left = np.cumsum(y_float[order])[:-1]
        ones_right = float(np.sum(y_float)) - ones_left

        p1_left = ones_left / n_left
        p1_right = ones_right / n_right
        gini_left = 1.0 - p1_left**2 - (1.0 - p1_left) ** 2
        gini_right = 1.0 - p1_right**2 - (1.0 - p1_right) ** 2
        weighted_gini = (n_left * gini_left + n_right * gini_right) / float(n_node)
        gains = np.where(valid, parent_gini - weighted_gini, -1.0)

        idx = int(np.argmax(gains))
        if float(gains[idx]) > best_gain + 1e-12:
            best_gain = float(gains[idx])
            best_feat = int(feat)
            best_thr = float(0.5 * (x_sorted[idx] + x_sorted[idx + 1]))

    if best_feat < 0:
        return None
    left_mask = X_node[:, best_feat] <= best_thr
    return best_feat, best_thr, left_mask, ~left_mask


def _build_tree(
    X_node: np.ndarray,
    y_node: np.ndarray,
    depth: int,
    max_depth: int,
    m_features: int,
    rng: np.random.Generator,
) -> _Node:
    if depth >= max_depth or len(y_node) < 2 or _gini_binary(y_node) == 0.0:
        return _Node(prob_one=float(np.mean(y_node == 1)))

    n_features = X_node.shape[1]
    cand_features = rng.choice(n_features, size=m_features, replace=False)
    split = _best_split(X_node, y_node, cand_features)
    if split is None:
        return _Node(prob_one=float(np.mean(y_node == 1)))

    feat, thr, left_mask, right_mask = split
    left_child = _build_tree(X_node[left_mask], y_node[left_mask], depth + 1, max_depth, m_features, rng)
    right_child = _build_tree(X_node[right_mask], y_node[right_mask], depth + 1, max_depth, m_features, rng)
    return _Node(feature=feat, threshold=thr, left=left_child, right=right_child)


def _predict_tree_probs(X_arr: np.ndarray, node: _Node, out: np.ndarray, mask: np.ndarray) -> None:
    if not np.any(mask):
        return
    if node.prob_one is not None:
        out[mask] = node.prob_one
        return
    assert node.feature is not None and node.threshold is not None
    assert node.left is not None and node.right is not None
    go_left = mask & (X_arr[:, node.feature] <= node.threshold)
    _predict_tree_probs(X_arr, node.left, out, go_left)
    _predict_tree_probs(X_arr, node.right, out, mask & ~go_left)


def fit_bagging_rf_oob(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_estimators: int = 25,
    max_depth: int = 4,
    max_features: str | int = "sqrt",
    seed: int = 42,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Huấn luyện tổ hợp cây bootstrap, tính OOB accuracy và dự đoán trên X_test."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_raw = np.asarray(y_train)
    X_te = np.asarray(X_test, dtype=np.float64)

    if X_tr.ndim != 2 or X_te.ndim != 2 or y_raw.ndim != 1:
        raise ValueError("X_train và X_test phải là mảng 2D, y_train phải là mảng 1D.")
    if X_tr.shape[0] == 0 or X_te.shape[0] == 0 or X_tr.shape[1] == 0:
        raise ValueError("X_train và X_test không được rỗng và phải có ít nhất 1 đặc trưng.")
    if X_tr.shape[0] != y_raw.shape[0] or X_tr.shape[1] != X_te.shape[1]:
        raise ValueError("Kích thước mẫu hoặc số đặc trưng không khớp.")
    if not np.all((y_raw == 0) | (y_raw == 1)):
        raise ValueError("y_train chỉ hỗ trợ nhãn nhị phân {0, 1}.")
    y_tr = y_raw.astype(np.int64)
    if n_estimators < 1 or max_depth < 1:
        raise ValueError("n_estimators và max_depth phải >= 1.")

    n_samples, n_features = X_tr.shape
    if max_features == "sqrt":
        m_features = max(1, int(np.sqrt(n_features)))
    elif max_features == "all":
        m_features = n_features
    elif isinstance(max_features, int) and not isinstance(max_features, bool) and 1 <= max_features <= n_features:
        m_features = max_features
    else:
        raise ValueError("max_features phải là 'sqrt', 'all' hoặc số nguyên trong [1, d].")

    rng = np.random.default_rng(seed)
    oob_prob_sum = np.zeros(n_samples, dtype=np.float64)
    oob_counts = np.zeros(n_samples, dtype=np.int64)
    test_prob_sum = np.zeros(X_te.shape[0], dtype=np.float64)

    for _ in range(n_estimators):
        boot_idx = rng.integers(0, n_samples, size=n_samples)
        in_bag = np.zeros(n_samples, dtype=bool)
        in_bag[boot_idx] = True
        oob_mask = ~in_bag

        root = _build_tree(X_tr[boot_idx], y_tr[boot_idx], 0, max_depth, m_features, rng)

        if np.any(oob_mask):
            oob_probs = np.zeros(int(np.sum(oob_mask)), dtype=np.float64)
            _predict_tree_probs(X_tr[oob_mask], root, oob_probs, np.ones(len(oob_probs), dtype=bool))
            oob_prob_sum[oob_mask] += oob_probs
            oob_counts[oob_mask] += 1

        tree_test_probs = np.zeros(X_te.shape[0], dtype=np.float64)
        _predict_tree_probs(X_te, root, tree_test_probs, np.ones(X_te.shape[0], dtype=bool))
        test_prob_sum += tree_test_probs

    valid_oob = oob_counts > 0
    if np.any(valid_oob):
        oob_avg = oob_prob_sum[valid_oob] / oob_counts[valid_oob]
        oob_accuracy = float(np.mean((oob_avg >= 0.5).astype(np.int64) == y_tr[valid_oob]))
    else:
        oob_accuracy = 0.0

    test_probs = test_prob_sum / float(n_estimators)
    test_preds = (test_probs >= 0.5).astype(np.int64)
    return oob_accuracy, test_preds, test_probs


if __name__ == "__main__":
    X_sample = np.array([
        [2.0, 3.0, 0.8],
        [3.0, 4.0, 0.7],
        [5.0, 2.0, 0.6],
        [4.0, 7.0, 0.4],
        [7.0, 8.0, 0.2],
        [8.0, 5.0, 0.3],
    ])
    y_sample = np.array([0, 0, 0, 1, 1, 1])
    X_q = np.array([[4.5, 3.5, 0.35], [2.5, 3.0, 0.75]])

    oob_rf, preds_rf, probs_rf = fit_bagging_rf_oob(
        X_sample, y_sample, X_q, n_estimators=15, max_depth=2, max_features="sqrt", seed=42
    )
    oob_bag, preds_bag, probs_bag = fit_bagging_rf_oob(
        X_sample, y_sample, X_q, n_estimators=15, max_depth=2, max_features="all", seed=42
    )
    print(f"RF OOB: {round(oob_rf, 4)} | Preds: {preds_rf.tolist()} | Probs: {np.round(probs_rf, 4).tolist()}")
    print(f"Bag OOB: {round(oob_bag, 4)} | Preds: {preds_bag.tolist()} | Probs: {np.round(probs_bag, 4).tolist()}")
