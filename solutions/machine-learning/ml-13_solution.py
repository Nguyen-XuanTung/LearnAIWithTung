"""Lời giải bài tập ML-13: Cài đặt Gradient Boosting hồi quy hỗ trợ L2 và L1."""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def gradient_boosting_fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_estimators: int = 10,
    learning_rate: float = 0.1,
    max_depth: int = 1,
    loss: str = "squared_error",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Huấn luyện Gradient Boosting hồi quy và trả về dự đoán (F_train, F_test)."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    X_te = np.asarray(X_test, dtype=np.float64)

    if X_tr.ndim != 2 or X_te.ndim != 2 or y_tr.ndim != 1:
        raise ValueError("X_train và X_test phải là mảng 2 chiều, y_train phải là mảng 1 chiều.")
    if X_tr.shape[0] == 0 or X_tr.shape[1] == 0 or X_te.shape[0] == 0:
        raise ValueError("X_train và X_test không được rỗng và phải có ít nhất 1 đặc trưng.")
    if X_tr.shape[0] != y_tr.shape[0]:
        raise ValueError("Số mẫu của X_train phải bằng độ dài y_train.")
    if X_tr.shape[1] != X_te.shape[1]:
        raise ValueError("Số đặc trưng của X_train và X_test phải khớp nhau.")
    if n_estimators < 1:
        raise ValueError("n_estimators phải >= 1.")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate phải > 0.")
    if max_depth < 1:
        raise ValueError("max_depth phải >= 1.")
    if loss not in ("squared_error", "absolute_error"):
        raise ValueError("loss chỉ hỗ trợ 'squared_error' hoặc 'absolute_error'.")

    init_val = float(np.mean(y_tr)) if loss == "squared_error" else float(np.median(y_tr))
    F_tr = np.full(X_tr.shape[0], init_val, dtype=np.float64)
    F_te = np.full(X_te.shape[0], init_val, dtype=np.float64)

    for m in range(n_estimators):
        # Giả phần dư chỉ trùng phần dư (y - F) khi dùng squared_error
        if loss == "squared_error":
            pseudo_residuals = y_tr - F_tr
        else:
            pseudo_residuals = np.sign(y_tr - F_tr)

        tree = DecisionTreeRegressor(max_depth=max_depth, random_state=random_state + m)
        tree.fit(X_tr, pseudo_residuals)

        leaf_tr = tree.apply(X_tr)
        leaf_te = tree.apply(X_te)
        leaf_updates: dict[int, float] = {}
        for lid in np.unique(leaf_tr):
            mask = leaf_tr == lid
            diff = y_tr[mask] - F_tr[mask]
            leaf_updates[int(lid)] = float(np.mean(diff)) if loss == "squared_error" else float(np.median(diff))

        step_tr = np.array([leaf_updates[int(lid)] for lid in leaf_tr], dtype=np.float64)
        step_te = np.array([leaf_updates[int(lid)] for lid in leaf_te], dtype=np.float64)
        F_tr = F_tr + learning_rate * step_tr
        F_te = F_te + learning_rate * step_te

    return F_tr, F_te


if __name__ == "__main__":
    X_tr = np.array([[40.0], [60.0], [80.0], [100.0]])
    y_tr = np.array([1.0, 2.0, 4.0, 5.0])
    X_te = np.array([[50.0], [90.0]])

    F_tr_l2, F_te_l2 = gradient_boosting_fit_predict(
        X_tr, y_tr, X_te, n_estimators=2, learning_rate=0.5, max_depth=1, loss="squared_error"
    )
    F_tr_l1, F_te_l1 = gradient_boosting_fit_predict(
        X_tr, np.array([1.0, 2.0, 4.0, 20.0]), X_te, n_estimators=2, learning_rate=0.5, max_depth=1, loss="absolute_error"
    )
    print("L2 test:", np.round(F_te_l2, 4).tolist())
    print("L1 outlier test:", np.round(F_te_l1, 4).tolist())
