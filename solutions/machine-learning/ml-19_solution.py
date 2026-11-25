"""Lời giải bài tập ML-19: Tìm kiếm siêu tham số trên Validation CV không chạm Test."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def tune_svc_on_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    param_candidates: list[dict[str, float]],
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, object]:
    """Đánh giá danh sách cấu hình (C, gamma) trên StratifiedKFold của X_train rồi refit để dự đoán X_test."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train)
    X_te = np.asarray(X_test, dtype=np.float64)

    if X_tr.ndim != 2 or X_te.ndim != 2 or y_tr.ndim != 1:
        raise ValueError("X_train và X_test phải là mảng 2 chiều, y_train phải là mảng 1 chiều.")
    if X_tr.shape[0] == 0 or X_te.shape[0] == 0:
        raise ValueError("X_train và X_test không được rỗng.")
    if X_tr.shape[0] != y_tr.shape[0]:
        raise ValueError("Số mẫu của X_train phải khớp với độ dài y_train.")
    if X_tr.shape[1] != X_te.shape[1]:
        raise ValueError("Số đặc trưng của X_train và X_test phải bằng nhau.")
    if len(np.unique(y_tr)) < 2:
        raise ValueError("y_train phải có ít nhất 2 lớp phân biệt.")
    if n_splits < 2:
        raise ValueError("n_splits phải >= 2.")
    if not param_candidates:
        raise ValueError("param_candidates không được rỗng.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_scores: list[float] = []
    best_idx = 0
    best_score = -np.inf

    for idx, cand in enumerate(param_candidates):
        if "C" not in cand or "gamma" not in cand:
            raise ValueError("Mỗi cấu hình phải có khóa 'C' và 'gamma'.")
        c_val = float(cand["C"])
        g_val = float(cand["gamma"])
        if c_val <= 0.0 or g_val <= 0.0:
            raise ValueError("C và gamma phải > 0.")

        # Đưa StandardScaler vào Pipeline để tránh rò rỉ dữ liệu giữa các fold
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=c_val, gamma=g_val, random_state=random_state)),
        ])
        fold_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)
        mean_score = float(np.mean(fold_scores))
        cv_scores.append(round(mean_score, 4))

        if mean_score > best_score:
            best_score = mean_score
            best_idx = idx

    best_params = {
        "C": float(param_candidates[best_idx]["C"]),
        "gamma": float(param_candidates[best_idx]["gamma"]),
    }

    # Chỉ refit trên toàn bộ X_train sau khi đã chốt siêu tham số tốt nhất từ CV
    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=best_params["C"], gamma=best_params["gamma"], random_state=random_state)),
    ])
    final_pipe.fit(X_tr, y_tr)
    test_scores = final_pipe.decision_function(X_te)

    return {
        "best_params": best_params,
        "best_cv_auc": round(float(best_score), 4),
        "cv_scores": cv_scores,
        "test_scores": np.round(test_scores, 4).tolist(),
    }


if __name__ == "__main__":
    X, y = make_classification(
        n_samples=240,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        weights=[0.7, 0.3],
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    candidates = [
        {"C": 0.1, "gamma": 0.1},
        {"C": 1.0, "gamma": 0.05},
        {"C": 10.0, "gamma": 0.05},
        {"C": 50.0, "gamma": 0.01},
    ]
    result = tune_svc_on_cv(X_tr, y_tr, X_te, candidates, n_splits=5, random_state=42)
    test_auc = round(float(roc_auc_score(y_te, result["test_scores"])), 4)
    print("Best params:", result["best_params"])
    print("CV AUCs:", result["cv_scores"])
    print("Best CV AUC:", result["best_cv_auc"], "| Hold-out Test AUC:", test_auc)
