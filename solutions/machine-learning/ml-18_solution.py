"""Lời giải bài tập ML-18: Đánh giá Stratified K-Fold không rò rỉ, OOF và Bootstrap CI."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def evaluate_stratified_cv_oof(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    k_best: int = 8,
    seed: int = SEED,
) -> dict[str, object]:
    """Chạy Stratified K-Fold CV trong Pipeline sạch, thu OOF probs và tính Bootstrap 95% CI."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X phải có shape (n, d) và y phải có shape (n,).")
    if n_splits < 2:
        raise ValueError("n_splits phải >= 2.")

    n_samples, n_features = X_arr.shape
    k_eff = min(k_best, n_features)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    raw_fold_scores: list[float] = []
    fold_scores: list[float] = []
    oof_probs = np.empty(n_samples, dtype=np.float64)

    for train_idx, val_idx in skf.split(X_arr, y_arr):
        # Đóng gói SelectKBest và StandardScaler trong Pipeline để chỉ fit trên train_idx
        pipe = Pipeline(
            steps=[
                ("select", SelectKBest(score_func=f_classif, k=k_eff)),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )
        pipe.fit(X_arr[train_idx], y_arr[train_idx])
        val_probs = pipe.predict_proba(X_arr[val_idx])[:, 1]
        oof_probs[val_idx] = val_probs

        val_preds = (val_probs >= 0.5).astype(np.int64)
        acc_val = float(accuracy_score(y_arr[val_idx], val_preds))
        raw_fold_scores.append(acc_val)
        fold_scores.append(round(acc_val, 4))

    oof_preds = (oof_probs >= 0.5).astype(np.int64)
    oof_acc = float(accuracy_score(y_arr, oof_preds))

    # Bootstrap trên vector đúng/sai (0 hoặc 1) của dự đoán OOF
    hits = (oof_preds == y_arr).astype(np.float64)
    rng = np.random.default_rng(seed)
    n_boot = 500
    boot_accs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_idx = rng.integers(0, n_samples, size=n_samples)
        boot_accs[b] = float(np.mean(hits[boot_idx]))
    ci_low, ci_high = np.quantile(boot_accs, [0.025, 0.975])

    return {
        "fold_scores": fold_scores,
        "mean_fold_acc": round(float(np.mean(raw_fold_scores)), 4),
        "oof_acc": round(oof_acc, 4),
        "oof_ci_95": [round(float(ci_low), 4), round(float(ci_high), 4)],
    }


if __name__ == "__main__":
    X_demo, y_demo = make_classification(
        n_samples=180,
        n_features=20,
        n_informative=5,
        n_redundant=2,
        weights=[0.8, 0.2],
        random_state=SEED,
    )
    res = evaluate_stratified_cv_oof(X_demo, y_demo, n_splits=5, k_best=8, seed=SEED)
    print("Fold accuracies:", res["fold_scores"])
    print("Mean fold acc  :", res["mean_fold_acc"])
    print("OOF acc        :", res["oof_acc"])
    print("OOF 95% CI     :", res["oof_ci_95"])
