"""Lời giải bài tập ML-04: Mini-batch Gradient Descent kèm Momentum."""

from __future__ import annotations

import numpy as np


def mini_batch_gd(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    n_epochs: int = 20,
    batch_size: int = 32,
    momentum: float = 0.9,
    seed: int = 42,
) -> dict[str, object]:
    """Tối ưu hồi quy tuyến tính theo MSE bằng Mini-batch Gradient Descent kèm Momentum."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("Ma trận X phải là mảng 2 chiều (n, d) khác rỗng.")
    n_samples, n_features = X_arr.shape
    if y_arr.shape != (n_samples,):
        raise ValueError(f"Vector y phải có shape ({n_samples},).")
    if lr <= 0.0:
        raise ValueError("Tốc độ học lr phải lớn hơn 0.")
    if n_epochs < 1:
        raise ValueError("Số epoch phải lớn hơn hoặc bằng 1.")
    if batch_size < 1:
        raise ValueError("Kích thước batch_size phải lớn hơn hoặc bằng 1.")
    if not (0.0 <= momentum < 1.0):
        raise ValueError("Hệ số momentum phải nằm trong nửa khoảng [0, 1).")

    eff_batch = min(int(batch_size), n_samples)
    rng = np.random.default_rng(seed)

    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    v_w = np.zeros(n_features, dtype=np.float64)
    v_b = 0.0
    updates = 0

    for _ in range(n_epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, eff_batch):
            idx = perm[start : start + eff_batch]
            X_b = X_arr[idx]
            y_b = y_arr[idx]
            b_len = X_b.shape[0]

            err = (X_b @ w + b) - y_b
            grad_w = (2.0 / b_len) * (X_b.T @ err)
            grad_b = float((2.0 / b_len) * np.sum(err))

            v_w = momentum * v_w + grad_w
            v_b = momentum * v_b + grad_b
            w = w - lr * v_w
            b = b - lr * v_b
            updates += 1

    final_loss = float(np.mean(((X_arr @ w + b) - y_arr) ** 2))
    return {
        "w": np.round(w, 4),
        "b": round(b, 4),
        "final_loss": round(final_loss, 6),
        "updates": updates,
    }


if __name__ == "__main__":
    rng_sample = np.random.default_rng(42)
    X_sample = rng_sample.normal(0.0, 1.0, size=(200, 2))
    y_sample = 2.5 * X_sample[:, 0] - 1.5 * X_sample[:, 1] + 0.8 + rng_sample.normal(0.0, 0.1, size=200)
    res = mini_batch_gd(X_sample, y_sample, lr=0.02, n_epochs=20, batch_size=32, momentum=0.9, seed=42)
    print("w:", res["w"].tolist(), "| b:", res["b"], "| final_loss:", res["final_loss"], "| updates:", res["updates"])  # type: ignore[union-attr]
