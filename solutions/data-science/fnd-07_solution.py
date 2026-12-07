"""Lời giải bài tập FND-07: Tối ưu hàm bậc hai bằng Gradient Descent."""

from __future__ import annotations

import numpy as np


def optimize_quadratic(
    A: np.ndarray,
    b: np.ndarray,
    w0: np.ndarray,
    lr: float,
    n_steps: int,
    tol: float = 1e-6,
) -> dict[str, object]:
    """Tối ưu hàm lồi L(w) = 0.5 * w^T A w - b^T w với gradient A w - b."""
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    w = np.asarray(w0, dtype=np.float64).copy()

    if lr <= 0.0:
        raise ValueError("Tốc độ học lr phải lớn hơn 0.")
    if n_steps < 1:
        raise ValueError("Số bước n_steps phải lớn hơn hoặc bằng 1.")
    if A_arr.ndim != 2 or A_arr.shape[0] == 0 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("Ma trận A phải là ma trận vuông 2 chiều khác rỗng.")
    d = A_arr.shape[0]
    if b_arr.shape != (d,) or w.shape != (d,):
        raise ValueError(f"Vector b và w0 phải có shape ({d},).")
    if not np.all(np.isfinite(A_arr)) or not np.all(np.isfinite(b_arr)) or not np.all(np.isfinite(w)):
        raise ValueError("Đầu vào A, b, w0 phải chứa toàn giá trị hữu hạn.")
    if not np.allclose(A_arr, A_arr.T, atol=1e-9):
        raise ValueError("Ma trận A phải đối xứng.")

    steps_done = 0
    for _ in range(n_steps):
        grad = A_arr @ w - b_arr
        if float(np.linalg.norm(grad, ord=2)) < tol:
            break
        w_next = w - lr * grad
        if not np.all(np.isfinite(w_next)):
            raise ValueError("Quá trình tối ưu bị phân kỳ (sinh giá trị không hữu hạn).")
        w = w_next
        steps_done += 1

    final_loss = float(0.5 * (w @ A_arr @ w) - (b_arr @ w))
    return {
        "w": np.round(w, 6),
        "loss": round(final_loss, 6),
        "steps": steps_done,
    }


if __name__ == "__main__":
    A_sample = np.array([[1.0, 0.0], [0.0, 9.0]])
    b_sample = np.array([2.0, 18.0])
    w0_sample = np.array([0.0, 0.0])
    result = optimize_quadratic(A_sample, b_sample, w0_sample, lr=0.1, n_steps=200)
    print("w:", result["w"].tolist(), "| loss:", result["loss"], "| steps:", result["steps"])  # type: ignore[union-attr]
