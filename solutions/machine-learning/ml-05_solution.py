"""Lời giải bài tập ML-05: Chọn bậc đa thức tối ưu bằng tập Validation và NumPy."""

from __future__ import annotations

import numpy as np


def _build_poly_design(x: np.ndarray, degree: int) -> np.ndarray:
    """Tạo ma trận thiết kế Vandermonde [1, x, x^2, ..., x^degree]."""
    return np.vander(x, N=degree + 1, increasing=True)


def select_best_polynomial_degree(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    degrees: list[int],
) -> dict[str, object]:
    """Đánh giá nhiều bậc đa thức trên tập train/val với chuẩn hóa không rò rỉ dữ liệu."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    x_va = np.asarray(x_val, dtype=np.float64)
    y_va = np.asarray(y_val, dtype=np.float64)

    if x_tr.ndim != 1 or x_tr.size == 0 or y_tr.shape != x_tr.shape:
        raise ValueError("x_train và y_train phải là mảng 1 chiều khác rỗng và cùng số mẫu.")
    if x_va.ndim != 1 or x_va.size == 0 or y_va.shape != x_va.shape:
        raise ValueError("x_val và y_val phải là mảng 1 chiều khác rỗng và cùng số mẫu.")
    if not degrees or any(int(d) < 0 for d in degrees):
        raise ValueError("Danh sách degrees phải khác rỗng và không chứa bậc âm.")

    records: list[dict[str, float | int]] = []
    best_degree: int | None = None
    best_val_mse = float("inf")

    for raw_deg in degrees:
        deg = int(raw_deg)
        Phi_tr = _build_poly_design(x_tr, deg)
        Phi_va = _build_poly_design(x_va, deg)

        if deg >= 1:
            # Tính mean/std chỉ từ tập train để tránh rò rỉ dữ liệu từ tập validation
            mean = Phi_tr[:, 1:].mean(axis=0)
            raw_std = Phi_tr[:, 1:].std(axis=0)
            std = np.where(raw_std > 1e-12, raw_std, 1.0)
            Phi_tr_scaled = Phi_tr.copy()
            Phi_va_scaled = Phi_va.copy()
            Phi_tr_scaled[:, 1:] = (Phi_tr[:, 1:] - mean) / std
            Phi_va_scaled[:, 1:] = (Phi_va[:, 1:] - mean) / std
        else:
            Phi_tr_scaled = Phi_tr
            Phi_va_scaled = Phi_va

        weights, _, _, _ = np.linalg.lstsq(Phi_tr_scaled, y_tr, rcond=None)
        train_mse = float(np.mean((y_tr - Phi_tr_scaled @ weights) ** 2))
        val_mse = float(np.mean((y_va - Phi_va_scaled @ weights) ** 2))

        records.append(
            {
                "degree": deg,
                "train_mse": round(train_mse, 6),
                "val_mse": round(val_mse, 6),
            }
        )
        # Ưu tiên bậc nhỏ hơn nếu val_mse bằng nhau (nguyên tắc Occam's razor)
        if val_mse < best_val_mse - 1e-12 or (
            abs(val_mse - best_val_mse) <= 1e-12 and (best_degree is None or deg < best_degree)
        ):
            best_val_mse = val_mse
            best_degree = deg

    return {
        "best_degree": best_degree,
        "records": records,
    }


if __name__ == "__main__":
    x_tr_sample = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    y_tr_sample = np.array([4.3, 0.9, 1.0, 3.1, 5.7])
    x_va_sample = np.array([-1.5, 0.5, 3.0])
    y_va_sample = np.array([2.5, 1.5, 11.5])
    res = select_best_polynomial_degree(x_tr_sample, y_tr_sample, x_va_sample, y_va_sample, [1, 2, 3])
    print("best_degree:", res["best_degree"])
    print("records:", res["records"])
