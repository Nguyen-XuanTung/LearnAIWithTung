"""ML-03: Hồi quy tuyến tính (Linear Regression) với SVD/lstsq và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.linear_model import LinearRegression

SEED = 42


def _add_bias_column(X: np.ndarray) -> np.ndarray:
    """Ghép thêm cột toàn số 1 vào bên trái ma trận đặc trưng X (n, d) -> (n, d + 1)."""
    ones = np.ones((X.shape[0], 1), dtype=np.float64)
    return np.hstack([ones, X])


# === SNIPPET: scratch | Cài đặt Hồi quy tuyến tính từ đầu bằng np.linalg.lstsq ===
class LinearRegressionScratch:
    """Hồi quy tuyến tính OLS giải bằng phân rã SVD qua np.linalg.lstsq."""

    def __init__(self) -> None:
        self.weights_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.rank_: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegressionScratch:
        """Ước lượng trọng số w và hệ số chặn b trên dữ liệu X (n, d), y (n,)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X phải là ma trận 2 chiều khác rỗng với shape (n, d).")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("y phải là vector 1 chiều có độ dài bằng số hàng của X.")

        # Ghép cột 1 để học đồng thời hệ số chặn b và vector trọng số w
        X_aug = _add_bias_column(X_arr)

        # Dùng lstsq (dựa trên SVD) thay vì inv(X_aug.T @ X_aug) để tránh bình phương
        # số điều kiện kappa(X_aug) và xử lý an toàn trường hợp suy biến/đa cộng tuyến
        theta, _, rank, _ = np.linalg.lstsq(X_aug, y_arr, rcond=None)
        self.intercept_ = float(theta[0])
        self.weights_ = theta[1:]
        self.rank_ = int(rank)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán biến mục tiêu cho ma trận đặc trưng X (n, d)."""
        if self.weights_ is None or self.intercept_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.weights_.shape[0]:
            raise ValueError(
                f"X phải là ma trận 2 chiều có {self.weights_.shape[0]} đặc trưng."
            )
        return X_arr @ self.weights_ + self.intercept_


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính MSE, RMSE và hệ số xác định R^2."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.ndim != 1 or y_t.shape != y_p.shape:
        raise ValueError("y_true và y_pred phải là vector 1 chiều có cùng kích thước.")
    residuals = y_t - y_p
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    tss = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if np.isclose(tss, 0.0):
        raise ValueError("Phương sai của y_true bằng 0 nên R^2 không xác định.")
    rss = float(np.sum(residuals ** 2))
    r2 = float(1.0 - rss / tss)
    return {"mse": mse, "rmse": rmse, "r2": r2}


# === SNIPPET: library | Huấn luyện và đối chiếu với scikit-learn LinearRegression ===
def fit_with_sklearn(X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """Huấn luyện LinearRegression chuẩn của scikit-learn (dùng SVD qua scipy.linalg.lstsq)."""
    model = LinearRegression(fit_intercept=True)
    model.fit(X_train, y_train)
    return model


# === SNIPPET: stability | So sánh ổn định số học: lstsq (SVD) vs inv(X.T @ X) ===
def compare_numerical_stability(eps: float = 1e-8) -> dict[str, float]:
    """So sánh sai số tham số khi cột đặc trưng bị đa cộng tuyến gần như hoàn toàn."""
    rng = np.random.default_rng(SEED)
    n = 100
    x1 = rng.normal(loc=0.0, scale=1.0, size=n)
    # x2 gần như trùng x1 (sai khác cỡ eps), tạo số điều kiện rất lớn
    x2 = x1 + eps * rng.normal(loc=0.0, scale=1.0, size=n)
    X = np.column_stack([x1, x2])
    X_aug = _add_bias_column(X)

    # Tham số thật: b = 1.5, w1 = 2.0, w2 = -1.0 (không thêm nhiễu để cô lập sai số dấu phẩy động)
    theta_true = np.array([1.5, 2.0, -1.0], dtype=np.float64)
    y = X_aug @ theta_true

    # Cách 1 (không khuyến nghị): nghịch đảo trực tiếp ma trận Gram X_aug.T @ X_aug
    gram = X_aug.T @ X_aug
    theta_inv = np.linalg.inv(gram) @ (X_aug.T @ y)

    # Cách 2 (khuyến nghị): giải trực tiếp bằng SVD qua np.linalg.lstsq
    theta_lstsq, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)

    cond_x = float(np.linalg.cond(X_aug))
    cond_gram = float(np.linalg.cond(gram))

    return {
        "cond_X": cond_x,
        "cond_gram": cond_gram,
        "err_inv": float(np.linalg.norm(theta_inv - theta_true)),
        "err_lstsq": float(np.linalg.norm(theta_lstsq - theta_true)),
        "resid_inv": float(np.linalg.norm(X_aug @ theta_inv - y)),
        "resid_lstsq": float(np.linalg.norm(X_aug @ theta_lstsq - y)),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Kiểm chứng khớp hoàn toàn với ví dụ tính bằng tay (n = 4, d = 1)
    X_hand = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_hand = np.array([2.0, 3.0, 5.0, 6.0])

    scratch_hand = LinearRegressionScratch().fit(X_hand, y_hand)
    sklearn_hand = fit_with_sklearn(X_hand, y_hand)

    y_pred_hand = scratch_hand.predict(X_hand)
    metrics_hand = compute_regression_metrics(y_hand, y_pred_hand)
    residuals_hand = y_hand - y_pred_hand

    print("=== 1. Ví dụ tính bằng tay (n=4, d=1) ===")
    print(f"Scratch  -> w = {scratch_hand.weights_[0]:.4f}, b = {scratch_hand.intercept_:.4f}")
    print(f"Sklearn  -> w = {sklearn_hand.coef_[0]:.4f}, b = {sklearn_hand.intercept_:.4f}")
    print("Dự đoán y_hat:", np.round(y_pred_hand, 4).tolist())
    print("Phần dư (y - y_hat):", np.round(residuals_hand, 4).tolist())
    print(f"Tổng phần dư = {np.sum(residuals_hand):.6f}")
    print(
        f"MSE = {metrics_hand['mse']:.4f}, RMSE = {metrics_hand['rmse']:.4f}, "
        f"R^2 = {metrics_hand['r2']:.4f}"
    )

    # 2. Hồi quy đa biến trên dữ liệu tổng hợp (n = 120, d = 3)
    n_samples, n_features = 120, 3
    X_syn = rng.normal(loc=0.0, scale=2.0, size=(n_samples, n_features))
    true_w = np.array([3.5, -2.0, 0.8])
    true_b = 4.2
    noise = rng.normal(loc=0.0, scale=0.5, size=n_samples)
    y_syn = X_syn @ true_w + true_b + noise

    # Chia train/test theo tỷ lệ 80/20 (96 mẫu train, 24 mẫu test)
    split_idx = 96
    X_train, X_test = X_syn[:split_idx], X_syn[split_idx:]
    y_train, y_test = y_syn[:split_idx], y_syn[split_idx:]

    scratch_multi = LinearRegressionScratch().fit(X_train, y_train)
    sklearn_multi = fit_with_sklearn(X_train, y_train)

    y_pred_scratch = scratch_multi.predict(X_test)
    y_pred_sklearn = sklearn_multi.predict(X_test)
    m_scratch = compute_regression_metrics(y_test, y_pred_scratch)
    m_sklearn = compute_regression_metrics(y_test, y_pred_sklearn)

    max_param_diff = max(
        float(np.max(np.abs(scratch_multi.weights_ - sklearn_multi.coef_))),
        abs(float(scratch_multi.intercept_) - float(sklearn_multi.intercept_)),
    )

    print("\n=== 2. Hồi quy đa biến trên tập Test (d=3) ===")
    print("Trọng số thật:     ", true_w.tolist(), "| b thật =", true_b)
    print("Scratch w_hat:     ", np.round(scratch_multi.weights_, 4).tolist(), "| b_hat =", round(scratch_multi.intercept_, 4))
    print("Scikit-learn coef_:", np.round(sklearn_multi.coef_, 4).tolist(), "| intercept_ =", round(float(sklearn_multi.intercept_), 4))
    print(f"Độ lệch tham số tối đa giữa Scratch và Sklearn: {max_param_diff:.2e}")
    print(f"Test Scratch -> RMSE = {m_scratch['rmse']:.4f}, R^2 = {m_scratch['r2']:.4f}")
    print(f"Test Sklearn -> RMSE = {m_sklearn['rmse']:.4f}, R^2 = {m_sklearn['r2']:.4f}")

    # 3. Thực nghiệm ổn định số học khi ma trận có đa cộng tuyến mạnh
    stab = compare_numerical_stability(eps=1e-8)
    print("\n=== 3. Ổn định số học: lstsq (SVD) vs inv(X.T @ X) ===")
    print(f"Số điều kiện cond(X_aug)           = {stab['cond_X']:.3e}")
    print(f"Số điều kiện cond(X_aug.T @ X_aug) = {stab['cond_gram']:.3e}")
    print(f"Chuẩn phần dư ||X*theta - y||      -> inv: {stab['resid_inv']:.4e} | lstsq: {stab['resid_lstsq']:.4e}")
    print(f"Sai số tham số ||theta - true||    -> inv: {stab['err_inv']:.4e} | lstsq: {stab['err_lstsq']:.4e}")


if __name__ == "__main__":
    main()
