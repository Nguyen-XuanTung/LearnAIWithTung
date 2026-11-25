"""ML-05: Hồi quy đa thức và đánh đổi Bias-Variance."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 42


# === SNIPPET: scratch | Cài đặt Hồi quy đa thức từ đầu bằng NumPy ===
def build_poly_features_1d(x: np.ndarray, degree: int) -> np.ndarray:
    """Tạo ma trận thiết kế Phi shape (n, degree + 1) gồm các cột [1, x, x^2, ..., x^p]."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or x_arr.size == 0:
        raise ValueError("Vector đầu vào x phải là mảng 1 chiều khác rỗng.")
    if degree < 0:
        raise ValueError("Bậc đa thức degree phải lớn hơn hoặc bằng 0.")
    # Dùng lũy thừa tăng dần giúp giữ nguyên cột hệ số chặn ở chỉ số 0
    return np.vander(x_arr, N=degree + 1, increasing=True)


def fit_polynomial_scratch(
    x: np.ndarray,
    y: np.ndarray,
    degree: int,
    standardize: bool = False,
) -> dict[str, object]:
    """Khớp hồi quy đa thức bằng SVD/lstsq để tránh mất ổn định số khi các cột x^k tương quan cao."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError("Vector mục tiêu y phải cùng số lượng mẫu với x.")

    Phi = build_poly_features_1d(x_arr, degree)
    col_mean = np.zeros(degree + 1, dtype=np.float64)
    col_std = np.ones(degree + 1, dtype=np.float64)

    if standardize and degree >= 1:
        # Chỉ chuẩn hóa các cột x^1..x^p, giữ nguyên cột bias toàn 1 để không chia cho 0
        col_mean[1:] = Phi[:, 1:].mean(axis=0)
        raw_std = Phi[:, 1:].std(axis=0)
        col_std[1:] = np.where(raw_std > 1e-12, raw_std, 1.0)
        Phi_scaled = Phi.copy()
        Phi_scaled[:, 1:] = (Phi[:, 1:] - col_mean[1:]) / col_std[1:]
    else:
        Phi_scaled = Phi

    # Giải bình phương tối thiểu qua phân rã SVD thay vì nghịch đảo trực tiếp (Phi^T Phi)^(-1)
    weights, _, rank, _ = np.linalg.lstsq(Phi_scaled, y_arr, rcond=None)
    return {
        "degree": degree,
        "weights": weights,
        "standardize": standardize,
        "col_mean": col_mean,
        "col_std": col_std,
        "rank": int(rank),
    }


def predict_polynomial_scratch(model: dict[str, object], x_new: np.ndarray) -> np.ndarray:
    """Dự đoán giá trị mục tiêu trên dữ liệu mới bằng các tham số đã khớp."""
    degree = int(model["degree"])  # type: ignore[arg-type]
    weights = np.asarray(model["weights"], dtype=np.float64)
    Phi = build_poly_features_1d(np.asarray(x_new, dtype=np.float64), degree)
    if bool(model["standardize"]) and degree >= 1:
        col_mean = np.asarray(model["col_mean"], dtype=np.float64)
        col_std = np.asarray(model["col_std"], dtype=np.float64)
        Phi = Phi.copy()
        Phi[:, 1:] = (Phi[:, 1:] - col_mean[1:]) / col_std[1:]
    return Phi @ weights


# === SNIPPET: library | Dùng PolynomialFeatures và Pipeline trong Scikit-learn ===
def evaluate_sklearn_polynomial(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    degree: int,
) -> dict[str, float]:
    """Đóng gói PolynomialFeatures -> StandardScaler -> LinearRegression trong Pipeline để chống rò rỉ dữ liệu."""
    # Đặt include_bias=False vì LinearRegression đã tự học hệ số chặn (intercept)
    pipe = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", LinearRegression()),
        ]
    )
    pipe.fit(x_train.reshape(-1, 1), y_train)
    train_pred = pipe.predict(x_train.reshape(-1, 1))
    val_pred = pipe.predict(x_val.reshape(-1, 1))
    return {
        "degree": float(degree),
        "train_mse": float(mean_squared_error(y_train, train_pred)),
        "val_mse": float(mean_squared_error(y_val, val_pred)),
    }


# === SNIPPET: bias_variance | Thực nghiệm phân rã Bias-Variance bằng mô phỏng Monte Carlo ===
def run_bias_variance_mc(
    degrees: list[int],
    n_datasets: int = 200,
    n_train: int = 30,
    noise_std: float = 0.3,
    seed: int = SEED,
) -> list[dict[str, float]]:
    """Ước lượng thực nghiệm Bias^2, Variance và Test MSE trên hàm thật y = sin(pi * x) + eps."""
    rng = np.random.default_rng(seed)
    x_test = np.linspace(-0.8, 0.8, 100)
    y_true_test = np.sin(np.pi * x_test)

    # Sinh sẵn M tập huấn luyện độc lập để mọi bậc đa thức được so sánh công bằng trên cùng dữ liệu
    train_sets_x = rng.uniform(-1.0, 1.0, size=(n_datasets, n_train))
    train_noise = rng.normal(0.0, noise_std, size=(n_datasets, n_train))
    train_sets_y = np.sin(np.pi * train_sets_x) + train_noise

    # Sinh nhiễu độc lập cho tập kiểm thử để kiểm chứng công thức phân rã tổng sai số
    test_noise = rng.normal(0.0, noise_std, size=(n_datasets, x_test.shape[0]))
    y_test_noisy = y_true_test[None, :] + test_noise

    results: list[dict[str, float]] = []
    for deg in degrees:
        preds = np.zeros((n_datasets, x_test.shape[0]), dtype=np.float64)
        train_mses = np.zeros(n_datasets, dtype=np.float64)
        for m in range(n_datasets):
            model = fit_polynomial_scratch(train_sets_x[m], train_sets_y[m], degree=deg, standardize=True)
            train_pred = predict_polynomial_scratch(model, train_sets_x[m])
            train_mses[m] = float(np.mean((train_sets_y[m] - train_pred) ** 2))
            preds[m] = predict_polynomial_scratch(model, x_test)

        mean_pred = preds.mean(axis=0)
        bias_sq = float(np.mean((mean_pred - y_true_test) ** 2))
        variance = float(np.mean(np.var(preds, axis=0)))
        empirical_test_mse = float(np.mean((y_test_noisy - preds) ** 2))
        noise_var = noise_std ** 2
        results.append(
            {
                "degree": float(deg),
                "train_mse": float(train_mses.mean()),
                "bias_sq": bias_sq,
                "variance": variance,
                "noise_var": noise_var,
                "decomposed_sum": bias_sq + variance + noise_var,
                "test_mse": empirical_test_mse,
            }
        )
    return results


def main() -> None:
    # 1. Kiểm chứng ví dụ tính bằng tay trên 5 điểm dữ liệu
    x_hand = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    y_hand = np.array([4.3, 0.9, 1.0, 3.1, 5.7])
    x_extrap = np.array([3.0])
    y_true_extrap = 1.0 + 0.5 * 3.0 + 1.0 * (3.0 ** 2)  # = 11.5

    print("=== 1. Kiểm chứng ví dụ tính tay (n = 5) ===")
    for deg in (1, 2, 3):
        model = fit_polynomial_scratch(x_hand, y_hand, degree=deg, standardize=False)
        y_pred_train = predict_polynomial_scratch(model, x_hand)
        train_mse = float(np.mean((y_hand - y_pred_train) ** 2))
        pred_extrap = float(predict_polynomial_scratch(model, x_extrap)[0])
        extrap_sq_err = (y_true_extrap - pred_extrap) ** 2
        w_round = np.round(model["weights"], 4).tolist()  # type: ignore[arg-type]
        print(
            f"Bậc {deg}: w = {w_round} | Train MSE = {train_mse:.4f} | "
            f"Dự đoán tại x=3: {pred_extrap:.4f} (sai số bình phương = {extrap_sq_err:.4f})"
        )

    # 2. Thực nghiệm Scikit-learn Pipeline trên bài toán hồi quy phi tuyến (n = 80)
    rng = np.random.default_rng(SEED)
    x_all = rng.uniform(-1.0, 1.0, size=80)
    y_all = np.cos(1.5 * np.pi * x_all) + rng.normal(0.0, 0.25, size=80)
    x_tr, x_va, y_tr, y_va = train_test_split(x_all, y_all, test_size=0.3, random_state=SEED)

    print("\n=== 2. Đường cong Train MSE và Validation MSE theo bậc (Scikit-learn Pipeline) ===")
    for deg in (1, 2, 3, 4, 6, 10, 14):
        metrics = evaluate_sklearn_polynomial(x_tr, y_tr, x_va, y_va, degree=deg)
        print(
            f"Bậc {int(metrics['degree']):>2}: Train MSE = {metrics['train_mse']:.4f} | "
            f"Val MSE = {metrics['val_mse']:.4f}"
        )

    # 3. Thực nghiệm phân rã Bias-Variance bằng Monte Carlo (M = 200 tập huấn luyện)
    print("\n=== 3. Phân rã Bias-Variance thực nghiệm (y = sin(pi*x) + eps, sigma^2 = 0.0900) ===")
    bv_rows = run_bias_variance_mc([1, 2, 3, 5, 7, 11])
    for row in bv_rows:
        print(
            f"Bậc {int(row['degree']):>2} | TrainMSE={row['train_mse']:.4f} | "
            f"Bias^2={row['bias_sq']:.4f} | Var={row['variance']:.4f} | "
            f"Tổng(B^2+V+s^2)={row['decomposed_sum']:.4f} | TestMSE={row['test_mse']:.4f}"
        )


if __name__ == "__main__":
    main()
