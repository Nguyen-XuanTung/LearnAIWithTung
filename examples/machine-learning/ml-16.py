"""ML-16: Điều chuẩn L1 (Lasso), L2 (Ridge) và Elastic Net."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: scratch | Cài đặt Ridge và Elastic Net / Lasso (Coordinate Descent) từ đầu bằng NumPy ===
def soft_thresholding(z: float, gamma: float) -> float:
    """Toán tử ngưỡng mềm S(z, gamma) = sign(z) * max(|z| - gamma, 0) cho chuẩn L1."""
    if z > gamma:
        return z - gamma
    if z < -gamma:
        return z + gamma
    return 0.0


def fit_ridge_scratch(X: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, object]:
    """Khớp hồi quy Ridge bằng cách tâm hóa dữ liệu để không phạt hệ số chặn (bias)."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("Ma trận X phải là mảng 2 chiều khác rỗng.")
    if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("Vector y phải là mảng 1 chiều khớp số mẫu với X.")
    if alpha < 0.0:
        raise ValueError("Hệ số điều chuẩn alpha phải không âm.")

    # Tâm hóa X và y giúp tách riêng hệ số chặn, tránh ép dự đoán về 0 khi y có mức nền lớn
    x_mean = X_arr.mean(axis=0)
    y_mean = float(y_arr.mean())
    X_c = X_arr - x_mean
    y_c = y_arr - y_mean

    d = X_arr.shape[1]
    if alpha == 0.0:
        weights, _, _, _ = np.linalg.lstsq(X_c, y_c, rcond=None)
    else:
        # Cộng alpha * I đảm bảo ma trận xác định dương ngay cả khi X_c suy biến hoặc d > n
        gram = X_c.T @ X_c + alpha * np.eye(d, dtype=np.float64)
        rhs = X_c.T @ y_c
        weights = np.linalg.solve(gram, rhs)

    bias = y_mean - float(x_mean @ weights)
    return {"weights": weights, "bias": bias, "alpha": float(alpha)}


def fit_elastic_net_cd_scratch(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    l1_ratio: float = 1.0,
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> dict[str, object]:
    """Khớp Lasso (l1_ratio=1.0) hoặc Elastic Net bằng thuật toán Coordinate Descent."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("Ma trận X phải là mảng 2 chiều khác rỗng.")
    if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("Vector y phải là mảng 1 chiều khớp số mẫu với X.")
    if alpha < 0.0:
        raise ValueError("Hệ số điều chuẩn alpha phải không âm.")
    if not (0.0 <= l1_ratio <= 1.0):
        raise ValueError("Tỷ lệ trộn l1_ratio phải nằm trong đoạn [0, 1].")

    x_mean = X_arr.mean(axis=0)
    y_mean = float(y_arr.mean())
    X_c = X_arr - x_mean
    y_c = y_arr - y_mean

    n, d = X_c.shape
    weights = np.zeros(d, dtype=np.float64)
    # Lưu sẵn phần dư r = y_c - X_c @ w để mỗi bước cập nhật tọa độ chỉ tốn O(n)
    residual = y_c.copy()
    col_sq_norm = np.sum(X_c * X_c, axis=0) / n

    l1_penalty = alpha * l1_ratio
    l2_penalty = alpha * (1.0 - l1_ratio)

    n_iters = 0
    for iteration in range(1, max_iter + 1):
        n_iters = iteration
        max_change = 0.0
        for j in range(d):
            w_old = weights[j]
            col_j = X_c[:, j]
            # Khôi phục phần dư loại trừ đóng góp hiện tại của đặc trưng thứ j
            r_partial = residual + col_j * w_old
            rho_j = float(col_j @ r_partial) / n
            denom = float(col_sq_norm[j]) + l2_penalty

            if denom <= 1e-12:
                w_new = 0.0
            else:
                w_new = soft_thresholding(rho_j, l1_penalty) / denom

            if w_new != w_old:
                weights[j] = w_new
                residual = r_partial - col_j * w_new
                max_change = max(max_change, abs(w_new - w_old))

        if max_change < tol:
            break

    bias = y_mean - float(x_mean @ weights)
    return {
        "weights": weights,
        "bias": bias,
        "alpha": float(alpha),
        "l1_ratio": float(l1_ratio),
        "n_iters": n_iters,
    }


def predict_linear_scratch(model: dict[str, object], X: np.ndarray) -> np.ndarray:
    """Dự đoán đầu ra tuyến tính y_hat = X @ w + b."""
    X_arr = np.asarray(X, dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    bias = float(model["bias"])  # type: ignore[arg-type]
    return X_arr @ weights + bias


# === SNIPPET: library | Pipeline chuẩn hóa và chọn siêu tham số bằng Cross-Validation ===
def benchmark_regularized_pipelines(seed: int = SEED) -> dict[str, dict[str, float]]:
    """So sánh OLS, RidgeCV, LassoCV và ElasticNetCV trên dữ liệu nhiều đặc trưng lệch thang đo."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = 120, 30
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))

    # Tạo sự chênh lệch thang đo giữa các cột để kiểm chứng vai trò bắt buộc của StandardScaler
    X[:, 0] *= 50.0
    X[:, 1] *= 0.02

    # Chỉ 5 đặc trưng đầu thực sự mang tín hiệu, 25 đặc trưng còn lại là nhiễu thuần túy
    w_true = np.zeros(n_features, dtype=np.float64)
    w_true[:5] = np.array([0.08, 120.0, 2.2, -1.8, 1.5])
    y = 5.0 + X @ w_true + rng.normal(0.0, 1.2, size=n_samples)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.35, random_state=seed)

    ridge_alphas = np.logspace(-2, 4, 40)
    models = {
        "OLS": LinearRegression(),
        "RidgeCV": RidgeCV(alphas=ridge_alphas, cv=5),
        "LassoCV": LassoCV(cv=5, random_state=seed, max_iter=5000),
        "ElasticNetCV": ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8, 0.95], cv=5, random_state=seed, max_iter=5000),
    }

    summary: dict[str, dict[str, float]] = {}
    for name, estimator in models.items():
        # Đóng gói StandardScaler vào Pipeline để thống kê mean/std chỉ học trên từng training fold
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", estimator)])
        pipe.fit(X_train, y_train)
        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)
        reg_step = pipe.named_steps["reg"]
        coef = np.asarray(reg_step.coef_, dtype=np.float64)
        nnz = int(np.sum(np.abs(coef) > 1e-6))
        chosen_alpha = float(getattr(reg_step, "alpha_", 0.0))
        summary[name] = {
            "train_mse": float(mean_squared_error(y_train, train_pred)),
            "test_mse": float(mean_squared_error(y_test, test_pred)),
            "l2_norm": float(np.linalg.norm(coef)),
            "nnz": float(nnz),
            "alpha": chosen_alpha,
        }
    return summary


# === SNIPPET: collinearity | Hiệu ứng gom nhóm và quỹ đạo trọng số khi đặc trưng đa cộng tuyến ===
def compare_collinear_features(seed: int = SEED) -> list[dict[str, object]]:
    """Minh họa cách OLS, Ridge, Lasso và Elastic Net xử lý cặp đặc trưng tương quan cực mạnh."""
    rng = np.random.default_rng(seed)
    n = 100
    z1 = rng.normal(0.0, 1.0, size=n)
    z2 = rng.normal(0.0, 1.0, size=n)
    # x1 và x2 gần như trùng nhau (tương quan > 0.99), x3 và x4 độc lập trong đó x4 là nhiễu
    x1 = z1 + rng.normal(0.0, 0.05, size=n)
    x2 = z1 + rng.normal(0.0, 0.05, size=n)
    x3 = z2
    x4 = rng.normal(0.0, 1.0, size=n)
    X = np.column_stack([x1, x2, x3, x4])
    y = 3.0 * z1 - 2.0 * z2 + rng.normal(0.0, 0.5, size=n)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    candidates = [
        ("OLS", LinearRegression()),
        ("Ridge(alpha=2.0)", Ridge(alpha=2.0)),
        ("Lasso(alpha=0.08)", Lasso(alpha=0.08, max_iter=5000)),
        ("ElasticNet(alpha=0.14, l1_ratio=0.55)", ElasticNet(alpha=0.14, l1_ratio=0.55, max_iter=5000)),
    ]
    rows: list[dict[str, object]] = []
    for name, est in candidates:
        est.fit(X_tr_s, y_tr)
        te_mse = float(mean_squared_error(y_te, est.predict(X_te_s)))
        rows.append(
            {
                "model": name,
                "coef": np.round(est.coef_, 4).tolist(),
                "test_mse": round(te_mse, 4),
            }
        )
    return rows


def main() -> None:
    # 1. Đối chiếu nghiệm tính tay trên 4 điểm trực chuẩn với Scikit-learn
    X_hand = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    y_hand = np.array([4.0, 0.0, -2.0, -2.0])

    print("=== 1. Kiểm chứng ví dụ tính bằng tay (n = 4, d = 2, X^T X = 4I) ===")
    ols_sk = LinearRegression().fit(X_hand, y_hand)
    ridge_scratch = fit_ridge_scratch(X_hand, y_hand, alpha=4.0)
    ridge_sk = Ridge(alpha=4.0).fit(X_hand, y_hand)
    lasso_scratch = fit_elastic_net_cd_scratch(X_hand, y_hand, alpha=1.2, l1_ratio=1.0)
    lasso_sk = Lasso(alpha=1.2, max_iter=5000).fit(X_hand, y_hand)
    en_scratch = fit_elastic_net_cd_scratch(X_hand, y_hand, alpha=2.0, l1_ratio=0.5)
    en_sk = ElasticNet(alpha=2.0, l1_ratio=0.5, max_iter=5000).fit(X_hand, y_hand)

    print(f"OLS (sklearn)         : w = {np.round(ols_sk.coef_, 4).tolist()}, b = {ols_sk.intercept_:.4f}")
    print(
        f"Ridge(4.0) scratch    : w = {np.round(ridge_scratch['weights'], 4).tolist()}, "
        f"b = {ridge_scratch['bias']:.4f} | diff sklearn = "
        f"{np.max(np.abs(np.asarray(ridge_scratch['weights']) - ridge_sk.coef_)):.2e}"
    )
    print(
        f"Lasso(1.2) scratch    : w = {np.round(lasso_scratch['weights'], 4).tolist()}, "
        f"b = {lasso_scratch['bias']:.4f} | diff sklearn = "
        f"{np.max(np.abs(np.asarray(lasso_scratch['weights']) - lasso_sk.coef_)):.2e}"
    )
    print(
        f"ElasticNet(2.0, 0.5)  : w = {np.round(en_scratch['weights'], 4).tolist()}, "
        f"b = {en_scratch['bias']:.4f} | diff sklearn = "
        f"{np.max(np.abs(np.asarray(en_scratch['weights']) - en_sk.coef_)):.2e}"
    )

    # 2. Thực nghiệm bài toán nhiều đặc trưng nhiễu và lệch thang đo
    print("\n=== 2. So sánh Pipeline trên dữ liệu d = 30 (5 đặc trưng thật + 25 nhiễu) ===")
    summary = benchmark_regularized_pipelines()
    for name, m in summary.items():
        print(
            f"{name:<13} | alpha={m['alpha']:>7.4f} | Train MSE={m['train_mse']:>6.4f} | "
            f"Test MSE={m['test_mse']:>6.4f} | ||w||_2={m['l2_norm']:>6.3f} | nnz={int(m['nnz']):>2}/30"
        )

    # 3. So sánh xử lý đa cộng tuyến (grouping effect vs sparsity)
    print("\n=== 3. Xử lý đa cộng tuyến mạnh giữa x1 và x2 (x4 là nhiễu) ===")
    for row in compare_collinear_features():
        print(f"{row['model']:<36} | w = {row['coef']} | Test MSE = {row['test_mse']:.4f}")


if __name__ == "__main__":
    main()
