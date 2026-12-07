"""ML-04: Gradient Descent và các biến thể (Batch, SGD, Mini-batch và Momentum)."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

SEED = 42


def mse_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    """Tính hàm mất mát Mean Squared Error cho dự đoán tuyến tính X @ w + b."""
    preds = X @ w + b
    return float(np.mean((preds - y) ** 2))


def mse_gradients(X_batch: np.ndarray, y_batch: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    """Tính gradient của MSE theo trọng số w và hệ số chặn b trên một batch."""
    n_batch = X_batch.shape[0]
    err = (X_batch @ w + b) - y_batch
    grad_w = (2.0 / n_batch) * (X_batch.T @ err)
    grad_b = float((2.0 / n_batch) * np.sum(err))
    return grad_w, grad_b


# === SNIPPET: hand_example | Kiểm chứng ví dụ tính tay 3 mẫu (BGD và SGD) ===
def verify_hand_example() -> None:
    """Đối chiếu từng bước Batch GD và SGD trên tập 3 mẫu y = 2x + 1."""
    X_tiny = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)
    y_tiny = np.array([3.0, 5.0, 7.0], dtype=np.float64)
    lr = 0.1

    # 1. Batch GD: 1 epoch = 1 bước dùng toàn bộ 3 mẫu
    w_bgd = np.array([0.0], dtype=np.float64)
    b_bgd = 0.0
    loss_init = mse_loss(X_tiny, y_tiny, w_bgd, b_bgd)
    gw, gb = mse_gradients(X_tiny, y_tiny, w_bgd, b_bgd)
    w_bgd = w_bgd - lr * gw
    b_bgd = b_bgd - lr * gb
    loss_bgd = mse_loss(X_tiny, y_tiny, w_bgd, b_bgd)
    print(f"Ví dụ tay - Ban đầu: loss = {loss_init:.4f}")
    print(
        f"Ví dụ tay - BGD sau 1 epoch: grad_w = {gw[0]:.4f}, grad_b = {gb:.4f} -> "
        f"w = {w_bgd[0]:.4f}, b = {b_bgd:.4f}, loss = {loss_bgd:.4f}"
    )

    # 2. SGD: 1 epoch = 3 bước đi lần lượt qua từng mẫu i = 0, 1, 2
    w_sgd = np.array([0.0], dtype=np.float64)
    b_sgd = 0.0
    for idx in range(len(y_tiny)):
        gw_i, gb_i = mse_gradients(X_tiny[idx : idx + 1], y_tiny[idx : idx + 1], w_sgd, b_sgd)
        w_sgd = w_sgd - lr * gw_i
        b_sgd = b_sgd - lr * gb_i
        print(
            f"Ví dụ tay - SGD bước {idx + 1} (mẫu {idx + 1}): "
            f"grad_w = {gw_i[0]:.4f}, grad_b = {gb_i:.4f} -> w = {w_sgd[0]:.4f}, b = {b_sgd:.4f}"
        )
    loss_sgd = mse_loss(X_tiny, y_tiny, w_sgd, b_sgd)
    print(f"Ví dụ tay - SGD cuối epoch 1: loss = {loss_sgd:.5f}")


# === SNIPPET: scratch | Cài đặt Batch GD, SGD và Mini-batch GD (+ Momentum) bằng NumPy ===
def run_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    n_epochs: int = 40,
    batch_size: int | None = None,
    momentum: float = 0.0,
    lr_decay: float = 0.0,
    shuffle: bool = True,
    seed: int = SEED,
) -> dict[str, object]:
    """Tối ưu hồi quy tuyến tính bằng Batch GD, SGD hoặc Mini-batch GD kèm Momentum.

    - Nếu batch_size is None hoặc batch_size >= n: chạy Batch GD.
    - Nếu batch_size == 1: chạy Stochastic Gradient Descent (SGD).
    - Nếu 1 < batch_size < n: chạy Mini-batch Gradient Descent.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X phải là ma trận 2 chiều (n, d) khác rỗng.")
    n_samples, n_features = X_arr.shape
    if y_arr.shape != (n_samples,):
        raise ValueError(f"y phải là vector 1 chiều có kích thước ({n_samples},).")

    if lr <= 0.0:
        raise ValueError("Tốc độ học lr phải lớn hơn 0.")
    if lr_decay < 0.0:
        raise ValueError("Hệ số giảm tốc độ học lr_decay phải lớn hơn hoặc bằng 0.")
    if n_epochs < 1:
        raise ValueError("Số epoch phải lớn hơn hoặc bằng 1.")
    if not (0.0 <= momentum < 1.0):
        raise ValueError("Hệ số momentum phải nằm trong [0, 1).")

    eff_batch = n_samples if batch_size is None or batch_size >= n_samples else int(batch_size)
    if eff_batch < 1:
        raise ValueError("batch_size phải lớn hơn hoặc bằng 1.")

    rng = np.random.default_rng(seed)
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    v_w = np.zeros(n_features, dtype=np.float64)
    v_b = 0.0

    loss_history = [mse_loss(X_arr, y_arr, w, b)]
    total_updates = 0

    for _ in range(n_epochs):
        # Xáo trộn chỉ số mỗi epoch để các mini-batch không lặp lại cùng thứ tự thiên lệch
        indices = rng.permutation(n_samples) if (shuffle and eff_batch < n_samples) else np.arange(n_samples)
        for start in range(0, n_samples, eff_batch):
            batch_idx = indices[start : start + eff_batch]
            grad_w, grad_b = mse_gradients(X_arr[batch_idx], y_arr[batch_idx], w, b)

            # Giảm tốc độ học theo tổng số bước cập nhật để hạn chế dao động của SGD/Mini-batch
            eta_t = lr / (1.0 + lr_decay * total_updates)
            v_w = momentum * v_w + grad_w
            v_b = momentum * v_b + grad_b

            w = w - eta_t * v_w
            b = b - eta_t * v_b
            total_updates += 1

        loss_history.append(mse_loss(X_arr, y_arr, w, b))

    return {
        "w": w,
        "b": b,
        "loss_history": np.array(loss_history, dtype=np.float64),
        "final_loss": loss_history[-1],
        "total_updates": total_updates,
    }


# === SNIPPET: library | So sánh với nghiệm chính xác lstsq và sklearn SGDRegressor ===
def compare_with_library(X: np.ndarray, y: np.ndarray, n_epochs: int = 40, seed: int = SEED) -> dict[str, object]:
    """Đối chiếu nghiệm OLS (np.linalg.lstsq) và SGDRegressor của scikit-learn."""
    X_aug = np.column_stack([X, np.ones(X.shape[0], dtype=np.float64)])
    theta_ols, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    w_ols, b_ols = theta_ols[:-1], float(theta_ols[-1])
    mse_ols = mse_loss(X, y, w_ols, b_ols)

    # Đặt tol=None để chạy đúng n_epochs giống vòng lặp thủ công, thuận tiện so sánh công bằng
    sgd_sk = SGDRegressor(
        loss="squared_error",
        penalty=None,
        learning_rate="invscaling",
        eta0=0.05,
        power_t=0.25,
        max_iter=n_epochs,
        tol=None,
        random_state=seed,
    )
    sgd_sk.fit(X, y)
    mse_sk = float(mean_squared_error(y, sgd_sk.predict(X)))

    return {
        "w_ols": w_ols,
        "b_ols": b_ols,
        "mse_ols": mse_ols,
        "w_sk": sgd_sk.coef_,
        "b_sk": float(sgd_sk.intercept_[0]),
        "mse_sk": mse_sk,
    }


def demonstrate_feature_scaling(seed: int = SEED) -> None:
    """Minh họa lý do cần chuẩn hóa đặc trưng khi dùng Gradient Descent."""
    rng = np.random.default_rng(seed)
    n = 300
    # Hai đặc trưng có thang đo lệch nhau 1000 lần
    x1 = rng.uniform(0.0, 1000.0, size=n)
    x2 = rng.uniform(0.0, 1.0, size=n)
    X_raw = np.column_stack([x1, x2])
    y_raw = 0.02 * x1 + 5.0 * x2 + 1.0 + rng.normal(0.0, 0.5, size=n)

    # Dùng lr nhỏ để không phân kỳ trên dữ liệu chưa chuẩn hóa
    res_unscaled = run_gradient_descent(X_raw, y_raw, lr=1e-6, n_epochs=40, batch_size=32, seed=seed)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    res_scaled = run_gradient_descent(X_scaled, y_raw, lr=0.05, n_epochs=40, batch_size=32, seed=seed)

    print("\n=== 3. Tác động của chuẩn hóa đặc trưng (Feature Scaling) ===")
    print(f"Chưa chuẩn hóa (lr=1e-6, 40 epochs): MSE = {res_unscaled['final_loss']:.4f}")
    print(f"Đã StandardScaler (lr=0.05, 40 epochs): MSE = {res_scaled['final_loss']:.4f}")


def main() -> None:
    print("=== 1. Kiểm chứng ví dụ tính tay (n=3) ===")
    verify_hand_example()

    rng = np.random.default_rng(SEED)
    n_samples, n_features = 600, 3
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    w_true = np.array([3.0, -2.0, 1.5], dtype=np.float64)
    b_true = 4.0
    y = X @ w_true + b_true + rng.normal(0.0, 0.3, size=n_samples)

    n_epochs = 15
    res_bgd = run_gradient_descent(X, y, lr=0.1, n_epochs=n_epochs, batch_size=None)
    res_sgd = run_gradient_descent(X, y, lr=0.02, n_epochs=n_epochs, batch_size=1, lr_decay=0.002)
    res_mb = run_gradient_descent(X, y, lr=0.05, n_epochs=n_epochs, batch_size=32, lr_decay=0.002)
    res_mom = run_gradient_descent(X, y, lr=0.02, n_epochs=n_epochs, batch_size=32, momentum=0.9, lr_decay=0.002)
    lib = compare_with_library(X, y, n_epochs=n_epochs)

    print(f"\n=== 2. So sánh các biến thể trên tập dữ liệu (n={n_samples}, d={n_features}, {n_epochs} epochs) ===")
    print(f"Nghiệm OLS (np.linalg.lstsq): w = {np.round(lib['w_ols'], 4).tolist()}, b = {lib['b_ols']:.4f}, MSE = {lib['mse_ols']:.6f}")
    print(
        f"Batch GD (B={n_samples}, lr=0.1)     : updates = {res_bgd['total_updates']:>5}, "
        f"w = {np.round(res_bgd['w'], 4).tolist()}, b = {res_bgd['b']:.4f}, MSE = {res_bgd['final_loss']:.6f}"
    )
    print(
        f"SGD (B=1, lr=0.02, decay)     : updates = {res_sgd['total_updates']:>5}, "
        f"w = {np.round(res_sgd['w'], 4).tolist()}, b = {res_sgd['b']:.4f}, MSE = {res_sgd['final_loss']:.6f}"
    )
    print(
        f"Mini-batch (B=32, lr=0.05)    : updates = {res_mb['total_updates']:>5}, "
        f"w = {np.round(res_mb['w'], 4).tolist()}, b = {res_mb['b']:.4f}, MSE = {res_mb['final_loss']:.6f}"
    )
    print(
        f"Mini-batch + Momentum (0.9)   : updates = {res_mom['total_updates']:>5}, "
        f"w = {np.round(res_mom['w'], 4).tolist()}, b = {res_mom['b']:.4f}, MSE = {res_mom['final_loss']:.6f}"
    )
    print(
        f"sklearn SGDRegressor          : w = {np.round(lib['w_sk'], 4).tolist()}, "
        f"b = {lib['b_sk']:.4f}, MSE = {lib['mse_sk']:.6f}"
    )

    demonstrate_feature_scaling()


if __name__ == "__main__":
    main()
