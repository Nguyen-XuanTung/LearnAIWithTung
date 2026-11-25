"""ML-06: Hồi quy Logistic (Logistic Regression) từ lý thuyết đến thực nghiệm."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: sigmoid_bce | Hàm Sigmoid ổn định số học và Binary Cross-Entropy ===
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Tính hàm Sigmoid ổn định số học, tránh tràn số khi |z| rất lớn."""
    z_arr = np.asarray(z, dtype=np.float64)
    # Tách hai nhánh z >= 0 và z < 0 để exp(...) luôn nhận số mũ <= 0, không bị overflow
    pos_mask = z_arr >= 0.0
    out = np.empty_like(z_arr, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z_arr[pos_mask]))
    exp_z = np.exp(z_arr[~pos_mask])
    out[~pos_mask] = exp_z / (1.0 + exp_z)
    return out


def bce_from_logits(z: np.ndarray, y: np.ndarray) -> float:
    """Tính trung bình Binary Cross-Entropy trực tiếp từ logits z để tránh log(0)."""
    z_arr = np.asarray(z, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    # Biến đổi đại số max(z, 0) - y*z + log(1 + exp(-|z|)) tương đương exact BCE nhưng an toàn số học
    loss = np.maximum(z_arr, 0.0) - y_arr * z_arr + np.log1p(np.exp(-np.abs(z_arr)))
    return float(np.mean(loss))


def bce_from_probs(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    """Tính Binary Cross-Entropy từ xác suất dự đoán, có cắt ngưỡng eps để tránh log(0)."""
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


# === SNIPPET: scratch | Tự cài đặt Hồi quy Logistic bằng NumPy (Gradient Descent) ===
class LogisticRegressionScratch:
    """Hồi quy Logistic nhị phân huấn luyện bằng Batch Gradient Descent có điều chuẩn L2."""

    def __init__(self, lr: float = 0.1, n_iters: int = 1000, l2_lambda: float = 0.0) -> None:
        if lr <= 0.0:
            raise ValueError("Tốc độ học lr phải lớn hơn 0.")
        if n_iters < 1:
            raise ValueError("Số vòng lặp n_iters phải >= 1.")
        if l2_lambda < 0.0:
            raise ValueError("Hệ số điều chuẩn l2_lambda phải >= 0.")
        self.lr = lr
        self.n_iters = n_iters
        self.l2_lambda = l2_lambda
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải có dạng (n, d) khác rỗng và y phải có dạng (n,) khớp số mẫu.")
        if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
            raise ValueError("Nhãn y chỉ được phép nhận giá trị 0 hoặc 1.")

        n_samples, n_features = X_arr.shape
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            logits = X_arr @ self.w + self.b
            probs = sigmoid(logits)
            reg_term = (self.l2_lambda / (2.0 * n_samples)) * float(np.sum(self.w ** 2))
            self.loss_history.append(bce_from_logits(logits, y_arr) + reg_term)

            error = probs - y_arr
            # Không áp dụng phạt L2 lên hệ số chặn b để tránh dịch chuyển thiên lệch mặt phân chia
            dw = (X_arr.T @ error) / n_samples + (self.l2_lambda / n_samples) * self.w
            db = float(np.mean(error))

            self.w -= self.lr * dw
            self.b -= self.lr * db

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Cần gọi fit() trước khi dự đoán.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.w.shape[0]:
            raise ValueError("X phải có dạng (m, d) khớp số đặc trưng lúc huấn luyện.")
        logits = X_arr @ self.w + self.b
        return sigmoid(logits)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


# === SNIPPET: library | Huấn luyện bằng scikit-learn và phân tích ngưỡng quyết định ===
def run_sklearn_and_threshold_analysis() -> None:
    """So sánh NumPy scratch với scikit-learn trên dữ liệu 2D và khảo sát ngưỡng phân loại."""
    rng = np.random.default_rng(SEED)
    n_per_class = 100

    # Tạo 2 đặc trưng có thang đo khác hẳn nhau (giờ tự học 0..10 và điểm thi thử 0..100)
    # để minh họa vì sao cần chuẩn hóa dữ liệu trước khi dùng điều chuẩn L2
    x0_neg = rng.normal(loc=3.0, scale=1.2, size=n_per_class)
    x1_neg = rng.normal(loc=48.0, scale=12.0, size=n_per_class)
    x0_pos = rng.normal(loc=6.5, scale=1.2, size=n_per_class)
    x1_pos = rng.normal(loc=74.0, scale=12.0, size=n_per_class)

    X = np.vstack([
        np.column_stack([x0_neg, x1_neg]),
        np.column_stack([x0_pos, x1_pos]),
    ])
    y = np.concatenate([np.zeros(n_per_class, dtype=np.int64), np.ones(n_per_class, dtype=np.int64)])

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    # Tách thêm tập validation riêng từ phần huấn luyện để chọn ngưỡng, không chọn ngưỡng trên tập test
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=SEED
    )

    # Chỉ tính mean và std trên tập train để tránh rò rỉ dữ liệu (data leakage)
    train_mean = X_train.mean(axis=0)
    train_std = X_train.std(axis=0)
    X_train_scaled = (X_train - train_mean) / train_std
    X_test_scaled = (X_test - train_mean) / train_std

    # Tham số C=1.0 trong scikit-learn tương ứng l2_lambda = 1/C = 1.0 trong hàm mục tiêu chia cho n
    scratch = LogisticRegressionScratch(lr=0.5, n_iters=1500, l2_lambda=1.0)
    scratch.fit(X_train_scaled, y_train)

    sk_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, random_state=SEED)),
    ])
    sk_pipe.fit(X_train, y_train)
    sk_clf = sk_pipe.named_steps["clf"]

    scratch_probs = scratch.predict_proba(X_test_scaled)
    sk_val_probs = sk_pipe.predict_proba(X_val)[:, 1]
    sk_probs = sk_pipe.predict_proba(X_test)[:, 1]

    print("\n=== Đối chiếu NumPy Scratch và scikit-learn (C=1.0) ===")
    print(f"Scratch w = {np.round(scratch.w, 6).tolist()}, b = {scratch.b:.6f}")
    print(f"Sklearn w = {np.round(sk_clf.coef_[0], 6).tolist()}, b = {float(sk_clf.intercept_[0]):.6f}")
    print(f"Sai khác xác suất tối đa trên test: {np.max(np.abs(scratch_probs - sk_probs)):.2e}")
    print(f"Test Log-Loss (Scratch): {bce_from_probs(y_test, scratch_probs):.6f}")
    print(f"Test Log-Loss (Sklearn): {log_loss(y_test, sk_probs):.6f}")

    print("\n=== Đánh đổi Precision / Recall theo ngưỡng quyết định trên tập validation ===")
    best_tau, best_val_f1 = 0.5, -1.0
    for tau in (0.3, 0.5, 0.7):
        y_val_pred = (sk_val_probs >= tau).astype(np.int64)
        acc = accuracy_score(y_val, y_val_pred)
        prec = precision_score(y_val, y_val_pred, zero_division=0)
        rec = recall_score(y_val, y_val_pred, zero_division=0)
        f1 = f1_score(y_val, y_val_pred, zero_division=0)
        print(f"Val tau={tau:.1f} -> Acc={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}")
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_tau = tau

    y_test_best = (sk_probs >= best_tau).astype(np.int64)
    print(
        f"Đánh giá một lần trên tập test với tau*={best_tau:.1f}: "
        f"Acc={accuracy_score(y_test, y_test_best):.4f}, "
        f"Precision={precision_score(y_test, y_test_best, zero_division=0):.4f}, "
        f"Recall={recall_score(y_test, y_test_best, zero_division=0):.4f}, "
        f"F1={f1_score(y_test, y_test_best, zero_division=0):.4f}"
    )


def main() -> None:
    # 1. Kiểm chứng Sigmoid ổn định số học với giá trị cực lớn và cực âm
    z_extreme = np.array([-1000.0, -1.5, 0.0, 1.5, 1000.0])
    sig_extreme = sigmoid(z_extreme)
    print("=== Kiểm chứng Sigmoid ổn định số học ===")
    print("z =", z_extreme.tolist())
    print("sigmoid(z) =", [round(float(v), 6) for v in sig_extreme])

    # 2. Khớp ví dụ tính bằng tay trên 4 mẫu 1 chiều
    X_hand = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y_hand = np.array([0.0, 0.0, 1.0, 1.0])

    step_model = LogisticRegressionScratch(lr=1.0, n_iters=1, l2_lambda=0.0).fit(X_hand, y_hand)
    z_after_1 = X_hand @ step_model.w + step_model.b
    probs_after_1 = sigmoid(z_after_1)
    loss_after_1 = bce_from_logits(z_after_1, y_hand)

    print("\n=== Đối chiếu ví dụ tính bằng tay (4 mẫu, lr=1.0) ===")
    print(f"Bước 0 (w=0.0, b=0.0) -> Loss = {step_model.loss_history[0]:.6f}")
    print(f"Sau 1 bước -> w = {float(step_model.w[0]):.6f}, b = {step_model.b:.6f}")
    print("Xác suất sau 1 bước:", [round(float(p), 6) for p in probs_after_1])
    print(f"Loss sau 1 bước = {loss_after_1:.6f}")
    print(f"Log-odds tại x=2.0 là z=1.5 -> odds = {float(np.exp(1.5)):.6f}, exp(w) = {float(np.exp(step_model.w[0])):.6f}")

    # Đối chiếu bce_from_probs với sklearn.metrics.log_loss
    if not np.isclose(bce_from_probs(y_hand, probs_after_1), log_loss(y_hand, probs_after_1)):
        raise AssertionError("BCE tự cài đặt không khớp với sklearn.metrics.log_loss.")

    # 3. Chạy thực nghiệm 2D và phân tích ngưỡng
    run_sklearn_and_threshold_analysis()


if __name__ == "__main__":
    main()
