"""ML-15: Support Vector Machine (SVM) từ lề cực đại, Hinge Loss đến Kernel RBF."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_circles
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


# === SNIPPET: hinge_scratch | Tự cài đặt Linear SVM bằng Subgradient Descent trên Hinge Loss ===
def hinge_objective(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    C: float = 1.0,
) -> float:
    """Tính hàm mục tiêu Soft-Margin SVM: 0.5 * ||w||^2 + C * sum(max(0, 1 - y*(w^T x + b)))."""
    margins = y * (X @ w + b)
    hinge_losses = np.maximum(0.0, 1.0 - margins)
    return float(0.5 * np.sum(w ** 2) + C * np.sum(hinge_losses))


class LinearSVMScratch:
    """Linear Soft-Margin SVM huấn luyện bằng Subgradient Descent trên hàm mục tiêu gốc."""

    def __init__(self, C: float = 1.0, lr: float = 0.01, n_iters: int = 1000) -> None:
        if C <= 0.0:
            raise ValueError("Siêu tham số C phải lớn hơn 0.")
        if lr <= 0.0:
            raise ValueError("Tốc độ học lr phải lớn hơn 0.")
        if n_iters < 1:
            raise ValueError("Số vòng lặp n_iters phải >= 1.")
        self.C = C
        self.lr = lr
        self.n_iters = n_iters
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearSVMScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải có dạng (n, d) và y phải có dạng (n,).")
        if not np.all((y_arr == -1.0) | (y_arr == 1.0)):
            raise ValueError("Nhãn y của SVM phải thuộc tập {-1, +1}.")

        _, n_features = X_arr.shape
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        self.loss_history = []

        for step in range(self.n_iters):
            margins = y_arr * (X_arr @ self.w + self.b)
            self.loss_history.append(hinge_objective(X_arr, y_arr, self.w, self.b, self.C))

            # Chỉ những mẫu vi phạm lề (y_i * (w^T x_i + b) < 1) đóng góp vào subgradient của Hinge Loss
            active = margins < 1.0
            if np.any(active):
                dw = self.w - self.C * (X_arr[active].T @ y_arr[active])
                db = -self.C * float(np.sum(y_arr[active]))
            else:
                dw = self.w.copy()
                db = 0.0

            # Giảm nhẹ tốc độ học ở các bước sau để subgradient ổn định quanh nghiệm lồi
            step_lr = self.lr / (1.0 + 0.005 * step)
            self.w -= step_lr * dw
            self.b -= step_lr * db

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Cần gọi fit() trước khi dự đoán.")
        return np.asarray(X, dtype=np.float64) @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores >= 0.0, 1, -1)


# === SNIPPET: soft_margin_c | Ảnh hưởng của chuẩn hóa dữ liệu và siêu tham số C trong Soft-Margin SVM ===
def run_soft_margin_and_scaling_experiment() -> None:
    """So sánh tác động của StandardScaler và siêu tham số C trên dữ liệu 2D có nhiễu biên."""
    rng = np.random.default_rng(SEED)
    n_per_class = 80

    # Hai đặc trưng có thang đo chênh lệch ~100 lần để kiểm chứng lỗi quên chuẩn hóa
    X_neg = np.column_stack([
        rng.normal(loc=3.0, scale=1.1, size=n_per_class),
        rng.normal(loc=320.0, scale=95.0, size=n_per_class),
    ])
    X_pos = np.column_stack([
        rng.normal(loc=5.8, scale=1.1, size=n_per_class),
        rng.normal(loc=580.0, scale=95.0, size=n_per_class),
    ])
    X = np.vstack([X_neg, X_pos])
    y = np.concatenate([np.full(n_per_class, -1, dtype=np.int64), np.full(n_per_class, 1, dtype=np.int64)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )

    # So sánh trực tiếp LinearSVMScratch với SVC(kernel="linear", C=1.0) trên dữ liệu đã chuẩn hóa
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    scratch_svm = LinearSVMScratch(C=1.0, lr=0.02, n_iters=1500).fit(X_train_scaled, y_train)
    svc_linear = SVC(kernel="linear", C=1.0, random_state=SEED).fit(X_train_scaled, y_train)

    print("\n=== Đối chiếu LinearSVMScratch và SVC(kernel='linear', C=1.0) ===")
    print(f"Scratch: w = {np.round(scratch_svm.w, 4).tolist()}, b = {scratch_svm.b:.4f}, "
          f"Test Acc = {accuracy_score(y_test, scratch_svm.predict(X_test_scaled)):.4f}")
    print(f"SVC:     w = {np.round(svc_linear.coef_[0], 4).tolist()}, b = {float(svc_linear.intercept_[0]):.4f}, "
          f"Test Acc = {accuracy_score(y_test, svc_linear.predict(X_test_scaled)):.4f}")

    # Kiểm chứng tác động của chuẩn hóa khi dùng RBF SVM trên dữ liệu lệch thang đo
    raw_rbf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED).fit(X_train, y_train)
    scaled_rbf = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED)),
    ]).fit(X_train, y_train)
    print("\n=== Tác động của StandardScaler lên RBF SVM ===")
    print(f"RBF không chuẩn hóa -> Test Acc = {accuracy_score(y_test, raw_rbf.predict(X_test)):.4f}")
    print(f"RBF có Pipeline     -> Test Acc = {accuracy_score(y_test, scaled_rbf.predict(X_test)):.4f}")

    # Khảo sát đánh đổi độ rộng lề và số support vectors theo C
    print("\n=== Khảo sát siêu tham số C trong Linear SVM (trên dữ liệu đã chuẩn hóa) ===")
    for c_val in (0.01, 1.0, 100.0):
        clf = SVC(kernel="linear", C=c_val, random_state=SEED).fit(X_train_scaled, y_train)
        w_norm = float(np.linalg.norm(clf.coef_[0]))
        margin_width = 2.0 / w_norm
        n_sv = int(np.sum(clf.n_support_))
        train_acc = accuracy_score(y_train, clf.predict(X_train_scaled))
        test_acc = accuracy_score(y_test, clf.predict(X_test_scaled))
        print(
            f"C={c_val:<6} -> ||w||={w_norm:.4f}, lề 2/||w||={margin_width:.4f}, "
            f"n_SV={n_sv:<3}, Train Acc={train_acc:.4f}, Test Acc={test_acc:.4f}"
        )


# === SNIPPET: rbf_kernel | Kernel Trick và khảo sát gamma trên dữ liệu phi tuyến ===
def manual_rbf_matrix(X_a: np.ndarray, X_b: np.ndarray, gamma: float) -> np.ndarray:
    """Tính ma trận Gram Kernel RBF: K(x, x') = exp(-gamma * ||x - x'||^2)."""
    sq_dists = (
        np.sum(X_a ** 2, axis=1, keepdims=True)
        + np.sum(X_b ** 2, axis=1)
        - 2.0 * (X_a @ X_b.T)
    )
    return np.exp(-gamma * np.maximum(0.0, sq_dists))


def run_kernel_experiment() -> None:
    """So sánh các loại Kernel trên bài toán vòng tròn đồng tâm và khảo sát gamma."""
    X_circles, y_bin = make_circles(
        n_samples=300, factor=0.45, noise=0.12, random_state=SEED
    )
    y_circles = np.where(y_bin == 1, 1, -1)

    X_train, X_test, y_train, y_test = train_test_split(
        X_circles, y_circles, test_size=0.25, stratify=y_circles, random_state=SEED
    )

    print("\n=== So sánh các Kernel trên dữ liệu vòng tròn đồng tâm (make_circles) ===")
    kernels = [
        ("Linear", SVC(kernel="linear", C=1.0, random_state=SEED)),
        ("Poly (degree=2)", SVC(kernel="poly", degree=2, coef0=1.0, C=1.0, random_state=SEED)),
        ("RBF (gamma='scale')", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED)),
    ]
    for name, svm_clf in kernels:
        pipe = Pipeline([("scaler", StandardScaler()), ("svm", svm_clf)])
        pipe.fit(X_train, y_train)
        n_sv = int(np.sum(pipe.named_steps["svm"].n_support_))
        train_acc = accuracy_score(y_train, pipe.predict(X_train))
        test_acc = accuracy_score(y_test, pipe.predict(X_test))
        print(f"{name:<20} -> n_SV={n_sv:<3}, Train Acc={train_acc:.4f}, Test Acc={test_acc:.4f}")

    print("\n=== Khảo sát siêu tham số gamma của RBF Kernel (C=1.0) ===")
    for gamma_val in (0.05, 1.0, 20.0):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=1.0, gamma=gamma_val, random_state=SEED)),
        ])
        pipe.fit(X_train, y_train)
        n_sv = int(np.sum(pipe.named_steps["svm"].n_support_))
        train_acc = accuracy_score(y_train, pipe.predict(X_train))
        test_acc = accuracy_score(y_test, pipe.predict(X_test))
        print(
            f"gamma={gamma_val:<5} -> n_SV={n_sv:<3}/{len(X_train)}, "
            f"Train Acc={train_acc:.4f}, Test Acc={test_acc:.4f}"
        )


def main() -> None:
    # 1. Đối chiếu ví dụ tính bằng tay 3 mẫu (Hard-Margin KKT + 1 bước Hinge Subgradient)
    X_hand = np.array([[1.0, 1.0], [3.0, 1.0], [4.0, 3.0]])
    y_hand = np.array([-1.0, 1.0, 1.0])

    hard_svc = SVC(kernel="linear", C=1e6, random_state=SEED).fit(X_hand, y_hand)
    w_hard = hard_svc.coef_[0]
    b_hard = float(hard_svc.intercept_[0])
    margin_hard = 2.0 / float(np.linalg.norm(w_hard))

    print("=== Đối chiếu ví dụ tính bằng tay: Hard-Margin SVM & KKT (3 mẫu) ===")
    print(f"w = {np.round(w_hard, 6).tolist()}, b = {b_hard:.6f}, độ rộng lề = {margin_hard:.6f}")
    print(f"Chỉ số Support Vectors: {hard_svc.support_.tolist()}")
    print(f"Hệ số đối ngẫu y_i * alpha_i = {np.round(hard_svc.dual_coef_[0], 6).tolist()}")

    # 1 bước Subgradient Descent không suy giảm lr (chạy n_iters=1 với lr=0.1, C=1.0)
    w0 = np.zeros(2, dtype=np.float64)
    b0 = 0.0
    j0 = hinge_objective(X_hand, y_hand, w0, b0, C=1.0)
    step1_svm = LinearSVMScratch(C=1.0, lr=0.1, n_iters=1).fit(X_hand, y_hand)
    j1 = hinge_objective(X_hand, y_hand, step1_svm.w, step1_svm.b, C=1.0)

    print("\n=== Đối chiếu 1 bước Subgradient Descent trên Hinge Loss (C=1.0, lr=0.1) ===")
    print(f"Bước 0 (w=[0, 0], b=0) -> J(0) = {j0:.6f}")
    print(f"Sau 1 bước -> w = {np.round(step1_svm.w, 6).tolist()}, b = {step1_svm.b:.6f}")
    print(f"J(1) = {j1:.6f}")

    # Kiểm chứng công thức Kernel RBF thủ công so với sklearn trên 2 điểm đầu
    K_manual = manual_rbf_matrix(X_hand[:2], X_hand[:2], gamma=0.5)
    K_sklearn = rbf_kernel(X_hand[:2], X_hand[:2], gamma=0.5)
    if not np.allclose(K_manual, K_sklearn):
        raise AssertionError("Ma trận RBF thủ công không khớp với sklearn.metrics.pairwise.rbf_kernel.")
    print(f"RBF Kernel K(x1, x2) với gamma=0.5: {K_manual[0, 1]:.6f} (exp(-2) = {np.exp(-2.0):.6f})")

    # 2. Thực nghiệm Soft-Margin, chuẩn hóa dữ liệu và C
    run_soft_margin_and_scaling_experiment()

    # 3. Thực nghiệm Kernel phi tuyến và gamma
    run_kernel_experiment()


if __name__ == "__main__":
    main()
