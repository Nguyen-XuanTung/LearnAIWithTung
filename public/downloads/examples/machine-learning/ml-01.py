"""ML-01: Machine Learning là gì? Minh họa từ đầu bằng NumPy và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

SEED = 42


# === SNIPPET: scratch | Học tham số từ dữ liệu bằng NumPy (Từ đầu) ===
def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tính sai số toàn phương trung bình MSE giữa giá trị mục tiêu thật và giá trị dự đoán."""
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true và y_pred phải có cùng kích thước.")
    return float(np.mean((y_true - y_pred) ** 2))


def rule_based_predict(X: np.ndarray, slope: float = 1.5, bias: float = 1.0) -> np.ndarray:
    """Dự đoán theo quy tắc cố định do lập trình viên tự chọn, không học từ dữ liệu."""
    return slope * X[:, 0] + bias


class SimpleLinearPredictor:
    """Mô hình hồi quy 1 biến học tham số (w, b) để tối thiểu hóa MSE."""

    def __init__(self) -> None:
        self.w_: float | None = None
        self.b_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleLinearPredictor":
        # Kiểm tra quy ước chuẩn (n, d) với d = 1 để tránh lỗi truyền mảng 1 chiều
        if X.ndim != 2 or X.shape[1] != 1:
            raise ValueError("X phải là ma trận 2 chiều có kích thước (n, 1).")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y phải là vector 1 chiều có độ dài bằng số hàng của X.")

        x_vec = X[:, 0].astype(np.float64)
        y_vec = y.astype(np.float64)
        x_mean = float(np.mean(x_vec))
        y_mean = float(np.mean(y_vec))

        # Căn giữa đặc trưng trước khi tính hệ số góc giúp nghiệm ổn định và tường minh
        x_centered = x_vec - x_mean
        denom = float(np.sum(x_centered ** 2))
        if denom == 0.0:
            raise ValueError("Đặc trưng đầu vào không đổi, không thể xác định hệ số góc.")

        self.w_ = float(np.sum(x_centered * (y_vec - y_mean)) / denom)
        self.b_ = y_mean - self.w_ * x_mean
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None or self.b_ is None:
            raise RuntimeError("Cần gọi fit(X, y) trước khi gọi predict(X).")
        if X.ndim != 2 or X.shape[1] != 1:
            raise ValueError("X phải là ma trận 2 chiều có kích thước (n, 1).")
        return self.w_ * X[:, 0] + self.b_


# === SNIPPET: library | 3 bài toán phổ biến (Hồi quy, Phân loại, Phân cụm) bằng scikit-learn ===
def demonstrate_ml_paradigms(
    X_reg: np.ndarray,
    y_reg: np.ndarray,
    X_new_reg: np.ndarray,
) -> dict[str, object]:
    """Minh họa 3 bài toán phổ biến (Hồi quy, Phân loại thuộc Học có giám sát và Phân cụm thuộc Học không giám sát) với cùng giao diện fit/predict."""
    rng = np.random.default_rng(SEED)

    # 1. Học có giám sát - Hồi quy (Supervised Regression): dự đoán số thực liên tục
    reg_model = LinearRegression().fit(X_reg, y_reg)
    reg_pred = reg_model.predict(X_new_reg)

    # 2. Học có giám sát - Phân loại (Supervised Classification): dự đoán nhãn rời rạc 0 hoặc 1
    # Tạo 40 mẫu sinh viên với 2 đặc trưng: [số giờ tự học, số bài tập đã làm]
    n_per_class = 20
    low_group = rng.normal(loc=[2.0, 3.0], scale=[0.8, 1.0], size=(n_per_class, 2))
    high_group = rng.normal(loc=[6.0, 8.0], scale=[0.8, 1.0], size=(n_per_class, 2))
    X_cls = np.vstack([low_group, high_group])
    y_cls = np.array([0] * n_per_class + [1] * n_per_class)

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_cls, y_cls, test_size=0.25, random_state=SEED, stratify=y_cls
    )
    clf_model = LogisticRegression(random_state=SEED).fit(X_train_c, y_train_c)
    cls_acc = float(accuracy_score(y_test_c, clf_model.predict(X_test_c)))

    # 3. Học không giám sát - Phân cụm (Unsupervised Clustering): fit(X) không cần nhãn y
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(X_cls)
    cluster_counts = np.bincount(kmeans.labels_).tolist()

    return {
        "sklearn_w": round(float(reg_model.coef_[0]), 4),
        "sklearn_b": round(float(reg_model.intercept_), 4),
        "sklearn_pred_new": round(float(reg_pred[0]), 4),
        "cls_test_acc": round(cls_acc, 4),
        "cluster_counts": cluster_counts,
        "cluster_centers": np.round(kmeans.cluster_centers_, 4).tolist(),
    }


def main() -> None:
    # Dữ liệu khớp với ví dụ tính bằng tay: X có shape (4, 1), y có shape (4,)
    X_train = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_train = np.array([3.0, 4.5, 6.5, 8.0])
    X_test = np.array([[5.0]])
    y_test = np.array([9.5])

    # So sánh luật thủ công với mô hình tự học từ dữ liệu
    y_rule_train = rule_based_predict(X_train, slope=1.5, bias=1.0)
    mse_rule_train = compute_mse(y_train, y_rule_train)
    y_rule_test = rule_based_predict(X_test, slope=1.5, bias=1.0)
    mse_rule_test = compute_mse(y_test, y_rule_test)

    scratch_model = SimpleLinearPredictor().fit(X_train, y_train)
    y_hat_train = scratch_model.predict(X_train)
    mse_learned_train = compute_mse(y_train, y_hat_train)
    y_hat_test = scratch_model.predict(X_test)
    mse_learned_test = compute_mse(y_test, y_hat_test)

    print("=== So sánh Luật thủ công và Mô hình học từ dữ liệu ===")
    print(f"Luật thủ công (w=1.5, b=1.0) -> dự đoán train: {np.round(y_rule_train, 4).tolist()}")
    print(f"MSE train (luật thủ công): {round(mse_rule_train, 4)}")
    print(f"Tham số học được từ dữ liệu: w* = {round(scratch_model.w_, 4)}, b* = {round(scratch_model.b_, 4)}")
    print(f"Dự đoán train (mô hình học): {np.round(y_hat_train, 4).tolist()}")
    print(f"MSE train (mô hình học): {round(mse_learned_train, 4)}")
    print(f"Kiểm tra tổng quát hóa tại x_new = 5.0 (y_true = 9.5):")
    print(f"  Luật thủ công dự đoán = {round(float(y_rule_test[0]), 4)}, MSE test = {round(mse_rule_test, 4)}")
    print(f"  Mô hình học dự đoán   = {round(float(y_hat_test[0]), 4)}, MSE test = {round(mse_learned_test, 4)}")

    summary = demonstrate_ml_paradigms(X_train, y_train, X_test)
    print("\n=== Minh họa 3 bài toán phổ biến (Hồi quy, Phân loại thuộc Học có giám sát và Phân cụm thuộc Học không giám sát) với scikit-learn ===")
    print(f"Supervised Regression (LinearRegression): w = {summary['sklearn_w']}, b = {summary['sklearn_b']}, pred(5.0) = {summary['sklearn_pred_new']}")
    print(f"Supervised Classification (LogisticRegression): test accuracy = {summary['cls_test_acc']}")
    print(f"Unsupervised Clustering (KMeans, K=2): số mẫu mỗi cụm = {summary['cluster_counts']}")
    print(f"Tâm cụm tìm được: {summary['cluster_centers']}")


if __name__ == "__main__":
    main()
