"""ML-09: Phân tích biệt thức tuyến tính (LDA) và bậc hai (QDA) bằng NumPy và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

SEED = 42


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Tính log-xác suất ổn định số học theo hàng bằng kỹ thuật trừ max (log-sum-exp)."""
    max_val = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_val
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_sum_exp


# === SNIPPET: lda_scratch | Tự cài đặt Linear Discriminant Analysis (LDA) bằng NumPy ===
class LDAScratch:
    """Phân tích biệt thức tuyến tính (LDA) với ma trận hiệp phương sai dùng chung."""

    def __init__(self, reg_eps: float = 0.0) -> None:
        if reg_eps < 0.0:
            raise ValueError("reg_eps phải >= 0.")
        self.reg_eps = reg_eps
        self.classes_: np.ndarray | None = None
        self.priors_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covariance_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.biases_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LDAScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải có shape (n, d) và y phải có shape (n,).")

        n_samples, n_features = X_arr.shape
        classes, counts = np.unique(y_arr, return_counts=True)
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError("Cần ít nhất 2 lớp để huấn luyện LDA.")
        if n_samples <= n_classes:
            raise ValueError("Số mẫu n phải lớn hơn số lớp K để ước lượng hiệp phương sai gộp.")

        priors = counts / float(n_samples)
        means = np.zeros((n_classes, n_features), dtype=np.float64)
        scatter_within = np.zeros((n_features, n_features), dtype=np.float64)

        for idx, cls in enumerate(classes):
            X_k = X_arr[y_arr == cls]
            mu_k = np.mean(X_k, axis=0)
            means[idx] = mu_k
            centered = X_k - mu_k
            scatter_within += centered.T @ centered

        # Chia cho (n - K) để thu được ước lượng không chệch của hiệp phương sai gộp
        cov = scatter_within / float(n_samples - n_classes)
        if self.reg_eps > 0.0:
            cov = cov + self.reg_eps * np.eye(n_features, dtype=np.float64)

        # Giải hệ tuyến tính Sigma @ W^T = M^T thay cho nghịch đảo trực tiếp để ổn định số học
        weights = np.linalg.solve(cov, means.T).T  # shape (K, d)
        biases = -0.5 * np.sum(means * weights, axis=1) + np.log(priors)

        self.classes_ = classes
        self.priors_ = priors
        self.means_ = means
        self.covariance_ = cov
        self.weights_ = weights
        self.biases_ = biases
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self.biases_ is None:
            raise RuntimeError("Cần gọi fit() trước khi suy luận.")
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.weights_.T + self.biases_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.decision_function(X)
        return np.exp(_log_softmax(logits))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


# === SNIPPET: qda_scratch | Tự cài đặt Quadratic Discriminant Analysis (QDA) bằng NumPy ===
class QDAScratch:
    """Phân tích biệt thức bậc hai (QDA) với ma trận hiệp phương sai riêng cho từng lớp."""

    def __init__(self, reg_param: float = 0.0) -> None:
        if not 0.0 <= reg_param <= 1.0:
            raise ValueError("reg_param phải nằm trong đoạn [0, 1].")
        self.reg_param = reg_param
        self.classes_: np.ndarray | None = None
        self.priors_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covariances_: list[np.ndarray] = []
        self.log_dets_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> QDAScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải có shape (n, d) và y phải có shape (n,).")

        n_samples, n_features = X_arr.shape
        classes, counts = np.unique(y_arr, return_counts=True)
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError("Cần ít nhất 2 lớp để huấn luyện QDA.")
        if np.any(counts < 2):
            raise ValueError("Mỗi lớp cần ít nhất 2 mẫu để ước lượng hiệp phương sai riêng.")

        priors = counts / float(n_samples)
        means = np.zeros((n_classes, n_features), dtype=np.float64)
        covariances: list[np.ndarray] = []
        log_dets = np.zeros(n_classes, dtype=np.float64)

        for idx, cls in enumerate(classes):
            X_k = X_arr[y_arr == cls]
            mu_k = np.mean(X_k, axis=0)
            means[idx] = mu_k
            centered = X_k - mu_k
            cov_k = (centered.T @ centered) / float(len(X_k) - 1)
            if self.reg_param > 0.0:
                # Thu hẹp hiệp phương sai về ma trận đơn vị để tránh suy biến khi d lớn
                cov_k = (1.0 - self.reg_param) * cov_k + self.reg_param * np.eye(n_features, dtype=np.float64)

            sign, logdet = np.linalg.slogdet(cov_k)
            if sign <= 0:
                raise np.linalg.LinAlgError(
                    f"Ma trận hiệp phương sai của lớp {cls} suy biến; hãy tăng reg_param."
                )
            covariances.append(cov_k)
            log_dets[idx] = logdet

        self.classes_ = classes
        self.priors_ = priors
        self.means_ = means
        self.covariances_ = covariances
        self.log_dets_ = log_dets
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.means_ is None or self.priors_ is None or self.log_dets_ is None:
            raise RuntimeError("Cần gọi fit() trước khi suy luận.")
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples = X_arr.shape[0]
        n_classes = len(self.means_)
        deltas = np.zeros((n_samples, n_classes), dtype=np.float64)

        for idx in range(n_classes):
            diff = X_arr - self.means_[idx]  # (n, d)
            # Tính khoảng cách Mahalanobis bình phương bằng solve thay vì nghịch đảo trực tiếp
            solved = np.linalg.solve(self.covariances_[idx], diff.T).T  # (n, d)
            quad_form = np.sum(diff * solved, axis=1)
            deltas[:, idx] = -0.5 * self.log_dets_[idx] - 0.5 * quad_form + np.log(self.priors_[idx])
        return deltas

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        deltas = self.decision_function(X)
        return np.exp(_log_softmax(deltas))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


# === SNIPPET: library | Đối chiếu với scikit-learn và phân tích đánh đổi Bias-Variance ===
def compare_lda_qda_experiments(seed: int = SEED) -> None:
    """So sánh LDA, QDA và Logistic Regression trên dữ liệu cùng hiệp phương sai, khác hiệp phương sai và chiều cao."""
    rng = np.random.default_rng(seed)

    # Kịch bản 1: 3 lớp dùng chung ma trận hiệp phương sai (giả định LDA đúng)
    cov_shared = np.array([[1.4, 0.7], [0.7, 1.1]])
    means_3 = [np.array([-2.2, -1.0]), np.array([0.5, 2.0]), np.array([2.6, -0.8])]
    X_homo = np.vstack([rng.multivariate_normal(m, cov_shared, size=90) for m in means_3])
    y_homo = np.repeat([0, 1, 2], 90)
    Xh_tr, Xh_te, yh_tr, yh_te = train_test_split(X_homo, y_homo, test_size=0.35, stratify=y_homo, random_state=seed)

    lda_scratch = LDAScratch().fit(Xh_tr, yh_tr)
    lda_sk = LinearDiscriminantAnalysis(store_covariance=True).fit(Xh_tr, yh_tr)
    qda_sk_homo = QuadraticDiscriminantAnalysis().fit(Xh_tr, yh_tr)

    prob_diff_lda = float(np.max(np.abs(lda_scratch.predict_proba(Xh_te) - lda_sk.predict_proba(Xh_te))))
    X_proj = lda_sk.transform(Xh_te)

    print("=== Kịch bản 1: 3 lớp cùng ma trận hiệp phương sai ===")
    print(f"Sai khác xác suất tối đa (LDAScratch vs sklearn): {prob_diff_lda:.2e}")
    print(f"Chiều chiếu giám sát LDA transform: {Xh_te.shape} -> {X_proj.shape}")
    print(f"Test Acc - LDA: {accuracy_score(yh_te, lda_sk.predict(Xh_te)):.4f} | QDA: {accuracy_score(yh_te, qda_sk_homo.predict(Xh_te)):.4f}")

    # Kịch bản 2: 2 lớp có ma trận hiệp phương sai khác hẳn nhau (ranh giới cong bậc hai)
    cov0 = np.array([[0.45, 0.0], [0.0, 0.45]])
    cov1 = np.array([[4.5, -2.6], [-2.6, 2.4]])
    X_het = np.vstack([
        rng.multivariate_normal([0.0, 0.0], cov0, size=200),
        rng.multivariate_normal([0.8, 0.6], cov1, size=200),
    ])
    y_het = np.concatenate([np.zeros(200, dtype=int), np.ones(200, dtype=int)])
    Xe_tr, Xe_te, ye_tr, ye_te = train_test_split(X_het, y_het, test_size=0.3, stratify=y_het, random_state=seed)

    lda_het = LinearDiscriminantAnalysis().fit(Xe_tr, ye_tr)
    qda_scratch = QDAScratch(reg_param=0.0).fit(Xe_tr, ye_tr)
    qda_sk = QuadraticDiscriminantAnalysis().fit(Xe_tr, ye_tr)
    logreg = LogisticRegression(random_state=seed).fit(Xe_tr, ye_tr)

    prob_diff_qda = float(np.max(np.abs(qda_scratch.predict_proba(Xe_te) - qda_sk.predict_proba(Xe_te))))
    print("\n=== Kịch bản 2: 2 lớp khác hẳn ma trận hiệp phương sai ===")
    print(f"Sai khác xác suất tối đa (QDAScratch vs sklearn): {prob_diff_qda:.2e}")
    print(
        f"Test Acc - Logistic: {accuracy_score(ye_te, logreg.predict(Xe_te)):.4f} | "
        f"LDA: {accuracy_score(ye_te, lda_het.predict(Xe_te)):.4f} | "
        f"QDA: {accuracy_score(ye_te, qda_sk.predict(Xe_te)):.4f}"
    )
    print(
        f"Test Log-Loss - LDA: {log_loss(ye_te, lda_het.predict_proba(Xe_te)):.4f} | "
        f"QDA: {log_loss(ye_te, qda_sk.predict_proba(Xe_te)):.4f}"
    )

    # Kịch bản 3: Số chiều d lớn gần bằng số mẫu mỗi lớp (đánh đổi Bias-Variance)
    d_high = 24
    mean0 = np.zeros(d_high)
    mean1 = np.concatenate([np.full(6, 0.8), np.zeros(d_high - 6)])
    X_hd = np.vstack([
        rng.normal(mean0, scale=1.0, size=(45, d_high)),
        rng.normal(mean1, scale=1.0, size=(45, d_high)),
    ])
    y_hd = np.concatenate([np.zeros(45, dtype=int), np.ones(45, dtype=int)])
    Xhd_tr, Xhd_te, yhd_tr, yhd_te = train_test_split(X_hd, y_hd, test_size=1 / 3, stratify=y_hd, random_state=seed)

    lda_hd = LinearDiscriminantAnalysis().fit(Xhd_tr, yhd_tr)
    lda_shrink = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xhd_tr, yhd_tr)
    qda_raw_hd = QuadraticDiscriminantAnalysis(reg_param=0.0).fit(Xhd_tr, yhd_tr)
    qda_reg_hd = QuadraticDiscriminantAnalysis(reg_param=0.5).fit(Xhd_tr, yhd_tr)

    print(f"\n=== Kịch bản 3: Dữ liệu ít mẫu nhiều chiều (n_train={len(Xhd_tr)}, d={d_high}) ===")
    print(f"LDA chuẩn Test Acc: {accuracy_score(yhd_te, lda_hd.predict(Xhd_te)):.4f}")
    print(f"LDA shrinkage='auto' Test Acc: {accuracy_score(yhd_te, lda_shrink.predict(Xhd_te)):.4f}")
    print(f"QDA không điều chuẩn (reg_param=0.0) Test Acc: {accuracy_score(yhd_te, qda_raw_hd.predict(Xhd_te)):.4f}")
    print(f"QDA có điều chuẩn (reg_param=0.5) Test Acc: {accuracy_score(yhd_te, qda_reg_hd.predict(Xhd_te)):.4f}")


def main() -> None:
    # 1. Đối chiếu khớp tuyệt đối với ví dụ tính bằng tay (10 mẫu, 2 lớp, d=2)
    X_hand = np.array([
        [1.0, 2.0], [3.0, 2.0], [2.0, 1.0], [2.0, 3.0], [2.0, 2.0],
        [4.0, 2.0], [8.0, 6.0], [4.0, 6.0], [8.0, 2.0], [6.0, 4.0],
    ])
    y_hand = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    x_query = np.array([[3.5, 2.5], [-1.0, 2.0]])

    lda_hand = LDAScratch().fit(X_hand, y_hand)
    qda_hand = QDAScratch().fit(X_hand, y_hand)
    lda_sk_hand = LinearDiscriminantAnalysis().fit(X_hand, y_hand)
    qda_sk_hand = QuadraticDiscriminantAnalysis().fit(X_hand, y_hand)

    w_diff = lda_hand.weights_[1] - lda_hand.weights_[0]
    b_diff = float(lda_hand.biases_[1] - lda_hand.biases_[0])

    print("=== Đối chiếu ví dụ tính bằng tay (n=10, K=2, d=2) ===")
    print("LDA pooled covariance:\n", np.round(lda_hand.covariance_, 6))
    print(f"LDA w = w1 - w0 = {np.round(w_diff, 6).tolist()}, b = b1 - b0 = {b_diff:.6f}")
    print(f"Sklearn LDA coef = {np.round(lda_sk_hand.coef_[0], 6).tolist()}, intercept = {float(lda_sk_hand.intercept_[0]):.6f}")
    print("QDA Sigma_0:\n", np.round(qda_hand.covariances_[0], 6))
    print("QDA Sigma_1:\n", np.round(qda_hand.covariances_[1], 6))

    for i, pt in enumerate(x_query):
        lda_p = lda_hand.predict_proba(pt[np.newaxis, :])[0]
        qda_p = qda_hand.predict_proba(pt[np.newaxis, :])[0]
        lda_d = lda_hand.decision_function(pt[np.newaxis, :])[0]
        qda_d = qda_hand.decision_function(pt[np.newaxis, :])[0]
        print(f"\nĐiểm kiểm tra x = {pt.tolist()}:")
        print(f"  LDA delta = [{lda_d[0]:.6f}, {lda_d[1]:.6f}] -> P(y|x) = [{lda_p[0]:.6f}, {lda_p[1]:.6f}], nhãn = {int(np.argmax(lda_p))}")
        print(f"  QDA delta = [{qda_d[0]:.6f}, {qda_d[1]:.6f}] -> P(y|x) = [{qda_p[0]:.6f}, {qda_p[1]:.6f}], nhãn = {int(np.argmax(qda_p))}")

    if not np.allclose(lda_hand.predict_proba(x_query), lda_sk_hand.predict_proba(x_query), atol=1e-12):
        raise AssertionError("LDAScratch không khớp với scikit-learn trên dữ liệu mẫu.")
    if not np.allclose(qda_hand.predict_proba(x_query), qda_sk_hand.predict_proba(x_query), atol=1e-12):
        raise AssertionError("QDAScratch không khớp với scikit-learn trên dữ liệu mẫu.")

    print()
    compare_lda_qda_experiments(seed=SEED)


if __name__ == "__main__":
    main()
