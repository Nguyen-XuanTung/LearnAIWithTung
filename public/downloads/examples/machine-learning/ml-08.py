"""ML-08: Thuật toán Naive Bayes (Multinomial & Gaussian) bằng NumPy và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB

SEED = 42


def log_sum_exp(log_scores: np.ndarray) -> np.ndarray:
    """Tính log(sum(exp(x))) ổn định số học theo từng hàng để tránh tràn số."""
    max_log = np.max(log_scores, axis=1, keepdims=True)
    return max_log + np.log(np.sum(np.exp(log_scores - max_log), axis=1, keepdims=True))


# === SNIPPET: multinomial_nb_scratch | Cài đặt Multinomial Naive Bayes ổn định trong không gian Log ===
class MultinomialNBScratch:
    """Bộ phân loại Multinomial Naive Bayes cho dữ liệu đếm tần suất có làm mịn Laplace."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0.0:
            raise ValueError("Tham số làm mịn alpha phải dương (> 0).")
        self.alpha = alpha
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> MultinomialNBScratch:
        """Ước lượng log-tiên nghiệm và log-xác suất có điều kiện từng từ theo từng lớp."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải có shape (n, d) và y phải có shape (n,).")
        if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("Tập huấn luyện không được rỗng và phải có ít nhất 1 đặc trưng.")
        if np.any(X_arr < 0.0):
            raise ValueError("Multinomial Naive Bayes yêu cầu đặc trưng đếm không âm (>= 0).")

        self.classes_ = np.unique(y_arr)
        num_classes = len(self.classes_)
        num_features = X_arr.shape[1]

        class_counts = np.zeros(num_classes, dtype=np.float64)
        feature_counts = np.zeros((num_classes, num_features), dtype=np.float64)

        for idx, cls in enumerate(self.classes_):
            mask = y_arr == cls
            class_counts[idx] = float(np.sum(mask))
            feature_counts[idx] = np.sum(X_arr[mask], axis=0)

        # Log tiên nghiệm: log(n_c / n)
        self.class_log_prior_ = np.log(class_counts / float(X_arr.shape[0]))

        # Làm mịn Laplace/Lidstone tránh xác suất bằng 0 khi từ chưa xuất hiện ở lớp c
        smoothed_fc = feature_counts + self.alpha
        smoothed_total = np.sum(smoothed_fc, axis=1, keepdims=True)
        if np.any(smoothed_total == 0.0):
            raise ValueError("Tổng tần suất bằng 0 khi alpha=0 gây chia cho 0.")
        self.feature_log_prob_ = np.log(smoothed_fc / smoothed_total)
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính log xác suất hậu nghiệm chuẩn hóa bằng thủ thuật Log-Sum-Exp."""
        if (
            self.classes_ is None
            or self.class_log_prior_ is None
            or self.feature_log_prob_ is None
        ):
            raise RuntimeError("Mô hình chưa được gọi fit() trước khi dự đoán.")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.feature_log_prob_.shape[1]:
            raise ValueError("Số đặc trưng của X không khớp với tập huấn luyện.")

        # Cộng trong log-space thay vì nhân xác suất nhỏ để tránh underflow về 0.0
        joint_log_likelihood = X_arr @ self.feature_log_prob_.T + self.class_log_prior_
        return joint_log_likelihood - log_sum_exp(joint_log_likelihood)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Trả về xác suất hậu nghiệm thuộc từng lớp có tổng mỗi hàng bằng 1."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Chọn nhãn lớp có xác suất hậu nghiệm cao nhất."""
        log_probs = self.predict_log_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(log_probs, axis=1)]


# === SNIPPET: gaussian_nb_scratch | Cài đặt Gaussian Naive Bayes cho đặc trưng liên tục ===
class GaussianNBScratch:
    """Bộ phân loại Gaussian Naive Bayes giả định mỗi đặc trưng tuân theo phân phối chuẩn."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        if var_smoothing < 0.0:
            raise ValueError("var_smoothing phải không âm (>= 0).")
        self.var_smoothing = var_smoothing
        self.classes_: np.ndarray | None = None
        self.class_prior_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None
        self.var_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianNBScratch:
        """Ước lượng trung bình và phương sai của từng đặc trưng trong từng lớp."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải có shape (n, d) và y phải có shape (n,).")
        if X_arr.shape[0] == 0:
            raise ValueError("Tập huấn luyện không được rỗng.")

        self.classes_ = np.unique(y_arr)
        num_classes = len(self.classes_)
        num_features = X_arr.shape[1]

        self.class_prior_ = np.zeros(num_classes, dtype=np.float64)
        self.theta_ = np.zeros((num_classes, num_features), dtype=np.float64)
        self.var_ = np.zeros((num_classes, num_features), dtype=np.float64)

        # Theo quy chuẩn scikit-learn, cộng phần ổn định tỷ lệ theo phương sai lớn nhất của X
        epsilon = self.var_smoothing * float(np.max(np.var(X_arr, axis=0)))
        for idx, cls in enumerate(self.classes_):
            X_c = X_arr[y_arr == cls]
            self.class_prior_[idx] = float(X_c.shape[0]) / float(X_arr.shape[0])
            self.theta_[idx] = np.mean(X_c, axis=0)
            self.var_[idx] = np.var(X_c, axis=0) + epsilon
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính log hậu nghiệm từ mật độ chuẩn 1 chiều theo giả định độc lập có điều kiện."""
        if (
            self.classes_ is None
            or self.class_prior_ is None
            or self.theta_ is None
            or self.var_ is None
        ):
            raise RuntimeError("Mô hình chưa được gọi fit() trước khi dự đoán.")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.theta_.shape[1]:
            raise ValueError("Số đặc trưng của X không khớp với tập huấn luyện.")

        n_samples = X_arr.shape[0]
        num_classes = len(self.classes_)
        joint_log_likelihood = np.zeros((n_samples, num_classes), dtype=np.float64)

        for idx in range(num_classes):
            prior_log = np.log(self.class_prior_[idx])
            var_c = self.var_[idx]
            mean_c = self.theta_[idx]
            # Log mật độ Gaussian cộng dồn trên d đặc trưng: -0.5 * sum(log(2*pi*var) + (x-mu)^2 / var)
            log_likelihood = -0.5 * np.sum(
                np.log(2.0 * np.pi * var_c) + ((X_arr - mean_c) ** 2) / var_c,
                axis=1,
            )
            joint_log_likelihood[:, idx] = prior_log + log_likelihood

        return joint_log_likelihood - log_sum_exp(joint_log_likelihood)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Trả về xác suất hậu nghiệm chuẩn hóa cho từng lớp."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Trả về nhãn lớp dự đoán."""
        log_probs = self.predict_log_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(log_probs, axis=1)]


# === SNIPPET: nb_sklearn_experiment | Thực nghiệm làm mịn Laplace và tác động tương quan đặc trưng ===
def run_experiments(seed: int = SEED) -> dict[str, object]:
    """Khảo sát alpha trong MultinomialNB và so sánh GaussianNB với LogisticRegression."""
    rng = np.random.default_rng(seed)

    # 1. Bài toán đếm từ văn bản: kiểm tra ảnh hưởng của alpha khi văn bản ngắn có từ hiếm
    vocab_size = 80
    n_docs = 120
    y_text = rng.integers(0, 2, size=n_docs)
    probs_ham = np.full(vocab_size, 0.4)
    probs_ham[:8] = 3.0
    probs_ham[8:16] = 0.02
    probs_spam = np.full(vocab_size, 0.4)
    probs_spam[8:16] = 3.0
    probs_spam[:8] = 0.02
    probs_ham /= np.sum(probs_ham)
    probs_spam /= np.sum(probs_spam)

    X_text = np.zeros((n_docs, vocab_size), dtype=np.int64)
    for i in range(n_docs):
        doc_len = int(rng.integers(4, 9))
        p_vec = probs_spam if y_text[i] == 1 else probs_ham
        X_text[i] = rng.multinomial(doc_len, p_vec)

    X_tr_t, X_te_t, y_tr_t, y_te_t = train_test_split(
        X_text, y_text, test_size=0.35, stratify=y_text, random_state=seed
    )

    alpha_results: dict[float, dict[str, float]] = {}
    for alpha in [1e-4, 0.1, 1.0, 15.0]:
        clf = MultinomialNB(alpha=alpha).fit(X_tr_t, y_tr_t)
        probs = clf.predict_proba(X_te_t)
        acc = round(float(accuracy_score(y_te_t, clf.predict(X_te_t))), 4)
        nll = round(float(log_loss(y_te_t, probs)), 4)
        alpha_results[alpha] = {"accuracy": acc, "log_loss": nll}

    # 2. So sánh GaussianNB và LogisticRegression khi đặc trưng độc lập vs tương quan mạnh
    def make_gaussian_pair(corr: float) -> tuple[np.ndarray, np.ndarray]:
        cov = np.array([[1.0, corr], [corr, 1.0]])
        n_per_class = 200
        X0 = rng.multivariate_normal([-0.9, -0.9], cov, size=n_per_class)
        X1 = rng.multivariate_normal([0.9, 0.9], cov, size=n_per_class)
        X_pair = np.vstack([X0, X1])
        y_pair = np.array([0] * n_per_class + [1] * n_per_class)
        return X_pair, y_pair

    corr_comparison: dict[str, dict[str, float]] = {}
    for label, corr in [("independent_rho_0.0", 0.0), ("correlated_rho_0.9", 0.9)]:
        X_g, y_g = make_gaussian_pair(corr)
        X_tr_g, X_te_g, y_tr_g, y_te_g = train_test_split(
            X_g, y_g, test_size=0.3, stratify=y_g, random_state=seed
        )
        gnb = GaussianNB().fit(X_tr_g, y_tr_g)
        lr = LogisticRegression(random_state=seed).fit(X_tr_g, y_tr_g)

        gnb_probs = gnb.predict_proba(X_te_g)[:, 1]
        lr_probs = lr.predict_proba(X_te_g)[:, 1]
        corr_comparison[label] = {
            "gnb_acc": round(float(accuracy_score(y_te_g, gnb.predict(X_te_g))), 4),
            "gnb_brier": round(float(brier_score_loss(y_te_g, gnb_probs)), 4),
            "lr_acc": round(float(accuracy_score(y_te_g, lr.predict(X_te_g))), 4),
            "lr_brier": round(float(brier_score_loss(y_te_g, lr_probs)), 4),
        }

    return {"alpha_results": alpha_results, "corr_comparison": corr_comparison}


def main() -> None:
    # 1. Kiểm chứng ví dụ tính bằng tay Multinomial Naive Bayes (5 email, 4 từ vựng)
    X_hand = np.array([
        [2, 1, 0, 0],  # Email 1: Spam (y=1)
        [1, 2, 0, 1],  # Email 2: Spam (y=1)
        [0, 0, 2, 1],  # Email 3: Bình thường (y=0)
        [0, 1, 1, 2],  # Email 4: Bình thường (y=0)
        [0, 0, 3, 1],  # Email 5: Bình thường (y=0)
    ])
    y_hand = np.array([1, 1, 0, 0, 0])
    x_query = np.array([[1, 1, 0, 1]])

    mnb_scratch = MultinomialNBScratch(alpha=1.0).fit(X_hand, y_hand)
    mnb_sk = MultinomialNB(alpha=1.0).fit(X_hand, y_hand)

    probs_scratch = mnb_scratch.predict_proba(x_query)[0]
    probs_sk = mnb_sk.predict_proba(x_query)[0]
    pred_scratch = int(mnb_scratch.predict(x_query)[0])
    pred_sk = int(mnb_sk.predict(x_query)[0])
    assert pred_scratch == pred_sk and np.allclose(probs_scratch, probs_sk, atol=1e-10)

    print("=== 1. Kiểm chứng ví dụ tính bằng tay (MultinomialNB, alpha=1.0) ===")
    print("Tiên nghiệm P(y=0, 1):", np.round(np.exp(mnb_scratch.class_log_prior_), 4).tolist())
    print("P(w | y=0):", np.round(np.exp(mnb_scratch.feature_log_prob_[0]), 4).tolist())
    print("P(w | y=1):", np.round(np.exp(mnb_scratch.feature_log_prob_[1]), 4).tolist())
    print(
        f"Truy vấn x={x_query[0].tolist()} -> Scratch P={np.round(probs_scratch, 4).tolist()}, "
        f"sklearn P={np.round(probs_sk, 4).tolist()} | dự đoán lớp {pred_scratch}"
    )

    # 2. Kiểm chứng GaussianNBScratch khớp sklearn trên dữ liệu liên tục
    rng = np.random.default_rng(SEED)
    X_cont = np.vstack([
        rng.normal(loc=[2.0, 3.0], scale=[0.8, 1.1], size=(40, 2)),
        rng.normal(loc=[4.5, 1.5], scale=[1.0, 0.9], size=(40, 2)),
    ])
    y_cont = np.array([0] * 40 + [1] * 40)
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        X_cont, y_cont, test_size=0.25, stratify=y_cont, random_state=SEED
    )

    gnb_scratch = GaussianNBScratch(var_smoothing=1e-9).fit(X_tr_c, y_tr_c)
    gnb_sk = GaussianNB(var_smoothing=1e-9).fit(X_tr_c, y_tr_c)
    gnb_p_s = gnb_scratch.predict_proba(X_te_c)
    gnb_p_sk = gnb_sk.predict_proba(X_te_c)
    assert np.allclose(gnb_p_s, gnb_p_sk, atol=1e-10)
    print("\n=== 2. Kiểm chứng GaussianNB (Scratch vs scikit-learn) ===")
    print(
        f"Accuracy trên tập kiểm tra: {accuracy_score(y_te_c, gnb_scratch.predict(X_te_c)):.4f} "
        f"| Sai lệch xác suất tối đa: {np.max(np.abs(gnb_p_s - gnb_p_sk)):.2e}"
    )

    # 3. Thí nghiệm làm mịn Laplace và giả định độc lập
    exp = run_experiments(SEED)
    print("\n=== 3. Ảnh hưởng của làm mịn Laplace (alpha) trên bài toán đếm từ ===")
    for alpha, metrics in exp["alpha_results"].items():
        print(f"alpha={alpha:<5} -> Accuracy={metrics['accuracy']:.4f}, LogLoss={metrics['log_loss']:.4f}")

    print("\n=== 4. GaussianNB vs LogisticRegression khi đặc trưng độc lập vs tương quan ===")
    for setting, stats in exp["corr_comparison"].items():
        print(
            f"{setting:<20} | GNB Acc={stats['gnb_acc']:.4f}, Brier={stats['gnb_brier']:.4f} "
            f"| LR Acc={stats['lr_acc']:.4f}, Brier={stats['lr_brier']:.4f}"
        )


if __name__ == "__main__":
    main()
