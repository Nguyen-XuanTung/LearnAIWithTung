"""ML-12: Thuật toán AdaBoost (Adaptive Boosting) bằng NumPy và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

SEED = 42


# === SNIPPET: decision_stump | Cài đặt Decision Stump (bộ học yếu bậc 1) theo trọng số mẫu ===
class WeightedDecisionStump:
    """Cây quyết định 1 tầng tìm ngưỡng phân chia tối ưu theo trọng số mẫu."""

    def __init__(self) -> None:
        self.feature_idx: int = 0
        self.threshold: float = 0.0
        self.polarity: int = 1

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> WeightedDecisionStump:
        """Tìm cặp (đặc trưng, ngưỡng, hướng phân lớp) có lỗi có trọng số nhỏ nhất."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        w = np.asarray(sample_weight, dtype=np.float64)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or w.ndim != 1:
            raise ValueError("X phải có shape (n, d), y và sample_weight phải có shape (n,).")
        if not (X_arr.shape[0] == y_arr.shape[0] == w.shape[0]):
            raise ValueError("Số mẫu giữa X, y và sample_weight không khớp.")

        n_samples, n_features = X_arr.shape
        if n_samples == 0:
            raise ValueError("Tập huấn luyện không được rỗng.")

        best_error = float("inf")
        for j in range(n_features):
            col = X_arr[:, j]
            unique_vals = np.unique(col)
            # Nếu cột là hằng số thì không có điểm cắt ở giữa; dùng chính giá trị đó làm ngưỡng
            if len(unique_vals) == 1:
                thresholds = unique_vals
            else:
                thresholds = 0.5 * (unique_vals[:-1] + unique_vals[1:])

            for thr in thresholds:
                for polarity in (1, -1):
                    # polarity = 1: x_j <= thr -> +1; polarity = -1: x_j <= thr -> -1
                    preds = np.where(col <= thr, polarity, -polarity)
                    err = float(np.sum(w[preds != y_arr]))
                    if err < best_error - 1e-12:
                        best_error = err
                        self.feature_idx = j
                        self.threshold = float(thr)
                        self.polarity = polarity
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn {-1, +1} cho ma trận X có shape (m, d)."""
        X_arr = np.asarray(X, dtype=np.float64)
        col = X_arr[:, self.feature_idx]
        return np.where(col <= self.threshold, self.polarity, -self.polarity)


# === SNIPPET: adaboost_scratch | Cài đặt AdaBoost nhị phân (quy ước SAMME) từ đầu bằng NumPy ===
class AdaBoostBinaryScratch:
    """Bộ phân loại AdaBoost nhị phân kết hợp tuần tự các Decision Stump."""

    def __init__(self, n_estimators: int = 50, learning_rate: float = 1.0) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators phải là số nguyên dương (>= 1).")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate phải dương (> 0).")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.classes_: np.ndarray | None = None
        self.estimators_: list[WeightedDecisionStump] = []
        self.estimator_weights_: np.ndarray = np.array([], dtype=np.float64)
        self.estimator_errors_: np.ndarray = np.array([], dtype=np.float64)
        self.weight_history_: list[np.ndarray] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> AdaBoostBinaryScratch:
        """Huấn luyện tuần tự các bộ học yếu và cập nhật trọng số mẫu sau mỗi vòng."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y)
        if X_arr.ndim != 2 or y_raw.ndim != 1 or X_arr.shape[0] != y_raw.shape[0]:
            raise ValueError("X phải có shape (n, d) và y phải có shape (n,).")
        if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X phải có ít nhất 1 mẫu và 1 đặc trưng.")

        classes = np.unique(y_raw)
        if len(classes) != 2:
            raise ValueError("AdaBoostBinaryScratch chỉ hỗ trợ bài toán phân loại nhị phân (2 lớp).")
        self.classes_ = classes
        # Quy đổi nội bộ về {-1, +1} để tính dấu tổng hợp F(x)
        y_signed = np.where(y_raw == classes[1], 1.0, -1.0)

        n_samples = X_arr.shape[0]
        w = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)

        self.estimators_ = []
        alphas: list[float] = []
        errors: list[float] = []
        self.weight_history_ = [w.copy()]

        for m in range(self.n_estimators):
            stump = WeightedDecisionStump().fit(X_arr, y_signed, w)
            preds = stump.predict(X_arr)
            incorrect = preds != y_signed
            err = float(np.sum(w[incorrect]))

            # Nếu bộ học yếu phân loại hoàn hảo, dừng sớm vì đã tách sạch tập theo trọng số
            if err <= 1e-12:
                self.estimators_.append(stump)
                alphas.append(1.0 if m == 0 else self.learning_rate * 10.0)
                errors.append(0.0)
                break

            # Bộ học yếu nhị phân phải tốt hơn đoán ngẫu nhiên (err < 0.5)
            if err >= 0.5 - 1e-12:
                if m == 0:
                    self.estimators_.append(stump)
                    alphas.append(0.0)
                    errors.append(err)
                break

            # Quy ước SAMME nhị phân khớp scikit-learn: alpha = lr * ln((1 - err) / err)
            alpha = self.learning_rate * float(np.log((1.0 - err) / err))
            self.estimators_.append(stump)
            alphas.append(alpha)
            errors.append(err)

            # Chỉ tăng trọng số các mẫu bị đoán sai theo hệ số exp(alpha), rồi chuẩn hóa tổng bằng 1
            w = w * np.exp(alpha * incorrect.astype(np.float64))
            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                break
            w = w / w_sum
            self.weight_history_.append(w.copy())

        self.estimator_weights_ = np.asarray(alphas, dtype=np.float64)
        self.estimator_errors_ = np.asarray(errors, dtype=np.float64)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Tính tổng có trọng số F(x) = sum_m alpha_m * h_m(x) cho từng mẫu."""
        if not self.estimators_ or self.classes_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện bằng fit().")
        X_arr = np.asarray(X, dtype=np.float64)
        scores = np.zeros(X_arr.shape[0], dtype=np.float64)
        for alpha, stump in zip(self.estimator_weights_, self.estimators_):
            scores += alpha * stump.predict(X_arr)
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Trả về nhãn lớp gốc dựa trên dấu của hàm quyết định F(x)."""
        assert self.classes_ is not None
        scores = self.decision_function(X)
        return np.where(scores >= 0.0, self.classes_[1], self.classes_[0])


# === SNIPPET: adaboost_sklearn | So sánh với scikit-learn, học suất và độ nhạy nhiễu nhãn ===
def run_adaboost_experiments(seed: int = SEED) -> dict[str, object]:
    """Khảo sát số cây, learning_rate và tác động của nhiễu nhãn lên AdaBoost."""
    X, y = make_moons(n_samples=300, noise=0.22, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )

    # 1. Bộ học đơn lẻ (1 Decision Stump) thường bị chưa khớp (underfitting)
    stump_single = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(X_train, y_train)
    acc_stump = float(accuracy_score(y_test, stump_single.predict(X_test)))

    # 2. Tăng số lượng bộ học yếu M trong AdaBoost
    n_est_results: dict[int, float] = {}
    for n_est in (5, 20, 50, 150):
        ada = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
            n_estimators=n_est,
            learning_rate=1.0,
            random_state=seed,
        ).fit(X_train, y_train)
        n_est_results[n_est] = round(float(accuracy_score(y_test, ada.predict(X_test))), 4)

    # 3. So sánh learning_rate khi cố định n_estimators = 50
    lr_results: dict[float, float] = {}
    for lr in (0.1, 0.5, 1.0):
        ada = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
            n_estimators=50,
            learning_rate=lr,
            random_state=seed,
        ).fit(X_train, y_train)
        lr_results[lr] = round(float(accuracy_score(y_test, ada.predict(X_test))), 4)

    # 4. Kiểm tra độ nhạy với nhiễu nhãn (đảo ngẫu nhiên 25% nhãn tập huấn luyện)
    rng = np.random.default_rng(seed)
    y_train_noisy = y_train.copy()
    flip_count = int(0.25 * len(y_train))
    flip_idx = rng.choice(len(y_train), size=flip_count, replace=False)
    y_train_noisy[flip_idx] = 1 - y_train_noisy[flip_idx]

    ada1_clean = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
        n_estimators=150,
        learning_rate=1.0,
        random_state=seed,
    ).fit(X_train, y_train)
    ada1_noisy = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
        n_estimators=150,
        learning_rate=1.0,
        random_state=seed,
    ).fit(X_train, y_train_noisy)

    ada3_clean = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3, random_state=seed),
        n_estimators=150,
        learning_rate=1.0,
        random_state=seed,
    ).fit(X_train, y_train)
    ada3_noisy = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3, random_state=seed),
        n_estimators=150,
        learning_rate=1.0,
        random_state=seed,
    ).fit(X_train, y_train_noisy)

    rf_clean = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=seed).fit(X_train, y_train)
    rf_noisy = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=seed).fit(X_train, y_train_noisy)

    return {
        "acc_single_stump": round(acc_stump, 4),
        "n_est_results": n_est_results,
        "lr_results": lr_results,
        "ada1_clean_acc": round(float(accuracy_score(y_test, ada1_clean.predict(X_test))), 4),
        "ada1_noisy_acc": round(float(accuracy_score(y_test, ada1_noisy.predict(X_test))), 4),
        "ada3_clean_acc": round(float(accuracy_score(y_test, ada3_clean.predict(X_test))), 4),
        "ada3_noisy_acc": round(float(accuracy_score(y_test, ada3_noisy.predict(X_test))), 4),
        "rf_clean_acc": round(float(accuracy_score(y_test, rf_clean.predict(X_test))), 4),
        "rf_noisy_acc": round(float(accuracy_score(y_test, rf_noisy.predict(X_test))), 4),
    }


def main() -> None:
    # 1. Kiểm chứng ví dụ tính bằng tay (6 điểm trong không gian 2D, 3 vòng Boosting)
    X_hand = np.array([
        [1.0, 3.0],
        [2.0, 4.0],
        [4.0, 2.0],
        [1.0, 1.0],
        [3.0, 4.0],
        [3.0, 1.0],
    ])
    y_hand = np.array([1, 1, 1, -1, -1, -1])

    ada_scratch = AdaBoostBinaryScratch(n_estimators=3, learning_rate=1.0).fit(X_hand, y_hand)
    ada_sk = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
        n_estimators=3,
        learning_rate=1.0,
        random_state=SEED,
    ).fit(X_hand, y_hand)

    print("=== 1. Kiểm chứng ví dụ tính bằng tay (6 mẫu, M=3) ===")
    for m, stump in enumerate(ada_scratch.estimators_):
        w_before = np.round(ada_scratch.weight_history_[m], 4).tolist()
        err = ada_scratch.estimator_errors_[m]
        alpha_samme = ada_scratch.estimator_weights_[m]
        alpha_fs = 0.5 * alpha_samme
        rule = f"x_{stump.feature_idx + 1} <= {stump.threshold:.1f} -> {stump.polarity:+d}"
        print(
            f"Vòng {m + 1}: w = {w_before} | {rule} | "
            f"eps = {err:.4f} | alpha_SAMME = {alpha_samme:.4f} (alpha_FS = {alpha_fs:.4f})"
        )

    print("Trọng số sau vòng 3 (w^(4)):", np.round(ada_scratch.weight_history_[3], 4).tolist())

    scores_hand = np.round(ada_scratch.decision_function(X_hand), 4).tolist()
    preds_scratch = ada_scratch.predict(X_hand)
    preds_sk = ada_sk.predict(X_hand)

    assert np.allclose(ada_scratch.estimator_errors_, ada_sk.estimator_errors_, atol=1e-6)
    assert np.allclose(ada_scratch.estimator_weights_, ada_sk.estimator_weights_, atol=1e-6)
    assert np.array_equal(preds_scratch, preds_sk)
    assert np.array_equal(preds_scratch, y_hand)

    print(f"F(x) trên 6 mẫu (SAMME): {scores_hand}")
    print(f"Dự đoán Scratch: {preds_scratch.tolist()} | sklearn: {preds_sk.tolist()} (khớp 100%, Acc = 1.00)")

    # 2. Thực nghiệm trên make_moons
    report = run_adaboost_experiments(SEED)
    print("\n=== 2. Thực nghiệm trên make_moons (n=300, noise=0.22) ===")
    print(f"1 Decision Stump đơn lẻ Test Acc: {report['acc_single_stump']}")
    print(f"AdaBoost theo n_estimators (lr=1.0): {report['n_est_results']}")
    print(f"AdaBoost theo learning_rate (M=50): {report['lr_results']}")
    print("\n=== 3. Tác động của 25% nhiễu nhãn (Label Noise) ===")
    print(f"AdaBoost (max_depth=1, M=150): sạch = {report['ada1_clean_acc']} -> nhiễu 25% = {report['ada1_noisy_acc']}")
    print(f"AdaBoost (max_depth=3, M=150): sạch = {report['ada3_clean_acc']} -> nhiễu 25% = {report['ada3_noisy_acc']}")
    print(f"RandomForest (max_depth=5, M=150): sạch = {report['rf_clean_acc']} -> nhiễu 25% = {report['rf_noisy_acc']}")


if __name__ == "__main__":
    main()
