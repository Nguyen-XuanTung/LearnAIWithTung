"""ML-07: Thuật toán K-Nearest Neighbors (KNN) bằng NumPy và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: distance_metrics | Tính khoảng cách Euclidean và Manhattan theo ma trận ===
def compute_pairwise_distances(
    X_query: np.ndarray,
    X_train: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """Tính ma trận khoảng cách (m, n) giữa m điểm truy vấn và n mẫu huấn luyện."""
    q = np.asarray(X_query, dtype=np.float64)
    tr = np.asarray(X_train, dtype=np.float64)
    if q.ndim != 2 or tr.ndim != 2:
        raise ValueError("X_query và X_train phải là ma trận 2 chiều.")
    if q.shape[0] == 0 or tr.shape[0] == 0:
        raise ValueError("X_query và X_train không được rỗng.")
    if q.shape[1] != tr.shape[1]:
        raise ValueError(
            f"Số đặc trưng không khớp: X_query có {q.shape[1]}, X_train có {tr.shape[1]}."
        )

    # Dùng broadcasting (m, 1, d) - (1, n, d) để tính toàn bộ cặp điểm không cần vòng lặp
    diff = q[:, np.newaxis, :] - tr[np.newaxis, :, :]
    if metric == "euclidean":
        return np.sqrt(np.sum(diff**2, axis=2))
    if metric == "manhattan":
        return np.sum(np.abs(diff), axis=2)
    raise ValueError(f"Metric không hỗ trợ: '{metric}'. Chỉ nhận 'euclidean' hoặc 'manhattan'.")


# === SNIPPET: knn_scratch | Cài đặt KNN phân loại từ đầu bằng NumPy ===
class KNNClassifierScratch:
    """Bộ phân loại K-Nearest Neighbors hỗ trợ bầu chọn đồng đều và theo trọng số 1/d."""

    def __init__(
        self,
        k: int = 3,
        metric: str = "euclidean",
        weights: str = "uniform",
    ) -> None:
        if k < 1:
            raise ValueError("Siêu tham số k phải là số nguyên dương (>= 1).")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric phải là 'euclidean' hoặc 'manhattan'.")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights phải là 'uniform' hoặc 'distance'.")
        self.k = k
        self.metric = metric
        self.weights = weights
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifierScratch:
        """Lưu tập huấn luyện vì KNN là thuật toán học lười (không ước lượng tham số)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải có shape (n, d) và y phải có shape (n,).")
        if self.k > X_arr.shape[0]:
            raise ValueError(f"k ({self.k}) không được vượt quá số mẫu huấn luyện ({X_arr.shape[0]}).")
        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self.classes_ = np.unique(y_arr)
        return self

    def predict_proba(self, X_query: np.ndarray) -> np.ndarray:
        """Ước lượng xác suất thuộc từng lớp dựa trên K láng giềng gần nhất."""
        if self.X_train_ is None or self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("Mô hình chưa được gọi fit() trước khi dự đoán.")

        dists = compute_pairwise_distances(X_query, self.X_train_, metric=self.metric)
        # Dùng mergesort để giữ ổn định thứ tự chỉ số khi khoảng cách bằng nhau
        nn_indices = np.argsort(dists, axis=1, kind="mergesort")[:, : self.k]

        m = dists.shape[0]
        num_classes = len(self.classes_)
        probs = np.zeros((m, num_classes), dtype=np.float64)

        for i in range(m):
            idx = nn_indices[i]
            neighbor_labels = self.y_train_[idx]
            neighbor_dists = dists[i, idx]

            if self.weights == "uniform":
                w = np.ones(self.k, dtype=np.float64)
            else:
                # Nếu điểm truy vấn trùng khít mẫu huấn luyện (d = 0), chỉ các điểm d = 0 có trọng số
                zero_mask = neighbor_dists == 0.0
                if np.any(zero_mask):
                    w = zero_mask.astype(np.float64)
                else:
                    w = 1.0 / neighbor_dists

            total_weight = float(np.sum(w))
            for c_idx, cls in enumerate(self.classes_):
                probs[i, c_idx] = float(np.sum(w[neighbor_labels == cls])) / total_weight
        return probs

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        """Trả về nhãn lớp có tổng phiếu hoặc tổng trọng số cao nhất."""
        probs = self.predict_proba(X_query)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]


# === SNIPPET: knn_sklearn | Chuẩn hóa thang đo và chọn K bằng Pipeline + Cross-Validation ===
def compare_scaling_and_select_k(seed: int = SEED) -> dict[str, object]:
    """Chứng minh tầm quan trọng của StandardScaler và chọn K bằng StratifiedKFold."""
    rng = np.random.default_rng(seed)
    n_samples = 240

    # Đặc trưng 0: thu nhập (5M đến 45M VND), đặc trưng 1: điểm tín dụng (1 đến 10)
    income_vnd = rng.uniform(5_000_000.0, 45_000_000.0, size=n_samples)
    credit_score = rng.uniform(1.0, 10.0, size=n_samples)

    # Nhãn thật phụ thuộc chủ yếu vào credit_score và một phần nhỏ vào thu nhập sau chuẩn hóa
    income_norm = (income_vnd - 25_000_000.0) / 10_000_000.0
    score_norm = (credit_score - 5.5) / 2.5
    signal = 1.8 * score_norm + 0.6 * income_norm + rng.normal(0.0, 0.45, size=n_samples)
    y = (signal > 0.0).astype(int)
    X = np.column_stack([income_vnd, credit_score])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )

    # 1. Không chuẩn hóa: đặc trưng thu nhập hàng chục triệu lấn át hoàn toàn điểm tín dụng
    knn_raw = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
    knn_raw.fit(X_train, y_train)
    acc_raw = float(accuracy_score(y_test, knn_raw.predict(X_test)))

    # 2. Có Pipeline chuẩn hóa: StandardScaler chỉ fit trên X_train trong mỗi tập huấn luyện
    pipe_k5 = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
    ])
    pipe_k5.fit(X_train, y_train)
    acc_scaled = float(accuracy_score(y_test, pipe_k5.predict(X_test)))

    # 3. Chọn siêu tham số K bằng 5-fold Stratified Cross-Validation trên X_train
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    k_candidates = [1, 3, 5, 7, 9, 15]
    cv_means: dict[int, float] = {}
    for k in k_candidates:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k, metric="euclidean")),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        cv_means[k] = round(float(np.mean(scores)), 4)

    best_k = max(cv_means, key=lambda k_val: cv_means[k_val])
    best_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")),
    ])
    best_pipe.fit(X_train, y_train)
    acc_best = float(accuracy_score(y_test, best_pipe.predict(X_test)))

    return {
        "acc_raw_k5": round(acc_raw, 4),
        "acc_scaled_k5": round(acc_scaled, 4),
        "cv_means": cv_means,
        "best_k": best_k,
        "acc_best_test": round(acc_best, 4),
    }


def main() -> None:
    # 1. Kiểm chứng ví dụ tính bằng tay (6 điểm huấn luyện 2 chiều)
    X_hand = np.array([
        [3.0, 3.5],
        [4.0, 4.0],
        [1.0, 3.0],
        [3.0, 0.0],
        [7.0, 3.0],
        [6.0, 7.0],
    ])
    y_hand_cls = np.array([0, 1, 1, 0, 0, 1])
    y_hand_reg = np.array([12.0, 21.0, 27.0, 40.0, 50.0, 80.0])
    x_query = np.array([[3.0, 3.0]])

    d2 = compute_pairwise_distances(x_query, X_hand, metric="euclidean")[0]
    d1 = compute_pairwise_distances(x_query, X_hand, metric="manhattan")[0]

    print("=== 1. Kiểm chứng khoảng cách ví dụ tính bằng tay ===")
    for idx in range(len(X_hand)):
        print(
            f"x^({idx + 1}) = {X_hand[idx].tolist()}, y = {y_hand_cls[idx]} "
            f"| d2 = {d2[idx]:.4f}, d1 = {d1[idx]:.4f}"
        )

    print("\n=== 2. So sánh dự đoán phân loại (Scratch vs scikit-learn) ===")
    for k, weights in [(1, "uniform"), (3, "uniform"), (3, "distance"), (5, "uniform")]:
        scratch = KNNClassifierScratch(k=k, metric="euclidean", weights=weights).fit(X_hand, y_hand_cls)
        sk_clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights=weights).fit(X_hand, y_hand_cls)

        pred_s = int(scratch.predict(x_query)[0])
        proba_s = np.round(scratch.predict_proba(x_query)[0], 4).tolist()
        pred_sk = int(sk_clf.predict(x_query)[0])
        proba_sk = np.round(sk_clf.predict_proba(x_query)[0], 4).tolist()
        assert pred_s == pred_sk and np.allclose(proba_s, proba_sk, atol=1e-4)
        print(
            f"K={k}, weights={weights:<8} -> dự đoán lớp {pred_s} "
            f"| P(y=0,1) = {proba_s} (khớp sklearn)"
        )

    reg_model = KNeighborsRegressor(n_neighbors=3, metric="euclidean", weights="uniform").fit(X_hand, y_hand_reg)
    reg_pred = float(reg_model.predict(x_query)[0])
    print(f"\nHồi quy KNN (K=3, uniform) với y_reg={y_hand_reg.tolist()} -> y_hat = {reg_pred:.4f}")

    # 3. Chứng minh ảnh hưởng của StandardScaler và chọn K qua Cross-Validation
    report = compare_scaling_and_select_k(SEED)
    print("\n=== 3. Tác động của chuẩn hóa thang đo và chọn K ===")
    print(f"Accuracy (K=5, không chuẩn hóa): {report['acc_raw_k5']}")
    print(f"Accuracy (K=5, có StandardScaler): {report['acc_scaled_k5']}")
    print(f"CV Accuracy theo K: {report['cv_means']}")
    print(f"K tốt nhất trên CV: {report['best_k']} -> Test Accuracy: {report['acc_best_test']}")


if __name__ == "__main__":
    main()
