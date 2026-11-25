"""ML-10: Cây quyết định (Decision Tree) bằng NumPy và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

from dataclasses import dataclass
import numpy as np
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

SEED = 42


# === SNIPPET: impurity_metrics | Tính Gini Impurity, Entropy và tìm ngưỡng chia tốt nhất ===
def compute_impurity(y: np.ndarray, criterion: str = "gini") -> float:
    """Tính độ bất thuần (Gini hoặc Entropy) cho vector nhãn rời rạc y."""
    y_arr = np.asarray(y)
    if y_arr.size == 0:
        return 0.0
    _, counts = np.unique(y_arr, return_counts=True)
    probs = counts / y_arr.size

    if criterion == "gini":
        return float(1.0 - np.sum(probs**2))
    if criterion == "entropy":
        # Chỉ tính log2 tại các lớp có xác suất dương để tránh log2(0)
        nonzero = probs[probs > 0.0]
        return float(-np.sum(nonzero * np.log2(nonzero)))
    raise ValueError(f"criterion không hỗ trợ: '{criterion}'. Chọn 'gini' hoặc 'entropy'.")


def find_best_split(
    X: np.ndarray,
    y: np.ndarray,
    criterion: str = "gini",
    min_samples_leaf: int = 1,
) -> tuple[int | None, float | None, float]:
    """Tìm cặp (đặc trưng j*, ngưỡng t*) tối đa hóa mức giảm độ bất thuần."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)
    n_samples, n_features = X_arr.shape
    parent_imp = compute_impurity(y_arr, criterion=criterion)

    best_gain = 0.0
    best_feature: int | None = None
    best_threshold: float | None = None

    for j in range(n_features):
        unique_vals = np.unique(X_arr[:, j])
        if unique_vals.size < 2:
            continue
        # Ngưỡng ứng viên là trung điểm giữa hai giá trị phân biệt liên tiếp
        thresholds = 0.5 * (unique_vals[:-1] + unique_vals[1:])

        for t in thresholds:
            left_mask = X_arr[:, j] <= t
            n_left = int(np.sum(left_mask))
            n_right = n_samples - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue

            imp_left = compute_impurity(y_arr[left_mask], criterion=criterion)
            imp_right = compute_impurity(y_arr[~left_mask], criterion=criterion)
            weighted_imp = (n_left / n_samples) * imp_left + (n_right / n_samples) * imp_right
            gain = parent_imp - weighted_imp

            # Dùng sai số nhỏ 1e-12 để tránh chia vô ích khi độ bất thuần không giảm
            if gain > best_gain + 1e-12:
                best_gain = float(gain)
                best_feature = j
                best_threshold = float(t)

    return best_feature, best_threshold, best_gain


# === SNIPPET: decision_tree_scratch | Cài đặt Decision Tree CART phân loại từ đầu bằng NumPy ===
@dataclass
class TreeNode:
    """Một nút trong cây quyết định nhị phân CART."""

    n_samples: int
    impurity: float
    predicted_class: object
    class_probs: np.ndarray
    feature_idx: int | None = None
    threshold: float | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature_idx is None


class DecisionTreeClassifierScratch:
    """Bộ phân loại cây quyết định nhị phân theo thuật toán CART."""

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None:
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion phải là 'gini' hoặc 'entropy'.")
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth phải >= 1 hoặc None.")
        if min_samples_split < 2 or min_samples_leaf < 1:
            raise ValueError("Cần min_samples_split >= 2 và min_samples_leaf >= 1.")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.classes_: np.ndarray | None = None
        self.root_: TreeNode | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifierScratch:
        """Xây dựng cây quyết định đệ quy từ tập huấn luyện X (n, d) và y (n,)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải có shape (n, d) và y phải có shape (n,).")
        self.classes_ = np.unique(y_arr)
        self.root_ = self._build_tree(X_arr, y_arr, depth=0)
        return self

    def _node_probs(self, y: np.ndarray) -> tuple[object, np.ndarray]:
        assert self.classes_ is not None
        probs = np.array([np.mean(y == cls) for cls in self.classes_], dtype=np.float64)
        pred_cls = self.classes_[int(np.argmax(probs))]
        return pred_cls, probs

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        n_samples = X.shape[0]
        impurity = compute_impurity(y, criterion=self.criterion)
        pred_cls, probs = self._node_probs(y)

        # Kiểm tra các điều kiện dừng trước khi thử chia nhánh
        reached_max_depth = self.max_depth is not None and depth >= self.max_depth
        too_few_samples = n_samples < self.min_samples_split
        is_pure = impurity <= 1e-12
        if reached_max_depth or too_few_samples or is_pure:
            return TreeNode(n_samples=n_samples, impurity=impurity, predicted_class=pred_cls, class_probs=probs)

        feat_idx, thresh, gain = find_best_split(
            X, y, criterion=self.criterion, min_samples_leaf=self.min_samples_leaf
        )
        if feat_idx is None or thresh is None or gain <= 1e-12:
            return TreeNode(n_samples=n_samples, impurity=impurity, predicted_class=pred_cls, class_probs=probs)

        left_mask = X[:, feat_idx] <= thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)
        return TreeNode(
            n_samples=n_samples,
            impurity=impurity,
            predicted_class=pred_cls,
            class_probs=probs,
            feature_idx=feat_idx,
            threshold=thresh,
            left=left_child,
            right=right_child,
        )

    def _predict_row_proba(self, row: np.ndarray, node: TreeNode) -> np.ndarray:
        if node.is_leaf:
            return node.class_probs
        assert node.feature_idx is not None and node.threshold is not None
        if row[node.feature_idx] <= node.threshold:
            assert node.left is not None
            return self._predict_row_proba(row, node.left)
        assert node.right is not None
        return self._predict_row_proba(row, node.right)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Trả về ma trận xác suất (m, K) tại nút lá tương ứng của từng mẫu."""
        if self.root_ is None or self.classes_ is None:
            raise RuntimeError("Mô hình chưa được gọi fit().")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError("X phải là mảng 2D có shape (m, d).")
        if X_arr.shape[0] == 0:
            return np.empty((0, len(self.classes_)), dtype=np.float64)
        return np.vstack([self._predict_row_proba(row, self.root_) for row in X_arr])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn lớp chiếm đa số tại nút lá."""
        assert self.classes_ is not None
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


# === SNIPPET: decision_tree_sklearn | So sánh với scikit-learn, tính bất biến thang đo và cắt tỉa ccp_alpha ===
def run_sklearn_experiments(seed: int = SEED) -> dict[str, object]:
    """Khảo sát quá khớp theo max_depth, bất biến thang đo và chọn ccp_alpha bằng CV."""
    X, y = make_moons(n_samples=320, noise=0.28, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )

    # 1. So sánh độ sâu cây: cây sâu tự do dễ quá khớp nhiễu tập huấn luyện
    depth_report: dict[str, dict[str, float | int]] = {}
    for depth in [1, 2, 4, None]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=seed).fit(X_train, y_train)
        key = str(depth) if depth is not None else "None"
        depth_report[key] = {
            "train_acc": round(float(accuracy_score(y_train, clf.predict(X_train))), 4),
            "test_acc": round(float(accuracy_score(y_test, clf.predict(X_test))), 4),
            "n_leaves": int(clf.get_n_leaves()),
        }

    # 2. Kiểm chứng tính bất biến với phép co giãn đơn điệu (chỉ phụ thuộc thứ tự ngưỡng)
    X_rescaled_train = X_train * np.array([10_000.0, 0.01])
    X_rescaled_test = X_test * np.array([10_000.0, 0.01])
    tree_raw = DecisionTreeClassifier(max_depth=4, random_state=seed).fit(X_train, y_train)
    tree_scaled = DecisionTreeClassifier(max_depth=4, random_state=seed).fit(X_rescaled_train, y_train)
    acc_raw = float(accuracy_score(y_test, tree_raw.predict(X_test)))
    acc_scaled = float(accuracy_score(y_test, tree_scaled.predict(X_rescaled_test)))

    # 3. Cắt tỉa Cost-Complexity Pruning (ccp_alpha) bằng Stratified 5-Fold CV trên tập train
    base_tree = DecisionTreeClassifier(random_state=seed)
    path = base_tree.cost_complexity_pruning_path(X_train, y_train)
    # Bỏ giá trị alpha cuối cùng (chỉ còn đúng 1 nút gốc)
    alphas = np.unique(np.round(path.ccp_alphas[:-1], 6))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    cv_scores = []
    for alpha in alphas:
        pipe = Pipeline([
            ("scaler", StandardScaler()),  # Thêm vào Pipeline chỉ để minh họa không ảnh hưởng cây
            ("tree", DecisionTreeClassifier(ccp_alpha=float(alpha), random_state=seed)),
        ])
        cv_scores.append(float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy"))))

    best_idx = int(np.argmax(cv_scores))
    best_alpha = float(alphas[best_idx])
    pruned_tree = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=seed).fit(X_train, y_train)
    pruned_test_acc = float(accuracy_score(y_test, pruned_tree.predict(X_test)))

    # 4. Cây hồi quy: chia miền thành các hàm hằng từng đoạn (giảm MSE)
    rng = np.random.default_rng(seed)
    X_reg = np.sort(rng.uniform(-3.0, 3.0, size=120))[:, np.newaxis]
    y_reg = np.sin(X_reg[:, 0]) + rng.normal(0.0, 0.18, size=120)
    reg_d2 = DecisionTreeRegressor(max_depth=2, random_state=seed).fit(X_reg, y_reg)
    reg_d6 = DecisionTreeRegressor(max_depth=6, random_state=seed).fit(X_reg, y_reg)

    return {
        "depth_report": depth_report,
        "scale_invariance": (round(acc_raw, 4), round(acc_scaled, 4)),
        "best_ccp_alpha": round(best_alpha, 4),
        "best_cv_acc": round(cv_scores[best_idx], 4),
        "pruned_test_acc": round(pruned_test_acc, 4),
        "pruned_leaves": int(pruned_tree.get_n_leaves()),
        "reg_mse_d2": round(float(mean_squared_error(y_reg, reg_d2.predict(X_reg))), 4),
        "reg_mse_d6": round(float(mean_squared_error(y_reg, reg_d6.predict(X_reg))), 4),
    }


def main() -> None:
    # 1. Kiểm chứng ví dụ tính bằng tay (8 mẫu, 2 đặc trưng)
    X_hand = np.array([
        [2.0, 5.0],
        [3.0, 8.5],
        [4.0, 4.0],
        [5.0, 7.5],
        [6.0, 5.0],
        [7.0, 4.5],
        [8.0, 8.0],
        [9.0, 6.0],
    ])
    y_hand = np.array([0, 1, 0, 0, 0, 1, 1, 1])

    print("=== 1. Kiểm chứng ví dụ tính bằng tay ===")
    print(f"Gini gốc S: {compute_impurity(y_hand, 'gini'):.4f} | Entropy gốc S: {compute_impurity(y_hand, 'entropy'):.4f}")
    for crit in ("gini", "entropy"):
        f_idx, thresh, gain = find_best_split(X_hand, y_hand, criterion=crit)
        print(f"[{crit:<7}] Chia gốc tốt nhất: x{f_idx + 1} <= {thresh:.2f} | Gain = {gain:.4f}")

    # Đối chiếu nhánh con bên trái (x1 <= 6.5)
    left_mask = X_hand[:, 0] <= 6.5
    f_l, t_l, g_l = find_best_split(X_hand[left_mask], y_hand[left_mask], criterion="gini")
    print(
        f"Nhánh trái (n={int(np.sum(left_mask))}, Gini={compute_impurity(y_hand[left_mask], 'gini'):.4f}) "
        f"-> Chia tốt nhất: x{f_l + 1} <= {t_l:.2f} | Gain = {g_l:.4f}"
    )

    # Đối chiếu mô hình Scratch và scikit-learn
    X_queries = np.array([[5.0, 6.0], [3.0, 8.5], [7.5, 5.0]])
    scratch_tree = DecisionTreeClassifierScratch(criterion="gini").fit(X_hand, y_hand)
    sk_tree = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(X_hand, y_hand)

    pred_scratch = scratch_tree.predict(X_queries)
    pred_sk = sk_tree.predict(X_queries)
    proba_scratch = scratch_tree.predict_proba(X_queries)
    proba_sk = sk_tree.predict_proba(X_queries)
    assert np.array_equal(pred_scratch, pred_sk)
    assert np.allclose(proba_scratch, proba_sk)

    print("\n=== 2. Đối chiếu DecisionTreeClassifierScratch và scikit-learn ===")
    print("Luật cây học được từ scikit-learn:")
    print(export_text(sk_tree, feature_names=["x1", "x2"]).rstrip())
    print(f"Dự đoán trên 3 điểm truy vấn: {pred_scratch.tolist()} (khớp 100% sklearn)")

    # 3. Thử nghiệm độ sâu, bất biến thang đo và cắt tỉa ccp_alpha
    report = run_sklearn_experiments(SEED)
    print("\n=== 3. Khảo sát max_depth, bất biến thang đo và cắt tỉa ccp_alpha ===")
    for depth_key, stats in report["depth_report"].items():  # type: ignore[union-attr]
        print(
            f"max_depth={depth_key:<4} | leaves={stats['n_leaves']:<2} "
            f"| Train Acc={stats['train_acc']:.4f} | Test Acc={stats['test_acc']:.4f}"
        )
    acc_raw, acc_scaled = report["scale_invariance"]  # type: ignore[misc]
    print(f"Tính bất biến thang đo: Raw Acc={acc_raw:.4f} vs Rescaled Acc={acc_scaled:.4f}")
    print(
        f"Cắt tỉa tối ưu: ccp_alpha={report['best_ccp_alpha']} "
        f"| CV Acc={report['best_cv_acc']} | Pruned Test Acc={report['pruned_test_acc']} "
        f"(số lá={report['pruned_leaves']})"
    )
    print(f"Cây hồi quy sin(x) train MSE: max_depth=2 -> {report['reg_mse_d2']} | max_depth=6 -> {report['reg_mse_d6']}")


if __name__ == "__main__":
    main()
