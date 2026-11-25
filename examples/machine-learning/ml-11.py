"""ML-11: Random Forest và Bagging bằng NumPy và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

SEED = 42


# === SNIPPET: bootstrap_oob | Lấy mẫu Bootstrap, tỷ lệ Out-of-Bag và ví dụ tính tay ===
def estimate_bootstrap_oob_ratio(n_samples: int = 1000, n_bootstraps: int = 200, seed: int = SEED) -> tuple[float, float]:
    """Kiểm chứng thực nghiệm tỷ lệ mẫu duy nhất (~63.2%) và OOB (~36.8%) khi lấy mẫu hoàn lại."""
    if n_samples < 1 or n_bootstraps < 1:
        raise ValueError("n_samples và n_bootstraps phải >= 1.")
    rng = np.random.default_rng(seed)
    unique_ratios = []
    oob_ratios = []
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n_samples, size=n_samples)
        unique_count = len(np.unique(idx))
        unique_ratios.append(unique_count / n_samples)
        oob_ratios.append((n_samples - unique_count) / n_samples)
    return float(np.mean(unique_ratios)), float(np.mean(oob_ratios))


def gini_impurity(y: np.ndarray) -> float:
    """Tính chỉ số bất thuần Gini cho nhãn nhị phân/đa lớp."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return float(1.0 - np.sum(probs**2))


def best_split_candidates(
    X_node: np.ndarray,
    y_node: np.ndarray,
    feature_indices: np.ndarray,
    n_classes: int | None = None,
) -> tuple[int, float, float, np.ndarray, np.ndarray] | None:
    """Tìm cặp (đặc trưng, ngưỡng) trong feature_indices giúp giảm Gini nhiều nhất (vector hóa)."""
    n_node = len(y_node)
    if n_node < 2 or gini_impurity(y_node) == 0.0:
        return None

    k_classes = int(np.max(y_node)) + 1 if n_classes is None else n_classes
    parent_gini = gini_impurity(y_node)
    best_gain = 0.0
    best_feat = -1
    best_thr = 0.0

    # Mã hóa nhãn thành one-hot (n_node, k_classes) để dùng cumsum tính nhanh mọi ngưỡng
    one_hot = np.eye(k_classes, dtype=np.float64)[y_node]
    n_left = np.arange(1, n_node, dtype=np.float64)
    n_right = float(n_node) - n_left

    for feat_idx in feature_indices:
        col = X_node[:, feat_idx]
        order = np.argsort(col, kind="mergesort")
        x_sorted = col[order]
        valid = x_sorted[:-1] < x_sorted[1:] - 1e-12
        if not np.any(valid):
            continue

        left_counts = np.cumsum(one_hot[order], axis=0)[:-1]
        right_counts = left_counts[-1] + one_hot[order[-1]] - left_counts

        gini_left = 1.0 - np.sum((left_counts / n_left[:, np.newaxis]) ** 2, axis=1)
        gini_right = 1.0 - np.sum((right_counts / n_right[:, np.newaxis]) ** 2, axis=1)
        weighted_gini = (n_left * gini_left + n_right * gini_right) / float(n_node)
        gains = np.where(valid, parent_gini - weighted_gini, -1.0)

        idx_best = int(np.argmax(gains))
        gain = float(gains[idx_best])
        if gain > best_gain + 1e-12:
            best_gain = gain
            best_feat = int(feat_idx)
            best_thr = float(0.5 * (x_sorted[idx_best] + x_sorted[idx_best + 1]))

    if best_feat < 0:
        return None
    left_mask = X_node[:, best_feat] <= best_thr
    return best_feat, best_thr, best_gain, left_mask, ~left_mask


# === SNIPPET: rf_scratch | Cài đặt Random Forest từ đầu bằng NumPy ===
class _TreeNode:
    """Nút trong cây quyết định CART nhị phân/đa lớp."""

    def __init__(
        self,
        feature: int | None = None,
        threshold: float | None = None,
        left: _TreeNode | None = None,
        right: _TreeNode | None = None,
        class_probs: np.ndarray | None = None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.class_probs = class_probs


class DecisionTreeScratch:
    """Cây quyết định cơ sở cho Bagging và Random Forest (chọn ngẫu nhiên m đặc trưng tại mỗi nút)."""

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 2,
        max_features: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng(SEED)
        self.n_classes_: int = 0
        self.n_features_: int = 0
        self.feature_importances_: np.ndarray = np.array([], dtype=np.float64)
        self.root_: _TreeNode | None = None

    def fit(
        self, X: np.ndarray, y: np.ndarray, total_n: int | None = None, n_classes: int | None = None
    ) -> DecisionTreeScratch:
        """Huấn luyện cây trên tập dữ liệu (hoặc bootstrap sample) với lấy mẫu đặc trưng ở từng nút."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        self.n_features_ = X_arr.shape[1]
        self.n_classes_ = n_classes if n_classes is not None else int(np.max(y_arr)) + 1
        self.feature_importances_ = np.zeros(self.n_features_, dtype=np.float64)
        denom = float(total_n if total_n is not None else X_arr.shape[0])
        self.root_ = self._build(X_arr, y_arr, depth=0, total_n=denom)
        imp_sum = float(np.sum(self.feature_importances_))
        if imp_sum > 0.0:
            self.feature_importances_ /= imp_sum
        return self

    def _leaf_probs(self, y_node: np.ndarray) -> np.ndarray:
        counts = np.bincount(y_node, minlength=self.n_classes_).astype(np.float64)
        return counts / float(len(y_node))

    def _build(self, X_node: np.ndarray, y_node: np.ndarray, depth: int, total_n: float) -> _TreeNode:
        n_node = len(y_node)
        if depth >= self.max_depth or n_node < self.min_samples_split or gini_impurity(y_node) == 0.0:
            return _TreeNode(class_probs=self._leaf_probs(y_node))

        # Lấy mẫu không hoàn lại m đặc trưng tại ĐÚNG nút hiện tại để giảm tương quan giữa các cây
        m = self.n_features_ if self.max_features is None else min(self.max_features, self.n_features_)
        cand_features = self.rng.choice(self.n_features_, size=m, replace=False)

        split = best_split_candidates(X_node, y_node, cand_features, n_classes=self.n_classes_)
        if split is None:
            return _TreeNode(class_probs=self._leaf_probs(y_node))

        feat_idx, thr, gain, left_mask, right_mask = split
        # Đóng góp vào mức giảm Gini có trọng số (Mean Decrease Impurity)
        self.feature_importances_[feat_idx] += (n_node / total_n) * gain

        left_child = self._build(X_node[left_mask], y_node[left_mask], depth + 1, total_n)
        right_child = self._build(X_node[right_mask], y_node[right_mask], depth + 1, total_n)
        return _TreeNode(feature=feat_idx, threshold=thr, left=left_child, right=right_child)

    def _predict_batch(self, X_arr: np.ndarray, node: _TreeNode, out: np.ndarray, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        if node.class_probs is not None:
            out[mask] = node.class_probs
            return
        assert node.feature is not None and node.threshold is not None
        assert node.left is not None and node.right is not None
        go_left = mask & (X_arr[:, node.feature] <= node.threshold)
        go_right = mask & ~go_left
        self._predict_batch(X_arr, node.left, out, go_left)
        self._predict_batch(X_arr, node.right, out, go_right)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.root_ is None:
            raise RuntimeError("Cây chưa được fit().")
        X_arr = np.asarray(X, dtype=np.float64)
        out = np.zeros((X_arr.shape[0], self.n_classes_), dtype=np.float64)
        self._predict_batch(X_arr, self.root_, out, np.ones(X_arr.shape[0], dtype=bool))
        return out


class RandomForestScratch:
    """Bộ phân loại Bagging (max_features='all') và Random Forest (max_features='sqrt') bằng NumPy."""

    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: int = 6,
        min_samples_split: int = 2,
        max_features: str | int = "sqrt",
        seed: int = SEED,
    ) -> None:
        if n_estimators < 1 or max_depth < 1:
            raise ValueError("n_estimators và max_depth phải >= 1.")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed
        self.trees_: list[DecisionTreeScratch] = []
        self.classes_: np.ndarray = np.array([], dtype=np.int64)
        self.oob_score_: float | None = None
        self.feature_importances_: np.ndarray = np.array([], dtype=np.float64)

    def _resolve_max_features(self, n_features: int) -> int:
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "all":
            return n_features
        if isinstance(self.max_features, int) and not isinstance(self.max_features, bool) and 1 <= self.max_features <= n_features:
            return self.max_features
        raise ValueError("max_features phải là 'sqrt', 'all' hoặc số nguyên trong [1, d].")

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] == 0:
            raise ValueError("X phải có shape (n, d) khác rỗng và y phải có shape (n,).")

        self.classes_, y_encoded = np.unique(y_arr, return_inverse=True)
        n_samples, n_features = X_arr.shape
        n_classes = len(self.classes_)
        m_features = self._resolve_max_features(n_features)

        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        oob_prob_sum = np.zeros((n_samples, n_classes), dtype=np.float64)
        oob_counts = np.zeros(n_samples, dtype=np.int64)
        importances = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.n_estimators):
            # Lấy mẫu bootstrap có hoàn lại kích thước n_samples
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            in_bag = np.zeros(n_samples, dtype=bool)
            in_bag[boot_idx] = True
            oob_idx = np.flatnonzero(~in_bag)

            tree = DecisionTreeScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=m_features,
                rng=rng,
            )
            tree.fit(X_arr[boot_idx], y_encoded[boot_idx], total_n=n_samples, n_classes=n_classes)
            self.trees_.append(tree)
            importances += tree.feature_importances_

            # Chỉ dùng các cây KHÔNG thấy mẫu i khi huấn luyện để ước lượng OOB
            if len(oob_idx) > 0:
                oob_prob_sum[oob_idx] += tree.predict_proba(X_arr[oob_idx])
                oob_counts[oob_idx] += 1

        self.feature_importances_ = importances / float(self.n_estimators)
        valid_oob = oob_counts > 0
        if np.any(valid_oob):
            oob_preds = np.argmax(oob_prob_sum[valid_oob] / oob_counts[valid_oob, np.newaxis], axis=1)
            self.oob_score_ = float(np.mean(oob_preds == y_encoded[valid_oob]))
        else:
            self.oob_score_ = None
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.trees_:
            raise RuntimeError("Mô hình chưa được fit().")
        probs = np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


# === SNIPPET: bagging_vs_rf_sklearn | So sánh Single Tree, Bagging và Random Forest ===
def mean_pairwise_tree_correlation(estimators: list[object], X_eval: np.ndarray) -> float:
    """Tính hệ số tương quan Pearson trung bình theo cặp giữa các cây trên tập đánh giá."""
    tree_probs = np.array([est.predict_proba(X_eval)[:, 1] for est in estimators])
    corr_matrix = np.corrcoef(tree_probs)
    upper_idx = np.triu_indices(len(estimators), k=1)
    return float(np.mean(corr_matrix[upper_idx]))


def compare_ensemble_methods(seed: int = SEED) -> dict[str, object]:
    """Đối chiếu Single Decision Tree, Bagging và Random Forest trên dữ liệu tổng hợp."""
    X, y = make_classification(
        n_samples=600,
        n_features=12,
        n_informative=4,
        n_redundant=4,
        n_clusters_per_class=2,
        flip_y=0.08,
        random_state=seed,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )

    dt = DecisionTreeClassifier(random_state=seed).fit(X_train, y_train)
    bag = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=seed),
        n_estimators=60,
        oob_score=True,
        random_state=seed,
    ).fit(X_train, y_train)
    rf = RandomForestClassifier(
        n_estimators=60,
        max_features="sqrt",
        oob_score=True,
        random_state=seed,
    ).fit(X_train, y_train)

    # Đối chiếu với cài đặt NumPy từ đầu (20 cây, max_depth=5)
    scratch_bag = RandomForestScratch(
        n_estimators=20, max_depth=5, max_features="all", seed=seed
    ).fit(X_train, y_train)
    scratch_rf = RandomForestScratch(
        n_estimators=20, max_depth=5, max_features="sqrt", seed=seed
    ).fit(X_train, y_train)

    return {
        "dt_train": round(float(accuracy_score(y_train, dt.predict(X_train))), 4),
        "dt_test": round(float(accuracy_score(y_test, dt.predict(X_test))), 4),
        "bag_oob": round(float(bag.oob_score_), 4),
        "bag_test": round(float(accuracy_score(y_test, bag.predict(X_test))), 4),
        "bag_rho": round(mean_pairwise_tree_correlation(bag.estimators_, X_test), 4),
        "rf_oob": round(float(rf.oob_score_), 4),
        "rf_test": round(float(accuracy_score(y_test, rf.predict(X_test))), 4),
        "rf_rho": round(mean_pairwise_tree_correlation(rf.estimators_, X_test), 4),
        "scratch_bag_oob": round(float(scratch_bag.oob_score_ or 0.0), 4),
        "scratch_bag_test": round(float(accuracy_score(y_test, scratch_bag.predict(X_test))), 4),
        "scratch_rf_oob": round(float(scratch_rf.oob_score_ or 0.0), 4),
        "scratch_rf_test": round(float(accuracy_score(y_test, scratch_rf.predict(X_test))), 4),
        "rf_top3_features": np.argsort(rf.feature_importances_)[::-1][:3].tolist(),
    }


def verify_hand_worked_example() -> None:
    """Kiểm chứng chính xác ví dụ tính bằng tay (n=6, d=3, B=3 cây gốc sâu 1)."""
    X_hand = np.array([
        [2.0, 3.0, 0.8],
        [3.0, 4.0, 0.7],
        [5.0, 2.0, 0.6],
        [4.0, 7.0, 0.4],
        [7.0, 8.0, 0.2],
        [8.0, 5.0, 0.3],
    ])
    y_hand = np.array([0, 0, 0, 1, 1, 1])
    boot_indices = [
        [0, 1, 1, 3, 4, 4],
        [0, 2, 2, 4, 5, 5],
        [1, 2, 3, 3, 5, 5],
    ]
    feat_subsets = [
        np.array([0]),
        np.array([1]),
        np.array([2]),
    ]
    x_query = np.array([4.5, 3.5, 0.35])

    print("=== 1. Kiểm chứng ví dụ tính bằng tay (n=6, d=3, B=3, m=1) ===")
    oob_preds: dict[int, list[float]] = {i: [] for i in range(len(X_hand))}
    query_votes: list[int] = []

    for b, (idxs, cand_feats) in enumerate(zip(boot_indices, feat_subsets), start=1):
        split = best_split_candidates(X_hand[idxs], y_hand[idxs], cand_feats)
        assert split is not None
        feat_idx, thr, gain, left_mask, right_mask = split
        p_left = float(np.mean(y_hand[idxs][left_mask] == 1))
        p_right = float(np.mean(y_hand[idxs][right_mask] == 1))

        q_p1 = p_left if x_query[feat_idx] <= thr else p_right
        query_votes.append(int(q_p1 >= 0.5))
        oob_set = sorted(set(range(len(X_hand))) - set(idxs))
        for i in oob_set:
            p1 = p_left if X_hand[i, feat_idx] <= thr else p_right
            oob_preds[i].append(p1)

        print(
            f"Cây {b} (idx={idxs}, m_feats={cand_feats.tolist()}, OOB={oob_set}): "
            f"x_{feat_idx} <= {thr:.2f} | gain={gain:.4f} | q_pred={int(q_p1 >= 0.5)}"
        )

    oob_acc = sum(int((np.mean(oob_preds[i]) >= 0.5) == y_hand[i]) for i in range(len(X_hand))) / len(X_hand)
    p1_ensemble = float(np.mean(query_votes))
    print(f"Dự đoán tổng hợp cho x_query={x_query.tolist()}: P(y=1)={p1_ensemble:.4f}, y_hat={int(p1_ensemble >= 0.5)}")
    print(f"OOB Accuracy tính tay: {oob_acc:.4f} (5/6)")

    # Kiểm chứng công thức phương sai: Var = rho * sigma^2 + ((1 - rho) / B) * sigma^2
    sigma2, b_trees = 1.0, 25
    var_bag = 0.60 * sigma2 + ((1.0 - 0.60) / b_trees) * sigma2
    var_rf = 0.25 * sigma2 + ((1.0 - 0.25) / b_trees) * sigma2
    print(f"Công thức phương sai (B={b_trees}, sigma^2={sigma2}): Bagging(rho=0.60)={var_bag:.4f}, RF(rho=0.25)={var_rf:.4f}")


def main() -> None:
    verify_hand_worked_example()

    uniq_ratio, oob_ratio = estimate_bootstrap_oob_ratio(n_samples=1000, n_bootstraps=200, seed=SEED)
    print("\n=== 2. Kiểm chứng tỷ lệ Bootstrap và Out-of-Bag ===")
    print(f"Lý thuyết: Unique = {1 - np.exp(-1):.4f}, OOB = {np.exp(-1):.4f}")
    print(f"Thực nghiệm (n=1000, B=200): Unique = {uniq_ratio:.4f}, OOB = {oob_ratio:.4f}")

    report = compare_ensemble_methods(SEED)
    print("\n=== 3. So sánh Single Tree, Bagging và Random Forest ===")
    print(f"Single Tree (sklearn): Train = {report['dt_train']}, Test = {report['dt_test']}")
    print(
        f"Bagging (sklearn, 60 cây): OOB = {report['bag_oob']}, Test = {report['bag_test']}, "
        f"Tương quan cặp trung bình rho = {report['bag_rho']}"
    )
    print(
        f"Random Forest (sklearn, 60 cây, sqrt): OOB = {report['rf_oob']}, Test = {report['rf_test']}, "
        f"Tương quan cặp trung bình rho = {report['rf_rho']}"
    )
    print(f"Scratch NumPy (20 cây, max_depth=5) Bagging: OOB = {report['scratch_bag_oob']:.4f}, Test = {report['scratch_bag_test']:.4f}")
    print(f"Scratch NumPy (20 cây, max_depth=5) RF sqrt: OOB = {report['scratch_rf_oob']:.4f}, Test = {report['scratch_rf_test']:.4f}")
    print(f"Top 3 đặc trưng quan trọng nhất (sklearn RF): {report['rf_top3_features']}")


if __name__ == "__main__":
    main()
