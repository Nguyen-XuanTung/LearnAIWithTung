"""ML-25: Phát hiện bất thường (Anomaly Detection) với Isolation Forest, LOF và One-Class SVM."""

from __future__ import annotations

import math
import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

SEED = 42


# === SNIPPET: scratch_iforest_and_lof | Tự cài đặt Isolation Forest và Local Outlier Factor (LOF) ===
def average_path_length(n_samples: int) -> float:
    """Tính độ dài đường đi trung bình lý thuyết c(m) của cây tìm kiếm nhị phân chưa thành công."""
    if n_samples < 0:
        raise ValueError("n_samples phải không âm.")
    if n_samples < 2:
        return 0.0
    if n_samples == 2:
        return 1.0
    harmonic = math.log(n_samples - 1) + float(np.euler_gamma)
    return 2.0 * harmonic - 2.0 * (n_samples - 1) / n_samples


class IsolationTreeScratch:
    """Một cây cô lập (iTree) chia ngẫu nhiên theo trục tọa độ."""

    def __init__(self, max_depth: int, rng: np.random.Generator) -> None:
        self.max_depth = max_depth
        self.rng = rng
        self.tree: dict[str, object] = {}

    def _build(self, X: np.ndarray, depth: int) -> dict[str, object]:
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples <= 1:
            return {"is_leaf": True, "size": n_samples}

        # Chọn ngẫu nhiên một đặc trưng có độ biến thiên khác 0 để tránh chia vô ích
        mins = X.min(axis=0)
        maxs = X.max(axis=0)
        valid_cols = np.where(maxs > mins)[0]
        if len(valid_cols) == 0:
            return {"is_leaf": True, "size": n_samples}

        feat = int(self.rng.choice(valid_cols))
        split_val = float(self.rng.uniform(mins[feat], maxs[feat]))
        left_mask = X[:, feat] < split_val

        return {
            "is_leaf": False,
            "feature": feat,
            "threshold": split_val,
            "left": self._build(X[left_mask], depth + 1),
            "right": self._build(X[~left_mask], depth + 1),
        }

    def fit(self, X: np.ndarray) -> IsolationTreeScratch:
        self.tree = self._build(X, 0)
        return self

    def path_length(self, x: np.ndarray) -> float:
        """Tính độ sâu h(x) từ gốc đến lá, cộng phần hiệu chỉnh c(size) nếu lá còn > 1 mẫu."""
        node = self.tree
        edges = 0
        while not bool(node["is_leaf"]):
            feat = int(node["feature"])  # type: ignore[arg-type]
            thresh = float(node["threshold"])  # type: ignore[arg-type]
            node = node["left"] if x[feat] < thresh else node["right"]  # type: ignore[assignment]
            edges += 1
        return float(edges) + average_path_length(int(node["size"]))  # type: ignore[arg-type]


class IsolationForestScratch:
    """Mô hình Isolation Forest cài đặt bằng NumPy thuần."""

    def __init__(self, n_estimators: int = 100, max_samples: int = 256, random_state: int = SEED) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.trees: list[IsolationTreeScratch] = []
        self.psi_: int = 0

    def fit(self, X: np.ndarray) -> IsolationForestScratch:
        rng = np.random.default_rng(self.random_state)
        n_samples = X.shape[0]
        self.psi_ = min(self.max_samples, n_samples)
        max_depth = max(1, int(math.ceil(math.log2(max(2, self.psi_)))))

        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n_samples, size=self.psi_, replace=False)
            tree = IsolationTreeScratch(max_depth=max_depth, rng=rng).fit(X[idx])
            self.trees.append(tree)
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Trả về điểm bất thường s(x, psi) trong (0, 1]; càng gần 1 càng bất thường."""
        c_psi = average_path_length(self.psi_)
        if c_psi <= 0.0:
            return np.full(X.shape[0], 0.5, dtype=np.float64)
        mean_depths = np.array(
            [np.mean([tree.path_length(x) for tree in self.trees]) for x in X],
            dtype=np.float64,
        )
        return np.power(2.0, -mean_depths / c_psi)


def compute_lof_scratch(X: np.ndarray, k: int = 2) -> np.ndarray:
    """Tính chỉ số Local Outlier Factor (LOF) bằng NumPy theo đúng 4 bước định nghĩa."""
    n = X.shape[0]
    if k < 1 or k >= n:
        raise ValueError("Tham số k phải thỏa mãn 1 <= k < số mẫu n.")

    diff = X[:, None, :] - X[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))

    # Loại bỏ chính điểm đó khỏi danh sách láng giềng khi tìm k-distance
    k_dist = np.zeros(n, dtype=np.float64)
    neighbors: list[np.ndarray] = []
    for i in range(n):
        other_dists = np.delete(dist_matrix[i], i)
        k_dist[i] = float(np.partition(other_dists, k - 1)[k - 1])
        mask = (dist_matrix[i] <= k_dist[i] + 1e-12) & (np.arange(n) != i)
        neighbors.append(np.where(mask)[0])

    # reach-dist_k(p, o) = max(k_dist(o), d(p, o))
    lrd = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nbrs = neighbors[i]
        reach_dists = np.maximum(k_dist[nbrs], dist_matrix[i, nbrs])
        mean_reach = float(np.mean(reach_dists))
        lrd[i] = 1.0 / mean_reach if mean_reach > 1e-12 else 1e12

    lof = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nbrs = neighbors[i]
        lof[i] = float(np.mean(lrd[nbrs] / lrd[i]))
    return lof


def verify_hand_worked_examples() -> None:
    """Kiểm chứng ví dụ tính bằng tay cho LOF (k=2) và Isolation Forest."""
    X_hand = np.array([[0.0], [1.0], [1.4], [3.0], [8.0]])
    lof_scratch = compute_lof_scratch(X_hand, k=2)
    lof_sk = -LocalOutlierFactor(n_neighbors=2).fit(X_hand).negative_outlier_factor_

    assert np.allclose(lof_scratch, lof_sk, atol=1e-6), "LOF scratch phải khớp sklearn"
    print("=== Phần 1: Đối chiếu ví dụ tính tay LOF (n=5, k=2) ===")
    print("LOF scratch:", [round(float(v), 6) for v in lof_scratch])
    print("LOF sklearn:", [round(float(v), 6) for v in lof_sk])

    c8 = average_path_length(8)
    eh_a = (1.0 + 1.0 + 2.0) / 3.0
    eh_b = (4.0 + 5.0 + (4.0 + average_path_length(2))) / 3.0
    score_a = 2.0 ** (-eh_a / c8)
    score_b = 2.0 ** (-eh_b / c8)
    print("=== Phần 2: Đối chiếu ví dụ tính tay Isolation Forest (psi=8) ===")
    print(f"c(8) = {c8:.6f} | s(x_A) = {score_a:.6f} (E[h]={eh_a:.6f}) | s(x_B) = {score_b:.6f} (E[h]={eh_b:.6f})")


# === SNIPPET: multi_density_comparison | So sánh Isolation Forest, LOF và One-Class SVM trên cụm đa mật độ ===
def build_multi_density_dataset(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Tạo dữ liệu 2 cụm bình thường khác mật độ + bất thường toàn cục và cục bộ."""
    rng = np.random.default_rng(seed)
    # Cụm 1: dày đặc quanh (0, 0), độ lệch chuẩn nhỏ 0.30
    cluster_dense = rng.normal(loc=(0.0, 0.0), scale=0.30, size=(180, 2))
    # Cụm 2: thưa hơn quanh (5.5, 5.5), độ lệch chuẩn 1.15
    cluster_sparse = rng.normal(loc=(5.5, 5.5), scale=1.15, size=(180, 2))
    X_normal = np.vstack([cluster_dense, cluster_sparse])

    # Bất thường cục bộ nằm ngay sát cụm dày đặc (khoảng cách ~1.4 từ gốc, vẫn nhỏ hơn bán kính cụm thưa)
    local_anomalies = np.array([
        [1.35, 0.25], [-1.30, -0.35], [0.20, 1.40], [-0.25, -1.35],
        [1.10, -0.95], [-1.05, 0.95], [1.45, -0.15], [0.10, -1.45],
    ])
    # Bất thường toàn cục ở xa cả hai cụm
    global_anomalies = np.array([
        [-4.0, 4.5], [9.5, -2.5], [10.0, 9.8], [-3.8, -4.0],
        [4.8, -3.5], [-4.5, 1.2], [9.2, 1.5], [1.0, 8.8],
    ])
    X_anom = np.vstack([local_anomalies, global_anomalies])
    X = np.vstack([X_normal, X_anom])
    y = np.concatenate([np.zeros(len(X_normal), dtype=np.int64), np.ones(len(X_anom), dtype=np.int64)])
    return X, y


def compare_detectors_on_multi_density() -> None:
    """So sánh năng lực xếp hạng PR-AUC và ROC-AUC trên dữ liệu đa mật độ."""
    X, y = build_multi_density_dataset(SEED)
    print(f"\n=== So sánh trên dữ liệu đa mật độ (n={len(X)}, anomalies={int(y.sum())}) ===")

    # Đặt cùng quy ước: score càng cao càng bất thường để tính ROC-AUC và PR-AUC
    if_scratch = IsolationForestScratch(n_estimators=150, max_samples=128, random_state=SEED).fit(X)
    if_sk = IsolationForest(n_estimators=150, max_samples=128, contamination="auto", random_state=SEED).fit(X)
    lof_sk = LocalOutlierFactor(n_neighbors=20, contamination="auto").fit(X)
    ocsvm_raw = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(X)
    ocsvm_scaled = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)),
    ]).fit(X)
    elliptic = EllipticEnvelope(contamination=0.05, random_state=SEED).fit(X)

    scores = {
        "IForest (Scratch)": if_scratch.anomaly_score(X),
        "IForest (sklearn)": -if_sk.score_samples(X),
        "LOF (k=20)": -lof_sk.negative_outlier_factor_,
        "OneClassSVM (Raw)": -ocsvm_raw.score_samples(X),
        "OneClassSVM (Scaled)": -ocsvm_scaled.score_samples(X),
        "EllipticEnvelope": -elliptic.score_samples(X),
    }

    for name, s in scores.items():
        roc = roc_auc_score(y, s)
        ap = average_precision_score(y, s)
        # Kiểm tra riêng 8 điểm bất thường cục bộ xếp hạng trong top 20 hay không
        top20_idx = set(np.argsort(-s)[:20].tolist())
        local_caught = sum(1 for idx in range(360, 368) if idx in top20_idx)
        print(f"{name:22s} | ROC-AUC={roc:.4f} | PR-AUC={ap:.4f} | Local@Top20={local_caught}/8")


# === SNIPPET: novelty_and_threshold_tuning | Novelty Detection, chọn ngưỡng trên Validation và kiểm chứng Test ===
def run_novelty_detection_pipeline() -> None:
    """Huấn luyện trên dữ liệu sạch, chọn ngưỡng bất thường trên Validation và kiểm chứng Test."""
    rng = np.random.default_rng(SEED)

    # Tạo 1200 mẫu bình thường trong 6 chiều (chỉ số cảm biến có tương quan và thang đo khác nhau)
    n_norm = 1200
    z = rng.normal(0.0, 1.0, size=(n_norm, 2))
    X_norm = np.column_stack([
        50.0 + 8.0 * z[:, 0] + rng.normal(0.0, 1.2, n_norm),        # Nhiệt độ (C)
        1200.0 + 180.0 * z[:, 1] + rng.normal(0.0, 25.0, n_norm),    # Vòng quay (RPM)
        3.2 + 0.5 * z[:, 0] - 0.3 * z[:, 1] + rng.normal(0.0, 0.12, n_norm),  # Áp suất
        0.4 + 0.1 * (z[:, 0] ** 2) + rng.normal(0.0, 0.05, n_norm),  # Độ rung
        22.0 + 3.0 * z[:, 1] + rng.normal(0.0, 0.8, n_norm),         # Dòng điện
        100.0 + rng.normal(0.0, 5.0, n_norm),                        # Nhiễu nền
    ])

    # Tạo 36 mẫu bất thường (lệch pha tương quan + tăng nhiệt/rung bất thường)
    n_anom = 36
    X_anom = np.column_stack([
        68.0 + rng.normal(0.0, 5.0, n_anom),
        900.0 + rng.normal(0.0, 120.0, n_anom),
        4.6 + rng.normal(0.0, 0.35, n_anom),
        1.15 + rng.normal(0.0, 0.25, n_anom),
        29.5 + rng.normal(0.0, 2.5, n_anom),
        100.0 + rng.normal(0.0, 5.0, n_anom),
    ])

    # Chia mẫu bình thường: 60% train sạch, 20% val, 20% test
    X_norm_tr, X_norm_tmp = train_test_split(X_norm, test_size=0.40, random_state=SEED)
    X_norm_va, X_norm_te = train_test_split(X_norm_tmp, test_size=0.50, random_state=SEED)
    X_anom_va, X_anom_te = train_test_split(X_anom, test_size=0.50, random_state=SEED)

    X_val = np.vstack([X_norm_va, X_anom_va])
    y_val = np.concatenate([np.zeros(len(X_norm_va), dtype=np.int64), np.ones(len(X_anom_va), dtype=np.int64)])
    X_test = np.vstack([X_norm_te, X_anom_te])
    y_test = np.concatenate([np.zeros(len(X_norm_te), dtype=np.int64), np.ones(len(X_anom_te), dtype=np.int64)])

    print(
        f"\n=== Novelty Detection (Train sạch={X_norm_tr.shape}, "
        f"Val={X_val.shape} pos={y_val.sum()}, Test={X_test.shape} pos={y_test.sum()}) ==="
    )

    detectors = {
        "IsolationForest": IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED),
        "LOF (Raw, no scaler)": LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.05),
        "LOF (novelty=True)": Pipeline([
            ("scaler", StandardScaler()),
            ("lof", LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.05)),
        ]),
        "OneClassSVM": Pipeline([
            ("scaler", StandardScaler()),
            ("svm", OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)),
        ]),
    }

    val_scores = {}
    for name, det in detectors.items():
        det.fit(X_norm_tr)
        # Dùng -decision_function hoặc -score_samples làm điểm bất thường (càng cao càng bất thường)
        s_val = -det.score_samples(X_val)
        val_scores[name] = s_val
        print(f"{name:20s} | Val ROC-AUC={roc_auc_score(y_val, s_val):.4f} | Val PR-AUC={average_precision_score(y_val, s_val):.4f}")

    # Chọn ngưỡng tối đa F1 trên tập Validation cho mô hình IsolationForest và LOF
    for name in ("IsolationForest", "LOF (novelty=True)"):
        det = detectors[name]
        s_val = val_scores[name]
        s_test = -det.score_samples(X_test)

        # So sánh ngưỡng mặc định (predict == -1) với ngưỡng quét trên Validation
        default_test_pred = (det.predict(X_test) == -1).astype(np.int64)
        cand_taus = np.quantile(s_val, np.linspace(0.75, 0.99, 49))
        best_tau = float(cand_taus[0])
        best_val_f1 = -1.0
        for tau in cand_taus:
            f1_val = f1_score(y_val, (s_val >= tau).astype(np.int64), zero_division=0)
            if f1_val > best_val_f1:
                best_val_f1 = f1_val
                best_tau = float(tau)

        tuned_test_pred = (s_test >= best_tau).astype(np.int64)
        print(
            f"[{name}] Default contamination=0.05 -> Test Prec={precision_score(y_test, default_test_pred, zero_division=0):.4f}, "
            f"Rec={recall_score(y_test, default_test_pred):.4f}, F1={f1_score(y_test, default_test_pred):.4f}"
        )
        print(
            f"[{name}] Val-tuned tau={best_tau:.4f} (Val F1={best_val_f1:.4f}) -> "
            f"Test Prec={precision_score(y_test, tuned_test_pred, zero_division=0):.4f}, "
            f"Rec={recall_score(y_test, tuned_test_pred):.4f}, F1={f1_score(y_test, tuned_test_pred):.4f}"
        )


if __name__ == "__main__":
    verify_hand_worked_examples()
    compare_detectors_on_multi_density()
    run_novelty_detection_pipeline()
