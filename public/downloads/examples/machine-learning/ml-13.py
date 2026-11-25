"""ML-13: Gradient Boosting bằng NumPy + DecisionTreeRegressor và scikit-learn."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

SEED = 42


# === SNIPPET: gb_regressor_scratch | Gradient Boosting hồi quy từ đầu (Squared Error & Absolute Error) ===
class GradientBoostingRegressorScratch:
    """Gradient Boosting hồi quy hỗ trợ mất mát bình phương (L2) và tuyệt đối (L1)."""

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int = 1,
        loss: str = "squared_error",
        random_state: int = SEED,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators phải >= 1.")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate phải > 0.")
        if max_depth < 1:
            raise ValueError("max_depth phải >= 1.")
        if loss not in ("squared_error", "absolute_error"):
            raise ValueError("loss chỉ hỗ trợ 'squared_error' hoặc 'absolute_error'.")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.loss = loss
        self.random_state = random_state
        self.init_pred_: float = 0.0
        self.trees_: list[DecisionTreeRegressor] = []
        self.leaf_updates_: list[dict[int, float]] = []

    def _compute_pseudo_residuals(self, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Tính giả phần dư r_i = -dL(y_i, F(x_i)) / dF(x_i)."""
        if self.loss == "squared_error":
            # Chỉ với L(y, F) = 0.5 * (y - F)^2 thì giả phần dư mới trùng phần dư (y - F)
            return y - y_pred
        # Với L(y, F) = |y - F|, giả phần dư là sign(y - F)
        return np.sign(y - y_pred)

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientBoostingRegressorScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X phải có shape (n, d) khác rỗng và y phải có shape (n,).")

        # Bước 0: Khởi tạo hằng số F_0 tối ưu hàm mất mát trên toàn bộ tập huấn luyện
        self.init_pred_ = float(np.mean(y_arr)) if self.loss == "squared_error" else float(np.median(y_arr))
        F = np.full(y_arr.shape[0], self.init_pred_, dtype=np.float64)
        self.trees_ = []
        self.leaf_updates_ = []

        for m in range(self.n_estimators):
            residuals = self._compute_pseudo_residuals(y_arr, F)
            # Cây hồi quy luôn khớp với giả phần dư bằng tiêu chí bình phương sai số
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state + m)
            tree.fit(X_arr, residuals)

            leaf_ids = tree.apply(X_arr)
            updates: dict[int, float] = {}
            for lid in np.unique(leaf_ids):
                mask = leaf_ids == lid
                if self.loss == "squared_error":
                    # Với L2, giá trị tối ưu trong lá chính là trung bình (y - F)
                    updates[int(lid)] = float(np.mean(y_arr[mask] - F[mask]))
                else:
                    # Với L1, giá trị tối ưu trong lá phải là trung vị của (y - F), không phải trung bình sign
                    updates[int(lid)] = float(np.median(y_arr[mask] - F[mask]))

            step = np.array([updates[int(lid)] for lid in leaf_ids], dtype=np.float64)
            F = F + self.learning_rate * step
            self.trees_.append(tree)
            self.leaf_updates_.append(updates)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        F = np.full(X_arr.shape[0], self.init_pred_, dtype=np.float64)
        for tree, updates in zip(self.trees_, self.leaf_updates_):
            leaf_ids = tree.apply(X_arr)
            step = np.array([updates[int(lid)] for lid in leaf_ids], dtype=np.float64)
            F = F + self.learning_rate * step
        return F


# === SNIPPET: gb_classifier_scratch | Gradient Boosting phân loại nhị phân (Log-Loss) ===
def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    pos_mask = z_arr >= 0.0
    out = np.empty_like(z_arr, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z_arr[pos_mask]))
    exp_z = np.exp(z_arr[~pos_mask])
    out[~pos_mask] = exp_z / (1.0 + exp_z)
    return out


class GradientBoostingBinaryScratch:
    """Gradient Boosting phân loại nhị phân tối ưu Binary Cross-Entropy trong không gian log-odds."""

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int = 2,
        random_state: int = SEED,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators phải >= 1.")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate phải > 0.")
        if max_depth < 1:
            raise ValueError("max_depth phải >= 1.")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.init_log_odds_: float = 0.0
        self.trees_: list[DecisionTreeRegressor] = []
        self.leaf_updates_: list[dict[int, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientBoostingBinaryScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X phải có shape (n, d) khác rỗng và y phải có shape (n,).")
        if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
            raise ValueError("Nhãn y của GradientBoostingBinaryScratch phải thuộc {0, 1}.")
        p_mean = float(np.clip(np.mean(y_arr), 1e-6, 1.0 - 1e-6))
        # Khởi tạo bằng log-odds của tỷ lệ lớp dương
        self.init_log_odds_ = float(np.log(p_mean / (1.0 - p_mean)))
        F = np.full(y_arr.shape[0], self.init_log_odds_, dtype=np.float64)

        self.trees_ = []
        self.leaf_updates_ = []
        for m in range(self.n_estimators):
            probs = _sigmoid(F)
            # Giả phần dư của log-loss là y - p, không phải y - F
            pseudo_residuals = y_arr - probs

            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state + m)
            tree.fit(X_arr, pseudo_residuals)
            leaf_ids = tree.apply(X_arr)

            updates: dict[int, float] = {}
            for lid in np.unique(leaf_ids):
                mask = leaf_ids == lid
                num = float(np.sum(pseudo_residuals[mask]))
                # Bước xấp xỉ Newton-Raphson bậc hai trong từng lá
                den = float(np.sum(probs[mask] * (1.0 - probs[mask])))
                updates[int(lid)] = num / max(den, 1e-12)

            step = np.array([updates[int(lid)] for lid in leaf_ids], dtype=np.float64)
            F = F + self.learning_rate * step
            self.trees_.append(tree)
            self.leaf_updates_.append(updates)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        F = np.full(X_arr.shape[0], self.init_log_odds_, dtype=np.float64)
        for tree, updates in zip(self.trees_, self.leaf_updates_):
            leaf_ids = tree.apply(X_arr)
            step = np.array([updates[int(lid)] for lid in leaf_ids], dtype=np.float64)
            F = F + self.learning_rate * step
        p1 = _sigmoid(F)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# === SNIPPET: gb_sklearn_tuning | Shrinkage, Early Stopping và độ nhạy ngoại lai trong scikit-learn ===
def run_sklearn_experiments(seed: int = SEED) -> dict[str, object]:
    """Khảo sát ảnh hưởng của learning_rate, early stopping và hàm mất mát L1 vs L2."""
    X_reg, y_reg = make_friedman1(n_samples=350, n_features=6, noise=1.2, random_state=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.3, random_state=seed)

    # 1. So sánh learning_rate cao (dễ quá khớp) với learning_rate nhỏ kèm early stopping
    configs = [
        ("lr=0.5, M=150 (no ES)", 0.5, 150, None),
        ("lr=0.1, M=150 (no ES)", 0.1, 150, None),
        ("lr=0.1, M=300 (ES=10)", 0.1, 300, 10),
    ]
    reg_results: list[dict[str, object]] = []
    for label, lr, n_est, n_no_change in configs:
        model = GradientBoostingRegressor(
            learning_rate=lr,
            n_estimators=n_est,
            max_depth=3,
            n_iter_no_change=n_no_change,
            validation_fraction=0.15,
            random_state=seed,
        )
        model.fit(X_tr, y_tr)
        train_rmse = float(np.sqrt(mean_squared_error(y_tr, model.predict(X_tr))))
        test_rmse = float(np.sqrt(mean_squared_error(y_te, model.predict(X_te))))
        reg_results.append({
            "label": label,
            "trees_used": int(model.n_estimators_),
            "train_rmse": round(train_rmse, 4),
            "test_rmse": round(test_rmse, 4),
        })

    # 2. So sánh độ nhạy ngoại lai giữa squared_error (L2) và absolute_error (L1)
    y_tr_outlier = y_tr.copy()
    y_tr_outlier[:8] += 35.0
    gbr_l2 = GradientBoostingRegressor(
        loss="squared_error", n_estimators=100, learning_rate=0.1, max_depth=2, random_state=seed
    ).fit(X_tr, y_tr_outlier)
    gbr_l1 = GradientBoostingRegressor(
        loss="absolute_error", n_estimators=100, learning_rate=0.1, max_depth=2, random_state=seed
    ).fit(X_tr, y_tr_outlier)

    # 3. Kiểm chứng phân loại nhị phân: Scratch vs scikit-learn
    X_cls, y_cls = make_classification(
        n_samples=300, n_features=6, n_informative=4, n_redundant=1, random_state=seed
    )
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        X_cls, y_cls, test_size=0.3, stratify=y_cls, random_state=seed
    )
    clf_scratch = GradientBoostingBinaryScratch(
        n_estimators=40, learning_rate=0.1, max_depth=2, random_state=seed
    ).fit(Xc_tr, yc_tr)
    clf_sk = GradientBoostingClassifier(
        n_estimators=40, learning_rate=0.1, max_depth=2, random_state=seed
    ).fit(Xc_tr, yc_tr)

    return {
        "reg_results": reg_results,
        "outlier_l2_mae": round(float(mean_absolute_error(y_te, gbr_l2.predict(X_te))), 4),
        "outlier_l1_mae": round(float(mean_absolute_error(y_te, gbr_l1.predict(X_te))), 4),
        "cls_scratch_acc": round(float(accuracy_score(yc_te, clf_scratch.predict(Xc_te))), 4),
        "cls_sk_acc": round(float(accuracy_score(yc_te, clf_sk.predict(Xc_te))), 4),
        "cls_scratch_logloss": round(float(log_loss(yc_te, clf_scratch.predict_proba(Xc_te))), 4),
        "cls_sk_logloss": round(float(log_loss(yc_te, clf_sk.predict_proba(Xc_te))), 4),
    }


def main() -> None:
    # 1. Kiểm chứng ví dụ tính bằng tay (4 căn nhà, L2 vs L1)
    X_hand = np.array([[40.0], [60.0], [80.0], [100.0]])
    y_hand = np.array([1.0, 2.0, 4.0, 5.0])

    print("=== 1. Kiểm chứng ví dụ tính bằng tay (Squared Error, lr=0.5, max_depth=1) ===")
    for n_est in (1, 2):
        gb_s = GradientBoostingRegressorScratch(
            n_estimators=n_est, learning_rate=0.5, max_depth=1, loss="squared_error"
        ).fit(X_hand, y_hand)
        gb_sk = GradientBoostingRegressor(
            n_estimators=n_est, learning_rate=0.5, max_depth=1, loss="squared_error", random_state=SEED
        ).fit(X_hand, y_hand)
        p_s = gb_s.predict(X_hand)
        p_sk = gb_sk.predict(X_hand)
        assert np.allclose(p_s, p_sk, atol=1e-6)
        mse = float(mean_squared_error(y_hand, p_s))
        print(f"F_{n_est}(X) = {np.round(p_s, 4).tolist()} | MSE = {mse:.6f} (khớp sklearn)")

    # Minh họa giả phần dư khác phần dư khi đổi sang hàm mất mát L1 và có ngoại lai
    y_outlier = np.array([1.0, 2.0, 4.0, 20.0])
    gb_l2_out = GradientBoostingRegressorScratch(n_estimators=1, learning_rate=0.5, loss="squared_error").fit(
        X_hand, y_outlier
    )
    gb_l1_out = GradientBoostingRegressorScratch(n_estimators=1, learning_rate=0.5, loss="absolute_error").fit(
        X_hand, y_outlier
    )
    r_l2 = y_outlier - gb_l2_out.init_pred_
    r_l1 = np.sign(y_outlier - gb_l1_out.init_pred_)
    print("\n=== 2. So sánh giả phần dư khi có ngoại lai y = [1, 2, 4, 20] ===")
    print(f"L2: F_0 = {gb_l2_out.init_pred_:.2f}, giả phần dư = phần dư (y - F_0) = {np.round(r_l2, 2).tolist()}")
    print(f"L1: F_0 = {gb_l1_out.init_pred_:.2f}, phần dư = {(y_outlier - gb_l1_out.init_pred_).tolist()}, giả phần dư sign = {r_l1.tolist()}")

    # 3. Đối chiếu Scratch vs scikit-learn trên dữ liệu tổng hợp
    report = run_sklearn_experiments(SEED)
    print("\n=== 3. Khảo sát Shrinkage, Early Stopping và Ngoại lai (scikit-learn) ===")
    for row in report["reg_results"]:  # type: ignore[attr-defined]
        print(
            f"{row['label']:<24} | số cây={row['trees_used']:<3} | "
            f"Train RMSE={row['train_rmse']:<6} | Test RMSE={row['test_rmse']}"
        )
    print(f"Test MAE khi tập train có ngoại lai -> L2: {report['outlier_l2_mae']} | L1: {report['outlier_l1_mae']}")
    print(
        f"Phân loại nhị phân (40 cây, lr=0.1) -> Scratch Acc={report['cls_scratch_acc']} "
        f"(LogLoss={report['cls_scratch_logloss']}) | "
        f"Sklearn Acc={report['cls_sk_acc']} (LogLoss={report['cls_sk_logloss']})"
    )


if __name__ == "__main__":
    main()
