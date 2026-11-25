"""ML-19: Tìm kiếm siêu tham số với GridSearchCV, RandomizedSearchCV và Optuna."""

from __future__ import annotations

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import optuna
from scipy.stats import loguniform
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42


# === SNIPPET: hand_worked_check | Kiểm chứng ví dụ tính bằng tay (Log-uniform, CV và TPE) ===
def verify_hand_worked_example() -> dict[str, object]:
    """Kiểm chứng bằng NumPy các phép tính tay trong bài giảng."""
    # 1. Xác suất Random Search rơi vào vùng tối ưu chiếm 20% miền tìm kiếm với B = 9 lần thử
    budget = 9
    hit_prob = 1.0 - (1.0 - 0.2) ** budget

    # 2. Lấy mẫu log-uniform C trong [1e-2, 1e2] từ u trong [-2, 2]
    u_samples = np.array([-0.5, 0.0, 1.5], dtype=np.float64)
    c_log_uniform = np.power(10.0, u_samples)
    linear_prob_small_decade = (1.0 - 0.01) / (100.0 - 0.01)

    # 3. Điểm ROC-AUC 3-fold CV của 3 cấu hình ứng viên (chỉ tính trên D_train)
    cv_scores = {
        "theta_1": np.array([0.78, 0.81, 0.79], dtype=np.float64),
        "theta_2": np.array([0.88, 0.90, 0.89], dtype=np.float64),
        "theta_3": np.array([0.82, 0.80, 0.81], dtype=np.float64),
    }
    summary = {
        name: (round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=1)), 4))
        for name, vals in cv_scores.items()
    }

    # 4. Tỷ số mật độ TPE l(x) / g(x) giữa ứng viên vùng tốt và ứng viên vùng kém
    tpe_ratio_good = 0.60 / 0.10
    tpe_ratio_poor = 0.15 / 0.45

    return {
        "hit_prob_b9": round(hit_prob, 4),
        "c_log_uniform": np.round(c_log_uniform, 4).tolist(),
        "linear_prob_small_decade": round(linear_prob_small_decade, 4),
        "cv_summary": summary,
        "tpe_ratios": (round(tpe_ratio_good, 4), round(tpe_ratio_poor, 4)),
    }


# === SNIPPET: grid_vs_random_vs_optuna | So sánh GridSearchCV, RandomizedSearchCV và Optuna trên Validation Folds ===
def run_tuning_comparison(seed: int = SEED) -> dict[str, object]:
    """Chạy GridSearchCV, RandomizedSearchCV và Optuna trên 5-fold CV của tập train."""
    X, y = make_classification(
        n_samples=600,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        weights=[0.7, 0.3],
        class_sep=0.85,
        flip_y=0.05,
        random_state=seed,
    )

    # Tách tập Test cố định ngay từ đầu; tuyệt đối không dùng X_test trong quá trình tìm siêu tham số
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    # Đưa StandardScaler vào Pipeline để fit bộ chuẩn hóa riêng trong từng fold huấn luyện
    base_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(random_state=seed)),
    ])

    # 0. Mô hình cơ sở với siêu tham số mặc định (không tuning)
    baseline_cv = float(np.mean(cross_val_score(base_pipe, X_train, y_train, cv=cv, scoring="roc_auc")))
    base_pipe.fit(X_train, y_train)
    baseline_test = float(roc_auc_score(y_test, base_pipe.decision_function(X_test)))

    # 1. GridSearchCV: 3 * 3 * 2 * 2 = 36 cấu hình cố định trên lưới
    t0 = time.perf_counter()
    param_grid = {
        "clf__C": [0.05, 1.0, 20.0],
        "clf__gamma": [0.001, 0.05, 1.0],
        "clf__class_weight": [None, "balanced"],
        "clf__kernel": ["rbf", "poly"],
    }
    grid_search = GridSearchCV(
        estimator=base_pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )
    grid_search.fit(X_train, y_train)
    grid_time = time.perf_counter() - t0
    grid_test_auc = float(roc_auc_score(y_test, grid_search.decision_function(X_test)))

    # 2. RandomizedSearchCV: cùng ngân sách 36 cấu hình nhưng lấy mẫu liên tục theo phân phối log-uniform
    t0 = time.perf_counter()
    param_dist = {
        "clf__C": loguniform(1e-2, 2e2),
        "clf__gamma": loguniform(5e-4, 2.0),
        "clf__class_weight": [None, "balanced"],
        "clf__kernel": ["rbf", "poly"],
    }
    random_search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_dist,
        n_iter=36,
        cv=cv,
        scoring="roc_auc",
        random_state=seed,
        n_jobs=1,
    )
    random_search.fit(X_train, y_train)
    rand_time = time.perf_counter() - t0
    rand_test_auc = float(roc_auc_score(y_test, random_search.decision_function(X_test)))

    # 3. Optuna (TPE): cùng ngân sách 36 trials, 10 trial đầu thăm dò rồi 26 trial sau khai thác theo TPE
    t0 = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        c_val = trial.suggest_float("C", 1e-2, 2e2, log=True)
        gamma_val = trial.suggest_float("gamma", 5e-4, 2.0, log=True)
        cw_val = trial.suggest_categorical("class_weight", [None, "balanced"])
        kernel_val = trial.suggest_categorical("kernel", ["rbf", "poly"])
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel=kernel_val, C=c_val, gamma=gamma_val, class_weight=cw_val, random_state=seed)),
        ])
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=10)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=36)
    optuna_time = time.perf_counter() - t0

    # Refit cấu hình tốt nhất của Optuna trên toàn bộ X_train rồi mới đánh giá đúng 1 lần trên X_test
    bp = study.best_params
    best_optuna_model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            SVC(
                kernel=bp["kernel"],
                C=bp["C"],
                gamma=bp["gamma"],
                class_weight=bp["class_weight"],
                random_state=seed,
            ),
        ),
    ])
    best_optuna_model.fit(X_train, y_train)
    optuna_test_auc = float(roc_auc_score(y_test, best_optuna_model.decision_function(X_test)))

    return {
        "shapes": (X_train.shape, X_test.shape),
        "baseline": {"cv_auc": round(baseline_cv, 4), "test_auc": round(baseline_test, 4)},
        "grid": {
            "cv_auc": round(float(grid_search.best_score_), 4),
            "test_auc": round(grid_test_auc, 4),
            "best_params": grid_search.best_params_,
            "time": round(grid_time, 2),
        },
        "random": {
            "cv_auc": round(float(random_search.best_score_), 4),
            "test_auc": round(rand_test_auc, 4),
            "best_params": {
                k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                for k, v in random_search.best_params_.items()
            },
            "time": round(rand_time, 2),
        },
        "optuna": {
            "cv_auc": round(float(study.best_value), 4),
            "test_auc": round(optuna_test_auc, 4),
            "best_params": {
                k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                for k, v in bp.items()
            },
            "time": round(optuna_time, 2),
        },
        "data": (X_train, X_test, y_train, y_test),
    }


# === SNIPPET: nested_cv_check | Nested Cross-Validation đánh giá khách quan quy trình tuning ===
def run_nested_cv_check(X_train: np.ndarray, y_train: np.ndarray, seed: int = SEED) -> dict[str, float]:
    """Dùng Nested CV hoàn toàn trên X_train để ước lượng hiệu năng kỳ vọng của quy trình tuning."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", random_state=seed)),
    ])
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    outer_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 1)

    inner_search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions={
            "clf__C": loguniform(1e-2, 2e2),
            "clf__gamma": loguniform(5e-4, 2.0),
        },
        n_iter=15,
        cv=inner_cv,
        scoring="roc_auc",
        random_state=seed,
        n_jobs=1,
    )
    outer_scores = cross_val_score(inner_search, X_train, y_train, cv=outer_cv, scoring="roc_auc", n_jobs=1)
    return {
        "nested_mean": round(float(np.mean(outer_scores)), 4),
        "nested_std": round(float(np.std(outer_scores, ddof=1)), 4),
    }


def main() -> None:
    hand = verify_hand_worked_example()
    print("=== 1. Kiểm chứng ví dụ tính bằng tay ===")
    print(f"Xác suất Random Search (B=9, vùng p=0.2) trúng tối thiểu 1 điểm: {hand['hit_prob_b9']}")
    print(f"Mẫu log-uniform C = 10^[-0.5, 0.0, 1.5]: {hand['c_log_uniform']}")
    print(f"Xác suất lấy mẫu đều tuyến tính U(0.01, 100) rơi vào [0.01, 1]: {hand['linear_prob_small_decade']}")
    print(f"Tổng hợp 3-fold CV (mean, std): {hand['cv_summary']}")
    print(f"Tỷ số TPE l(x)/g(x) -> vùng tốt: {hand['tpe_ratios'][0]} | vùng kém: {hand['tpe_ratios'][1]}")

    report = run_tuning_comparison(SEED)
    tr_shape, te_shape = report["shapes"]  # type: ignore[misc]
    print("\n=== 2. So sánh trên 5-fold Stratified CV (X_test hoàn toàn tách biệt) ===")
    print(f"Kích thước dữ liệu -> X_train: {tr_shape} | X_test: {te_shape}")
    for key, label in [
        ("baseline", "Default SVC (no tuning)"),
        ("grid", "GridSearchCV (36 trials)"),
        ("random", "RandomizedSearchCV (36 trials)"),
        ("optuna", "Optuna TPE (36 trials)"),
    ]:
        info = report[key]  # type: ignore[index]
        extra = f" | time={info['time']}s | params={info['best_params']}" if "best_params" in info else ""
        print(f"{label:<31} | CV ROC-AUC={info['cv_auc']:<6} | Hold-out Test ROC-AUC={info['test_auc']:<6}{extra}")

    X_train, _, y_train, _ = report["data"]  # type: ignore[misc]
    nested = run_nested_cv_check(X_train, y_train, SEED)
    print("\n=== 3. Nested Cross-Validation (3x3 trên X_train) ===")
    print(f"Nested CV ROC-AUC: {nested['nested_mean']} +/- {nested['nested_std']}")


if __name__ == "__main__":
    main()
