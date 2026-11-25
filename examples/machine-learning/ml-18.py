"""ML-18: Cross-validation và Resampling."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneOut,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: scratch_cv | Tự cài đặt KFold, StratifiedKFold và LOOCV Hat-Matrix ===
def kfold_split_indices(
    n_samples: int,
    n_splits: int = 5,
    shuffle: bool = False,
    random_state: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chia chỉ số 0..n-1 thành K fold rời nhau có kích thước cân bằng nhất."""
    if n_splits < 2 or n_splits > n_samples:
        raise ValueError("n_splits phải nằm trong đoạn [2, n_samples].")

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        indices = rng.permutation(indices)

    # Các fold đầu nhận thêm 1 phần tử nếu n_samples không chia hết cho n_splits (khớp sklearn)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=np.int64)
    fold_sizes[: n_samples % n_splits] += 1

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    current = 0
    for fold_size in fold_sizes:
        val_idx = indices[current : current + fold_size]
        train_idx = np.concatenate([indices[:current], indices[current + fold_size :]])
        splits.append((train_idx, val_idx))
        current += int(fold_size)
    return splits


def stratified_kfold_indices(
    y: np.ndarray,
    n_splits: int = 5,
    shuffle: bool = False,
    random_state: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chia K-Fold giữ nguyên tỷ lệ các lớp trong mỗi fold."""
    y_arr = np.asarray(y)
    n_samples = y_arr.shape[0]
    if n_splits < 2 or n_splits > n_samples:
        raise ValueError("n_splits phải nằm trong đoạn [2, n_samples].")

    rng = np.random.default_rng(random_state)
    val_buckets: list[list[int]] = [[] for _ in range(n_splits)]

    # Chia đều từng lớp vào K rổ validation theo vòng tròn (round-robin)
    for cls in np.unique(y_arr):
        cls_idx = np.where(y_arr == cls)[0]
        if shuffle:
            cls_idx = rng.permutation(cls_idx)
        for pos, idx in enumerate(cls_idx):
            val_buckets[pos % n_splits].append(int(idx))

    all_idx = np.arange(n_samples)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_idx = np.array(sorted(val_buckets[k]), dtype=np.int64)
        mask = np.ones(n_samples, dtype=bool)
        mask[val_idx] = False
        train_idx = all_idx[mask]
        splits.append((train_idx, val_idx))
    return splits


def loocv_ols_hat_shortcut(X: np.ndarray, y: np.ndarray) -> float:
    """Tính nhanh LOOCV MSE cho Hồi quy tuyến tính qua đường chéo ma trận mũ H dùng phân rã QR."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    X_aug = np.column_stack([np.ones(X_arr.shape[0], dtype=np.float64), X_arr])
    # Phân rã QR rút gọn X_aug = Q @ R giúp tránh nghịch đảo X_aug.T @ X_aug (ổn định số học hơn)
    q_mat, _ = np.linalg.qr(X_aug, mode="reduced")
    hat_diag = np.sum(q_mat**2, axis=1)
    y_hat = q_mat @ (q_mat.T @ y_arr)
    loo_errors = (y_arr - y_hat) / (1.0 - hat_diag)
    return float(np.mean(loo_errors**2))


# === SNIPPET: cv_variants | So sánh StratifiedKFold, GroupKFold và TimeSeriesSplit ===
def run_cv_variants_experiment(seed: int = SEED) -> dict[str, object]:
    """Minh họa tác hại khi chọn sai chiến lược tách fold cho nhóm và chuỗi thời gian."""
    rng = np.random.default_rng(seed)

    # 1. Dữ liệu mất cân bằng (10% lớp dương): KFold thường vs StratifiedKFold
    n_imb = 200
    y_imb = np.zeros(n_imb, dtype=np.int64)
    # Đặt lớp dương tập trung ở nửa sau để thấy rõ rủi ro khi không stratify
    y_imb[-20:] = 1
    kf_plain = KFold(n_splits=5, shuffle=False)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    plain_pos_counts = [int(y_imb[va].sum()) for _, va in kf_plain.split(np.zeros((n_imb, 1)))]
    strat_pos_counts = [int(y_imb[va].sum()) for _, va in skf.split(np.zeros((n_imb, 1)), y_imb)]

    # 2. Dữ liệu phân nhóm theo bệnh nhân (25 bệnh nhân, mỗi bệnh nhân 8 lần đo)
    # Các lần đo của cùng một bệnh nhân chia sẻ dấu hiệu đặc trưng riêng (group signature).
    n_groups = 25
    n_per_group = 8
    groups = np.repeat(np.arange(n_groups), n_per_group)
    patient_signal = rng.normal(0.0, 2.0, size=(n_groups, 4))
    X_grp = patient_signal[groups] + rng.normal(0.0, 0.25, size=(n_groups * n_per_group, 4))
    # Nhãn của bệnh nhân được gán ngẫu nhiên (không phụ thuộc đặc trưng tổng quát liên bệnh nhân)
    patient_labels = rng.integers(0, 2, size=n_groups)
    y_grp = patient_labels[groups]

    rf_grp = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=seed)
    acc_grp_naive_kfold = float(
        cross_val_score(rf_grp, X_grp, y_grp, cv=KFold(n_splits=5, shuffle=True, random_state=seed)).mean()
    )
    acc_grp_groupkfold = float(
        cross_val_score(rf_grp, X_grp, y_grp, groups=groups, cv=GroupKFold(n_splits=5)).mean()
    )

    # 3. Dữ liệu chuỗi thời gian có xu hướng và tự tương quan
    n_ts = 180
    t = np.arange(n_ts, dtype=np.float64)
    y_ts = 0.08 * t + 2.5 * np.sin(t / 10.0) + rng.normal(0.0, 0.6, size=n_ts)
    X_ts = np.column_stack([t, np.sin(t / 10.0)])

    knn_ts = KNeighborsRegressor(n_neighbors=3)
    kf_ts_scores = cross_val_score(
        knn_ts,
        X_ts,
        y_ts,
        cv=KFold(n_splits=5, shuffle=True, random_state=seed),
        scoring="neg_root_mean_squared_error",
    )
    tscv_scores = cross_val_score(
        knn_ts,
        X_ts,
        y_ts,
        cv=TimeSeriesSplit(n_splits=5),
        scoring="neg_root_mean_squared_error",
    )

    return {
        "plain_pos_counts": plain_pos_counts,
        "strat_pos_counts": strat_pos_counts,
        "acc_grp_naive_kfold": round(acc_grp_naive_kfold, 4),
        "acc_grp_groupkfold": round(acc_grp_groupkfold, 4),
        "rmse_ts_naive_kfold": round(float(-kf_ts_scores.mean()), 4),
        "rmse_ts_timeseriessplit": round(float(-tscv_scores.mean()), 4),
    }


# === SNIPPET: leakage_and_bootstrap | Data Leakage trong CV và Bootstrap Resampling ===
def run_leakage_in_cv_experiment(seed: int = SEED) -> dict[str, float]:
    """Định lượng độ chính xác ảo khi chọn đặc trưng bên ngoài vòng lặp CV."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = 160, 500
    # X và y hoàn toàn độc lập: mô hình trung thực chỉ nên đạt quanh 50%
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    y_noise = rng.integers(0, 2, size=n_samples)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    clf_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )

    # Cách SAI: chọn top-15 đặc trưng trên toàn bộ X_noise trước khi chạy CV
    X_leaky = SelectKBest(score_func=f_classif, k=15).fit_transform(X_noise, y_noise)
    acc_leaky_cv = float(cross_val_score(clf_pipe, X_leaky, y_noise, cv=cv).mean())

    # Cách ĐÚNG: đưa SelectKBest vào trong Pipeline để chỉ fit trên 4 fold huấn luyện
    clean_pipe = Pipeline(
        steps=[
            ("select", SelectKBest(score_func=f_classif, k=15)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    acc_clean_cv = float(cross_val_score(clean_pipe, X_noise, y_noise, cv=cv).mean())

    return {
        "acc_leaky_cv": round(acc_leaky_cv, 4),
        "acc_clean_cv": round(acc_clean_cv, 4),
    }


def bootstrap_confidence_interval(
    values: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = SEED,
) -> dict[str, object]:
    """Ước lượng sai số chuẩn Bootstrap, khoảng tin cậy 95% và tỷ lệ OOB thực nghiệm."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_boot, dtype=np.float64)
    oob_ratios = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = float(np.mean(arr[idx]))
        # Đếm tỷ lệ phần tử gốc không xuất hiện lần nào trong mẫu bootstrap thứ b
        in_bag = np.zeros(n, dtype=bool)
        in_bag[idx] = True
        oob_ratios[b] = float(np.mean(~in_bag))

    se_boot = float(np.std(boot_means, ddof=1))
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "point_mean": round(float(np.mean(arr)), 4),
        "se_boot": round(se_boot, 4),
        "ci_95": [round(float(ci_low), 4), round(float(ci_high), 4)],
        "mean_oob_ratio": round(float(np.mean(oob_ratios)), 4),
        "theoretical_oob": round(float((1.0 - 1.0 / n) ** n), 4),
    }


def main() -> None:
    # 1. Đối chiếu ví dụ tính bằng tay 3-Fold CV (6 mẫu)
    X_hand = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]], dtype=np.float64)
    y_hand = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 6.0], dtype=np.float64)

    print("=== 1. Đối chiếu ví dụ tính bằng tay: 3-Fold CV trên 6 mẫu ===")
    scratch_splits = kfold_split_indices(len(y_hand), n_splits=3, shuffle=False)
    sk_splits = list(KFold(n_splits=3, shuffle=False).split(X_hand))

    fold_mses: list[float] = []
    for k, ((tr_s, va_s), (tr_sk, va_sk)) in enumerate(zip(scratch_splits, sk_splits), start=1):
        assert np.array_equal(tr_s, tr_sk) and np.array_equal(va_s, va_sk)
        reg = LinearRegression().fit(X_hand[tr_s], y_hand[tr_s])
        preds = reg.predict(X_hand[va_s])
        mse = float(mean_squared_error(y_hand[va_s], preds))
        fold_mses.append(mse)
        print(
            f"Fold {k}: val_idx={va_s.tolist()} | w={reg.coef_[0]:.2f}, b={reg.intercept_:.2f} "
            f"| pred={np.round(preds, 4).tolist()} | MSE={mse:.4f}"
        )

    cv_mse = float(np.mean(fold_mses))
    cv_se = float(np.std(fold_mses, ddof=1) / np.sqrt(len(fold_mses)))
    print(f"CV_(3) MSE = {cv_mse:.4f} | SE_CV = {cv_se:.4f}")

    # Đối chiếu LOOCV brute-force với công thức Hat-Matrix
    loo_mses: list[float] = []
    for tr_idx, va_idx in LeaveOneOut().split(X_hand):
        m = LinearRegression().fit(X_hand[tr_idx], y_hand[tr_idx])
        loo_mses.append(float((y_hand[va_idx[0]] - m.predict(X_hand[va_idx])[0]) ** 2))
    loo_brute = float(np.mean(loo_mses))
    loo_hat = loocv_ols_hat_shortcut(X_hand, y_hand)
    assert abs(loo_brute - loo_hat) < 1e-12
    print(f"LOOCV Brute-Force MSE = {loo_brute:.6f} | Hat-Matrix Shortcut MSE = {loo_hat:.6f}")

    # Kiểm chứng StratifiedKFoldScratch giữ cân bằng nhãn
    y_cls_check = np.array([0] * 12 + [1] * 3)
    skf_scratch = stratified_kfold_indices(y_cls_check, n_splits=3, shuffle=True, random_state=SEED)
    skf_counts = [int(y_cls_check[va].sum()) for _, va in skf_scratch]
    print(f"StratifiedKFoldScratch (12 âm, 3 dương, K=3): số mẫu dương mỗi fold = {skf_counts}")

    # 2. Thực nghiệm các biến thể CV
    print("\n=== 2. So sánh các chiến lược tách Fold (Stratified, Group, TimeSeries) ===")
    cv_rep = run_cv_variants_experiment(SEED)
    print(f"Lớp dương mỗi fold (KFold thường):     {cv_rep['plain_pos_counts']}")
    print(f"Lớp dương mỗi fold (StratifiedKFold):  {cv_rep['strat_pos_counts']}")
    print(
        f"Dữ liệu phân nhóm bệnh nhân -> KFold thường Acc = {cv_rep['acc_grp_naive_kfold']} "
        f"| GroupKFold Acc = {cv_rep['acc_grp_groupkfold']}"
    )
    print(
        f"Chuỗi thời gian -> KFold thường RMSE = {cv_rep['rmse_ts_naive_kfold']} "
        f"| TimeSeriesSplit RMSE = {cv_rep['rmse_ts_timeseriessplit']}"
    )

    # 3. Thực nghiệm Data Leakage trong CV
    print("\n=== 3. Bẫy Data Leakage khi chọn đặc trưng ngoài CV (dữ liệu nhiễu thuần) ===")
    leak_rep = run_leakage_in_cv_experiment(SEED)
    print(
        f"Chọn đặc trưng trước CV (Rò rỉ) Acc = {leak_rep['acc_leaky_cv']} "
        f"| Chọn trong Pipeline (Sạch) Acc = {leak_rep['acc_clean_cv']}"
    )

    # 4. Ví dụ Bootstrap tính tay (3 mẫu, n=4) và Bootstrap n=500 kiểm chứng tỷ lệ OOB ~ 0.3679
    print("\n=== 4. Bootstrap Resampling và tỷ lệ Out-of-Bag (OOB) ===")
    z_hand = np.array([10.0, 12.0, 14.0, 16.0])
    hand_indices = [
        [0, 0, 2, 3],
        [1, 2, 2, 3],
        [0, 1, 1, 2],
    ]
    hand_means = [float(np.mean(z_hand[idx])) for idx in hand_indices]
    hand_se = float(np.std(hand_means, ddof=1))
    print(f"Bootstrap 3 mẫu tính tay -> means={hand_means}, mean*={np.mean(hand_means):.4f}, SE_3={hand_se:.4f}")

    rng = np.random.default_rng(SEED)
    scores_sample = rng.normal(loc=0.82, scale=0.05, size=500)
    boot_rep = bootstrap_confidence_interval(scores_sample, n_boot=1000, seed=SEED)
    print(
        f"Bootstrap (n=500, B=1000): mean={boot_rep['point_mean']}, SE={boot_rep['se_boot']}, "
        f"95% CI={boot_rep['ci_95']}, OOB thực nghiệm={boot_rep['mean_oob_ratio']} "
        f"(lý thuyết={boot_rep['theoretical_oob']}, e^-1={np.exp(-1):.4f})"
    )

    # Vẽ biểu đồ tóm tắt (không gọi plt.show())
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    labels = ["Group Leaky\n(KFold)", "Group Clean\n(GroupKFold)", "Select Leaky\n(Outside CV)", "Select Clean\n(Pipeline CV)"]
    vals = [
        float(cv_rep["acc_grp_naive_kfold"]),
        float(cv_rep["acc_grp_groupkfold"]),
        leak_rep["acc_leaky_cv"],
        leak_rep["acc_clean_cv"],
    ]
    ax.bar(labels, vals, color=["#dc2626", "#16a34a", "#dc2626", "#16a34a"])
    ax.axhline(0.5, color="#64748b", linestyle="--", linewidth=1.2, label="Ngưỡng đoán ngẫu nhiên (0.5)")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Độ chính xác ảo do rò rỉ dữ liệu so với đánh giá CV sạch")
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
