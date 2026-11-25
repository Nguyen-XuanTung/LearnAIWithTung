"""ML-20: Phân loại dữ liệu mất cân bằng (SMOTE trong fold, Class Weight, PR-AUC và tối ưu ngưỡng)."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: smote_scratch | Cài đặt SMOTE bằng NumPy và NearestNeighbors ===
def smote_resample(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_neighbors: int = 5,
    sampling_ratio: float = 1.0,
    random_state: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh mẫu tổng hợp SMOTE cho lớp thiểu số chỉ trên tập huấn luyện.

    Lưu ý quan trọng: Hàm này chỉ được gọi trên dữ liệu huấn luyện bên trong
    từng fold của Cross-Validation, tuyệt đối không gọi trước khi chia fold.
    """
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X_train phải có shape (n, d) và y_train phải có shape (n,).")
    if not (0.0 < sampling_ratio <= 1.0):
        raise ValueError("sampling_ratio phải nằm trong (0, 1].")

    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Hàm smote_resample minh họa bài toán phân loại nhị phân (2 lớp).")

    min_idx = int(np.argmin(counts))
    max_idx = int(np.argmax(counts))
    min_class = classes[min_idx]
    n_min = int(counts[min_idx])
    n_max = int(counts[max_idx])

    target_min = int(round(n_max * sampling_ratio))
    n_synthetic = target_min - n_min
    if n_synthetic <= 0 or n_min < 2:
        return X_arr.copy(), y_arr.copy()

    X_min = X_arr[y_arr == min_class]
    # Trừ chính điểm đang xét nên chỉ lấy tối đa n_min - 1 láng giềng
    k = min(k_neighbors, n_min - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(X_min)
    # Bỏ cột 0 vì cột 0 là khoảng cách tới chính điểm gốc (bằng 0)
    neighbor_indices = nn.kneighbors(X_min, return_distance=False)[:, 1:]

    rng = np.random.default_rng(random_state)
    base_indices = rng.integers(0, n_min, size=n_synthetic)
    picked_neighbors = rng.integers(0, k, size=n_synthetic)
    lambdas = rng.random(size=(n_synthetic, 1))

    x_base = X_min[base_indices]
    x_nn = X_min[neighbor_indices[base_indices, picked_neighbors]]
    # Nội suy tuyến tính dọc đoạn thẳng nối x_base và một láng giềng cùng lớp thiểu số
    X_syn = x_base + lambdas * (x_nn - x_base)
    y_syn = np.full(n_synthetic, min_class, dtype=y_arr.dtype)

    X_res = np.vstack([X_arr, X_syn])
    y_res = np.concatenate([y_arr, y_syn])
    return X_res, y_res


def verify_hand_worked_example() -> None:
    """Kiểm chứng ví dụ tính tay về nội suy SMOTE và tính PR-AUC / F1."""
    print("=== 1. KIỂM CHỨNG VÍ DỤ TÍNH BẰNG TAY ===")
    # Ví dụ A: Nội suy SMOTE 2D với 3 mẫu thiểu số A, B, C
    X_min = np.array([[1.0, 2.0], [2.0, 4.0], [4.0, 3.0]])
    nn = NearestNeighbors(n_neighbors=3, metric="euclidean").fit(X_min)
    dists, idxs = nn.kneighbors(X_min)
    # Láng giềng gần nhất của A=(1, 2) là B=(2, 4) với khoảng cách sqrt(5)
    a_nn_idx = int(idxs[0, 1])
    a_nn_dist = float(dists[0, 1])
    lam = 0.4
    x_syn = X_min[0] + lam * (X_min[a_nn_idx] - X_min[0])
    print(
        f"SMOTE 2D: A={X_min[0].tolist()}, NN={X_min[a_nn_idx].tolist()}, "
        f"dist={a_nn_dist:.4f}, lambda={lam} -> x_syn={np.round(x_syn, 4).tolist()}"
    )

    # Ví dụ B: PR-AUC (Average Precision) và F1 theo ngưỡng trên 6 mẫu validation
    y_val_hand = np.array([1, 0, 1, 0, 0, 0])
    p_val_hand = np.array([0.90, 0.70, 0.60, 0.40, 0.20, 0.10])
    ap_hand = float(average_precision_score(y_val_hand, p_val_hand))
    roc_hand = float(roc_auc_score(y_val_hand, p_val_hand))
    f1_at_050 = float(f1_score(y_val_hand, (p_val_hand >= 0.50).astype(int)))
    f1_at_080 = float(f1_score(y_val_hand, (p_val_hand >= 0.80).astype(int)))
    print(
        f"Hand metrics (6 mẫu, 2 dương): PR-AUC={ap_hand:.4f}, ROC-AUC={roc_hand:.4f}, "
        f"F1(tau=0.50)={f1_at_050:.4f}, F1(tau=0.80)={f1_at_080:.4f}"
    )


# === SNIPPET: leakage_vs_proper_cv | So sánh rò rỉ dữ liệu SMOTE trước CV với SMOTE trong từng fold ===
def compare_leakage_vs_proper_cv(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
) -> None:
    """Chứng minh sai lệch nghiêm trọng khi SMOTE trước khi chia CV so với SMOTE trong từng fold."""
    print("\n=== 2. RÒ RỈ DỮ LIỆU: SMOTE TRƯỚC CV SO VỚI SMOTE TRONG FOLD ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # Cách SAI: Chuẩn hóa và SMOTE trên toàn bộ X_dev trước khi chia 5 fold
    scaler_leak = StandardScaler()
    X_dev_scaled_leak = scaler_leak.fit_transform(X_dev)
    X_leak, y_leak = smote_resample(X_dev_scaled_leak, y_dev, k_neighbors=5, sampling_ratio=1.0, random_state=seed)

    oof_leak = np.zeros(len(y_leak), dtype=np.float64)
    for train_idx, val_idx in skf.split(X_leak, y_leak):
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=100, random_state=seed)
        clf.fit(X_leak[train_idx], y_leak[train_idx])
        oof_leak[val_idx] = clf.predict_proba(X_leak[val_idx])[:, 1]

    cv_pr_leak = float(average_precision_score(y_leak, oof_leak))
    cv_f1_leak = float(f1_score(y_leak, (oof_leak >= 0.5).astype(int)))

    # Đánh giá mô hình fit trên dữ liệu đã SMOTE trên toàn bộ X_dev khi đối chiếu với tập Test sạch thật sự,
    # nhằm vạch trần mức độ thổi phồng giả tạo của CV PR-AUC khi SMOTE trước khi chia fold
    clf_leak_full = HistGradientBoostingClassifier(max_depth=4, max_iter=100, random_state=seed).fit(X_leak, y_leak)
    test_prob_from_smote = clf_leak_full.predict_proba(scaler_leak.transform(X_test))[:, 1]
    test_pr_from_smote = float(average_precision_score(y_test, test_prob_from_smote))
    test_f1_from_smote = float(f1_score(y_test, (test_prob_from_smote >= 0.5).astype(int)))

    # Cách ĐÚNG: StandardScaler + SMOTE nằm hoàn toàn bên trong từng fold huấn luyện
    oof_proper = np.zeros(len(y_dev), dtype=np.float64)
    for fold_id, (train_idx, val_idx) in enumerate(skf.split(X_dev, y_dev)):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_dev[train_idx])
        X_va_s = scaler.transform(X_dev[val_idx])

        X_tr_res, y_tr_res = smote_resample(
            X_tr_s,
            y_dev[train_idx],
            k_neighbors=5,
            sampling_ratio=1.0,
            random_state=seed + fold_id,
        )
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=100, random_state=seed)
        clf.fit(X_tr_res, y_tr_res)
        oof_proper[val_idx] = clf.predict_proba(X_va_s)[:, 1]

    cv_pr_proper = float(average_precision_score(y_dev, oof_proper))
    cv_f1_proper = float(f1_score(y_dev, (oof_proper >= 0.5).astype(int)))

    print(f"[SAI - SMOTE trước CV]   CV PR-AUC={cv_pr_leak:.4f}, CV F1={cv_f1_leak:.4f} (ảo tưởng quá lạc quan!)")
    print(f"[ĐÚNG - SMOTE trong fold] CV PR-AUC={cv_pr_proper:.4f}, CV F1={cv_f1_proper:.4f}")
    print(f"[Thực tế trên Test sạch]  Test PR-AUC={test_pr_from_smote:.4f}, Test F1(tau=0.5)={test_f1_from_smote:.4f}")


# === SNIPPET: strategies_and_threshold | Tối ưu ngưỡng dựa trên OOF PR-Curve và đánh giá Test ===
def tune_threshold_on_oof(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 1.0) -> tuple[float, float]:
    """Tìm ngưỡng tối đa hóa F-beta trên xác suất out-of-fold (không chạm tập Test)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0
    p = precisions[:-1]
    r = recalls[:-1]
    denom = (beta**2) * p + r
    num = (1.0 + beta**2) * p * r
    f_scores = np.divide(num, denom, out=np.zeros_like(denom), where=denom > 0.0)
    best_idx = int(np.argmax(f_scores))
    return float(thresholds[best_idx]), float(f_scores[best_idx])


def compare_strategies_and_threshold(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
) -> None:
    """So sánh Baseline, Class Weight, SMOTE trong fold và tối ưu ngưỡng trên tập Test."""
    print("\n=== 3. SO SÁNH CHIẾN LƯỢC XỬ LÝ MẤT CÂN BẰNG VÀ TỐI ƯU NGƯỠNG ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    oof_base = np.zeros(len(y_dev), dtype=np.float64)
    oof_cw = np.zeros(len(y_dev), dtype=np.float64)
    oof_smote = np.zeros(len(y_dev), dtype=np.float64)
    oof_hgb = np.zeros(len(y_dev), dtype=np.float64)

    for fold_id, (train_idx, val_idx) in enumerate(skf.split(X_dev, y_dev)):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_dev[train_idx])
        X_va_s = scaler.transform(X_dev[val_idx])
        y_tr = y_dev[train_idx]

        # 1. Baseline LogisticRegression không xử lý mất cân bằng
        clf_base = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_s, y_tr)
        oof_base[val_idx] = clf_base.predict_proba(X_va_s)[:, 1]

        # 2. Cost-sensitive learning với class_weight='balanced'
        clf_cw = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed).fit(X_tr_s, y_tr)
        oof_cw[val_idx] = clf_cw.predict_proba(X_va_s)[:, 1]

        # 3. SMOTE với sampling_ratio=0.5 chỉ trong fold huấn luyện
        X_tr_res, y_tr_res = smote_resample(
            X_tr_s, y_tr, k_neighbors=5, sampling_ratio=0.5, random_state=seed + fold_id
        )
        clf_sm = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_res, y_tr_res)
        oof_smote[val_idx] = clf_sm.predict_proba(X_va_s)[:, 1]

        # 4. HistGradientBoostingClassifier với class_weight='balanced' (mô hình phi tuyến)
        clf_hgb = HistGradientBoostingClassifier(
            max_depth=4, max_iter=100, class_weight="balanced", random_state=seed
        ).fit(X_tr_s, y_tr)
        oof_hgb[val_idx] = clf_hgb.predict_proba(X_va_s)[:, 1]

    strategies = [
        ("LogReg Baseline", oof_base),
        ("LogReg class_weight='balanced'", oof_cw),
        ("LogReg + SMOTE (ratio=0.5)", oof_smote),
        ("HistGB + class_weight", oof_hgb),
    ]
    for name, oof_prob in strategies:
        ap = float(average_precision_score(y_dev, oof_prob))
        roc = float(roc_auc_score(y_dev, oof_prob))
        f1_def = float(f1_score(y_dev, (oof_prob >= 0.5).astype(int)))
        tau_f1, best_f1 = tune_threshold_on_oof(y_dev, oof_prob, beta=1.0)
        tau_f2, best_f2 = tune_threshold_on_oof(y_dev, oof_prob, beta=2.0)
        print(
            f"{name:<30} | OOF ROC-AUC={roc:.4f} | OOF PR-AUC={ap:.4f} | "
            f"F1@0.5={f1_def:.4f} | Best F1={best_f1:.4f} (tau={tau_f1:.3f}) | Best F2={best_f2:.4f} (tau={tau_f2:.3f})"
        )

    # Đánh giá cuối cùng trên tập Test sạch với ngưỡng học từ OOF (không chạm vào Test khi chọn ngưỡng)
    scaler_final = StandardScaler()
    X_dev_s = scaler_final.fit_transform(X_dev)
    X_test_s = scaler_final.transform(X_test)

    tau_base_f1, _ = tune_threshold_on_oof(y_dev, oof_base, beta=1.0)
    clf_base_final = LogisticRegression(max_iter=1000, random_state=seed).fit(X_dev_s, y_dev)
    p_test_base = clf_base_final.predict_proba(X_test_s)[:, 1]

    tau_hgb_f1, _ = tune_threshold_on_oof(y_dev, oof_hgb, beta=1.0)
    tau_hgb_f2, _ = tune_threshold_on_oof(y_dev, oof_hgb, beta=2.0)
    clf_hgb_final = HistGradientBoostingClassifier(
        max_depth=4, max_iter=100, class_weight="balanced", random_state=seed
    ).fit(X_dev_s, y_dev)
    p_test_hgb = clf_hgb_final.predict_proba(X_test_s)[:, 1]

    X_dev_sm, y_dev_sm = smote_resample(X_dev_s, y_dev, k_neighbors=5, sampling_ratio=0.5, random_state=seed)
    tau_sm_f1, _ = tune_threshold_on_oof(y_dev, oof_smote, beta=1.0)
    clf_sm_final = LogisticRegression(max_iter=1000, random_state=seed).fit(X_dev_sm, y_dev_sm)
    p_test_sm = clf_sm_final.predict_proba(X_test_s)[:, 1]

    print("\n--- Đánh giá cuối cùng trên tập Test chưa từng chạm vào ---")
    for label, probs, tau in [
        ("LogReg Baseline (tau=0.500)", p_test_base, 0.50),
        (f"LogReg Baseline + OOF tau* ({tau_base_f1:.3f})", p_test_base, tau_base_f1),
        (f"LogReg + SMOTE + OOF tau* ({tau_sm_f1:.3f})", p_test_sm, tau_sm_f1),
        ("HistGB balanced (tau=0.500)", p_test_hgb, 0.50),
        (f"HistGB balanced + tau_F1* ({tau_hgb_f1:.3f})", p_test_hgb, tau_hgb_f1),
        (f"HistGB balanced + tau_F2* ({tau_hgb_f2:.3f})", p_test_hgb, tau_hgb_f2),
    ]:
        preds = (probs >= tau).astype(int)
        cm = confusion_matrix(y_test, preds)
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        f2 = float(fbeta_score(y_test, preds, beta=2.0, zero_division=0))
        pr_auc = float(average_precision_score(y_test, probs))
        print(
            f"{label:<40} | PR-AUC={pr_auc:.4f} | P={prec:.4f} | R={rec:.4f} | "
            f"F1={f1:.4f} | F2={f2:.4f} | CM={cm.ravel().tolist()}"
        )


def main() -> None:
    verify_hand_worked_example()

    X, y = make_classification(
        n_samples=1600,
        n_features=12,
        n_informative=5,
        n_redundant=2,
        n_clusters_per_class=2,
        weights=[0.95, 0.05],
        flip_y=0.002,
        class_sep=1.2,
        random_state=SEED,
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    pos_rate = float(np.mean(y)) * 100.0
    print(f"\nDataset: shape={X.shape}, dương tính={int(np.sum(y))}/{len(y)} ({pos_rate:.2f}%)")
    print(f"Dev={X_dev.shape}, Test={X_test.shape}, Test dương tính={int(np.sum(y_test))}")

    compare_leakage_vs_proper_cv(X_dev, y_dev, X_test, y_test, seed=SEED)
    compare_strategies_and_threshold(X_dev, y_dev, X_test, y_test, seed=SEED)


if __name__ == "__main__":
    main()
