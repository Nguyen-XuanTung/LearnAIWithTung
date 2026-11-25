"""ML-17: Đánh giá mô hình và chọn ngưỡng quyết định (Model Evaluation)."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: scratch_metrics | Tự cài đặt Confusion Matrix, ROC-AUC, PR-AUC và chỉ số hồi quy ===
def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Tính TP, FP, TN, FN cho bài toán phân loại nhị phân nhãn {0, 1}."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return tp, fp, tn, fn


def classification_metrics_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Tính các chỉ số phân loại tại một ngưỡng xác suất threshold cho trước."""
    y_pred = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(np.int64)
    tp, fp, tn, fn = confusion_counts(y_true, y_pred)
    total = tp + fp + tn + fn
    acc = (tp + tn) / total
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "fpr": float(fpr),
        "f1": float(f1),
    }


def roc_auc_pairwise(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tính ROC-AUC theo định nghĩa xác suất xếp hạng trên mọi cặp (dương, âm)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    pos_scores = yp[yt == 1]
    neg_scores = yp[yt == 0]
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        raise ValueError("Cần có ít nhất một mẫu dương và một mẫu âm để tính ROC-AUC.")

    # So sánh từng cặp (pos, neg): thắng = 1.0, hòa = 0.5, thua = 0.0
    diff = pos_scores[:, None] - neg_scores[None, :]
    concordant = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(concordant / (len(pos_scores) * len(neg_scores)))


def average_precision_scratch(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tính Average Precision (AP) theo công thức tích phân bậc thang của scikit-learn."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        raise ValueError("Cần ít nhất một mẫu dương để tính Average Precision.")

    # Sắp xếp giảm dần theo xác suất dự đoán và gộp các điểm đồng hạng tại từng ngưỡng duy nhất
    order = np.argsort(-yp, kind="mergesort")
    yp_sorted = yp[order]
    y_sorted = yt[order]
    distinct_idx = np.r_[np.where(np.diff(yp_sorted) != 0.0)[0], len(y_sorted) - 1]
    tp_cum = np.cumsum(y_sorted)[distinct_idx]
    ranks = distinct_idx + 1
    precisions = tp_cum / ranks
    recalls = tp_cum / n_pos

    # Cộng (R_k - R_{k-1}) * P_k tại mỗi ngưỡng duy nhất
    recall_prev = np.concatenate(([0.0], recalls[:-1]))
    delta_recall = recalls - recall_prev
    return float(np.sum(delta_recall * precisions))


def regression_metrics_scratch(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính MAE, MSE, RMSE và hệ số xác định R^2 cho bài toán hồi quy."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": float(r2)}


def verify_hand_worked_examples() -> None:
    """Đối chiếu ví dụ tính bằng tay (6 mẫu phân loại và 4 mẫu hồi quy) với scikit-learn."""
    y_hand = np.array([1, 0, 1, 0, 0, 0])
    p_hand = np.array([0.90, 0.70, 0.60, 0.40, 0.30, 0.10])

    print("=== Đối chiếu ví dụ phân loại tính bằng tay (n=6, P=2, N=4) ===")
    for tau in (0.5, 0.8):
        m = classification_metrics_at_threshold(y_hand, p_hand, threshold=tau)
        y_pred_tau = (p_hand >= tau).astype(np.int64)
        tn_sk, fp_sk, fn_sk, tp_sk = confusion_matrix(y_hand, y_pred_tau).ravel()
        if (int(m["tp"]), int(m["fp"]), int(m["tn"]), int(m["fn"])) != (int(tp_sk), int(fp_sk), int(tn_sk), int(fn_sk)):
            raise AssertionError("Confusion matrix tự cài đặt không khớp scikit-learn.")
        print(
            f"tau={tau:.1f} -> TP={int(m['tp'])}, FP={int(m['fp'])}, TN={int(m['tn'])}, FN={int(m['fn'])} | "
            f"Acc={m['accuracy']:.6f}, Prec={m['precision']:.6f}, Rec={m['recall']:.6f}, "
            f"FPR={m['fpr']:.6f}, F1={m['f1']:.6f}"
        )

    auc_mine = roc_auc_pairwise(y_hand, p_hand)
    auc_sk = float(roc_auc_score(y_hand, p_hand))
    ap_mine = average_precision_scratch(y_hand, p_hand)
    ap_sk = float(average_precision_score(y_hand, p_hand))
    brier = float(brier_score_loss(y_hand, p_hand))
    logloss = float(log_loss(y_hand, p_hand))

    if not np.isclose(auc_mine, auc_sk) or not np.isclose(ap_mine, ap_sk):
        raise AssertionError("ROC-AUC hoặc Average Precision tự cài đặt không khớp scikit-learn.")

    print(f"ROC-AUC: scratch={auc_mine:.6f}, sklearn={auc_sk:.6f}")
    print(f"PR-AUC (AP): scratch={ap_mine:.6f}, sklearn={ap_sk:.6f}")
    print(f"Brier Score={brier:.6f}, Log-Loss={logloss:.6f}")

    # Kiểm chứng thêm phần hồi quy trên 4 mẫu nhỏ để liên kết ml-03
    y_reg = np.array([3.0, 5.0, 7.0, 9.0])
    y_pred_good = np.array([3.2, 4.8, 7.4, 8.6])
    y_pred_bad = np.array([8.0, 8.0, 4.0, 4.0])  # Dự đoán ngược xu hướng -> R^2 âm
    reg_good = regression_metrics_scratch(y_reg, y_pred_good)
    reg_bad = regression_metrics_scratch(y_reg, y_pred_bad)
    if not np.isclose(reg_good["r2"], r2_score(y_reg, y_pred_good)):
        raise AssertionError("R^2 tự cài đặt không khớp scikit-learn.")
    if not np.isclose(reg_good["mae"], mean_absolute_error(y_reg, y_pred_good)):
        raise AssertionError("MAE tự cài đặt không khớp scikit-learn.")
    if not np.isclose(reg_good["mse"], mean_squared_error(y_reg, y_pred_good)):
        raise AssertionError("MSE tự cài đặt không khớp scikit-learn.")

    print("\n=== Đối chiếu chỉ số hồi quy (n=4) ===")
    print(
        f"Mô hình tốt -> MAE={reg_good['mae']:.4f}, MSE={reg_good['mse']:.4f}, "
        f"RMSE={reg_good['rmse']:.4f}, R2={reg_good['r2']:.4f}"
    )
    print(
        f"Mô hình tệ  -> MAE={reg_bad['mae']:.4f}, MSE={reg_bad['mse']:.4f}, "
        f"RMSE={reg_bad['rmse']:.4f}, R2={reg_bad['r2']:.4f} (âm vì tệ hơn trung bình)"
    )


# === SNIPPET: imbalanced_roc_vs_pr | So sánh ROC-AUC và PR-AUC trên dữ liệu mất cân bằng lớp ===
def prepare_imbalanced_splits() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Tạo dữ liệu mất cân bằng (~4% lớp dương) và chia train/val/test phân tầng 60/20/20."""
    X, y = make_classification(
        n_samples=1500,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        weights=[0.96, 0.04],
        flip_y=0.01,
        class_sep=1.0,
        random_state=SEED,
    )
    # Tách tập test trước (20%) và giữ cố định không chạm tới trong lúc chọn ngưỡng
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    # Tách 25% của 80% còn lại -> 20% tổng dữ liệu làm tập validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def compare_models_on_imbalanced_data(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, Pipeline | DummyClassifier], dict[str, np.ndarray]]:
    """Huấn luyện 3 mô hình và so sánh Accuracy, ROC-AUC, PR-AUC trên tập validation."""
    models: dict[str, Pipeline | DummyClassifier] = {
        "Dummy (đa số)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=SEED
        ),
    }

    val_probs: dict[str, np.ndarray] = {}
    pos_rate = float(np.mean(y_val))
    print(f"\n=== Đánh giá trên tập Validation mất cân bằng (n={len(y_val)}, tỷ lệ dương={pos_rate:.4f}) ===")
    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        val_probs[name] = probs
        preds_05 = (probs >= 0.5).astype(np.int64)
        acc = accuracy_score(y_val, preds_05)
        f1 = f1_score(y_val, preds_05, zero_division=0)
        roc_auc = roc_auc_score(y_val, probs)
        pr_auc = average_precision_score(y_val, probs)
        brier = brier_score_loss(y_val, probs)
        print(
            f"{name:20s} | Acc@0.5={acc:.4f} | F1@0.5={f1:.4f} | "
            f"ROC-AUC={roc_auc:.4f} | PR-AUC(AP)={pr_auc:.4f} | Brier={brier:.4f}"
        )

    return models, val_probs


# === SNIPPET: threshold_tuning | Chọn ngưỡng tối ưu trên validation và kiểm chứng một lần trên test ===
def tune_thresholds_and_evaluate_test(
    model: RandomForestClassifier,
    val_probs: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fp_cost: float = 1.0,
    fn_cost: float = 10.0,
) -> None:
    """Quét ngưỡng trên validation theo F1, Youden J và chi phí sai lầm, rồi đánh giá trên test."""
    candidates = np.round(np.linspace(0.05, 0.95, 37), 4)

    best_f1_tau = 0.5
    best_f1_val = -1.0
    best_cost_tau = 0.5
    min_cost_val = float("inf")

    for tau in candidates:
        m = classification_metrics_at_threshold(y_val, val_probs, threshold=float(tau))
        if m["f1"] > best_f1_val:
            best_f1_val = m["f1"]
            best_f1_tau = float(tau)
        cost = fp_cost * m["fp"] + fn_cost * m["fn"]
        if cost < min_cost_val:
            min_cost_val = cost
            best_cost_tau = float(tau)

    # Tính thêm ngưỡng tối ưu theo chỉ số Youden J = TPR - FPR trên đường cong ROC của validation
    fprs, tprs, roc_thresholds = roc_curve(y_val, val_probs)
    j_scores = tprs - fprs
    best_j_idx = int(np.argmax(j_scores))
    best_j_tau = float(roc_thresholds[best_j_idx])

    bayes_tau = fp_cost / (fp_cost + fn_cost)
    print("\n=== Kết quả tìm ngưỡng trên Validation (Random Forest) ===")
    print(f"Ngưỡng tối đa F1: tau* = {best_f1_tau:.4f} (Val F1 = {best_f1_val:.4f})")
    print(f"Ngưỡng tối đa Youden J: tau* = {best_j_tau:.4f} (Val J = {j_scores[best_j_idx]:.4f})")
    print(
        f"Ngưỡng tối thiểu chi phí (FP={fp_cost:.0f}, FN={fn_cost:.0f}): "
        f"tau* = {best_cost_tau:.4f} (Val Cost = {min_cost_val:.1f}, Bayes lý thuyết = {bayes_tau:.4f})"
    )

    # Đánh giá duy nhất một lần trên tập test giữ riêng
    test_probs = model.predict_proba(X_test)[:, 1]
    print(f"\n=== Đánh giá cuối cùng trên tập Test (n={len(y_test)}, dương={int(np.sum(y_test))}) ===")
    for label, tau in [
        ("Mặc định 0.50", 0.50),
        ("Tối ưu F1 (Val)", best_f1_tau),
        ("Tối ưu Youden J", best_j_tau),
        ("Tối ưu Chi phí", best_cost_tau),
    ]:
        m_test = classification_metrics_at_threshold(y_test, test_probs, threshold=tau)
        test_cost = fp_cost * m_test["fp"] + fn_cost * m_test["fn"]
        print(
            f"{label:18s} (tau={tau:.4f}) -> "
            f"TP={int(m_test['tp'])}, FP={int(m_test['fp'])}, FN={int(m_test['fn'])} | "
            f"Prec={m_test['precision']:.4f}, Rec={m_test['recall']:.4f}, "
            f"F1={m_test['f1']:.4f}, Cost={test_cost:.1f}"
        )


def main() -> None:
    verify_hand_worked_examples()
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_imbalanced_splits()
    models, val_probs = compare_models_on_imbalanced_data(X_train, X_val, y_train, y_val)
    rf_model = models["Random Forest"]
    if not isinstance(rf_model, RandomForestClassifier):
        raise TypeError("Mô hình kỳ vọng là RandomForestClassifier.")
    tune_thresholds_and_evaluate_test(
        rf_model,
        val_probs["Random Forest"],
        y_val,
        X_test,
        y_test,
        fp_cost=1.0,
        fn_cost=10.0,
    )


if __name__ == "__main__":
    main()
