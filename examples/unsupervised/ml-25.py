"""ML-25: Phát hiện bất thường (IsolationForest, LocalOutlierFactor) trên sensor_telemetry.csv."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "sensor_telemetry.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/sensor_telemetry.csv"
SENSOR_COLS = ["temp_c", "vibration_mm", "pressure_bar", "current_a"]


# === SNIPPET: prep | Đọc sensor_telemetry.csv và tách Train/Val/Test phân tầng ===
def load_and_split_telemetry(csv_path: Path = DATA_PATH):
    """Đọc dữ liệu cảm biến 600 mẫu và chia 60/20/20 phân tầng theo is_anomaly."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df[SENSOR_COLS].copy()
    y = df["is_anomaly"].astype(int).to_numpy()

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
    )
    return df, X_train, X_val, X_test, y_train, y_val, y_test


# === SNIPPET: multi_density | Chứng minh LOF vượt IsolationForest khi bất thường nằm sát cụm đặc ===
def compare_local_vs_global_density(seed: int = SEED) -> pd.DataFrame:
    """So sánh IsolationForest và LOF trên dữ liệu 2 cụm khác mật độ kèm bất thường cục bộ."""
    rng = np.random.default_rng(seed)
    c_dense = rng.normal(loc=[0.0, 0.0], scale=0.30, size=(140, 2))
    c_sparse = rng.normal(loc=[6.0, 0.0], scale=1.15, size=(140, 2))
    local_anom = rng.normal(loc=[0.95, 0.95], scale=0.08, size=(8, 2))
    global_anom = rng.uniform(low=[-4.0, -4.0], high=[10.0, 4.0], size=(8, 2))
    # Đẩy global_anom tránh hai cụm bình thường
    global_anom[:, 1] = np.where(global_anom[:, 1] >= 0, 3.6, -3.6)

    X_all = np.vstack([c_dense, c_sparse, local_anom, global_anom])
    y_true = np.array([0] * 280 + [1] * 16)
    X_sc = StandardScaler().fit_transform(X_all)

    iforest = IsolationForest(n_estimators=150, contamination="auto", random_state=seed).fit(X_sc)
    if_scores = -iforest.score_samples(X_sc)

    lof = LocalOutlierFactor(n_neighbors=20, contamination="auto", novelty=False)
    lof.fit_predict(X_sc)
    lof_scores = -lof.negative_outlier_factor_

    rows = []
    for name, scores in [("IsolationForest", if_scores), ("LOF (k=20)", lof_scores)]:
        top20_idx = np.argsort(-scores)[:20]
        local_caught = int(np.sum((top20_idx >= 280) & (top20_idx < 288)))
        rows.append(
            {
                "model": name,
                "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
                "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
                "local_in_top20": f"{local_caught}/8",
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: novelty_vs_outlier | Đánh giá PR-AUC trên sensor_telemetry.csv và bẫy thiếu Scaler ===
def find_best_f1_threshold(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    """Quét ngưỡng trên tập Validation để tối đa hóa F1 thay vì phụ thuộc contamination."""
    quantiles = np.linspace(0.75, 0.99, 97)
    thresholds = np.quantile(val_scores, quantiles)
    best_f1, best_tau = -1.0, float(thresholds[0])
    for tau in thresholds:
        f1 = float(f1_score(y_val, (val_scores >= tau).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    return best_tau


def evaluate_telemetry_detectors(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """So sánh IsolationForest và LOF (có/không Scaler) trên test telemetry (đo PR-AUC)."""
    X_tr_clean = X_train[y_train == 0].to_numpy(dtype=np.float64)
    X_tr_arr = X_train.to_numpy(dtype=np.float64)
    X_val_arr = X_val.to_numpy(dtype=np.float64)
    X_te_arr = X_test.to_numpy(dtype=np.float64)

    models = {
        "IsolationForest (clean train)": IsolationForest(
            n_estimators=200, contamination="auto", random_state=SEED
        ),
        "IsolationForest (mixed train)": IsolationForest(
            n_estimators=200, contamination="auto", random_state=SEED
        ),
        "LOF + StandardScaler (clean)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lof", LocalOutlierFactor(n_neighbors=20, novelty=True, contamination="auto")),
            ]
        ),
        "LOF no Scaler (clean)": LocalOutlierFactor(n_neighbors=20, novelty=True, contamination="auto"),
    }

    rows: list[dict[str, object]] = []
    for name, est in models.items():
        if "mixed" in name:
            est.fit(X_tr_arr)
        else:
            est.fit(X_tr_clean)

        # Đổi dấu -score_samples(X) để điểm lớn hơn nghĩa là bất thường mạnh hơn
        val_scores = -est.score_samples(X_val_arr)
        test_scores = -est.score_samples(X_te_arr)

        default_preds = (est.predict(X_te_arr) == -1).astype(int)
        tau = find_best_f1_threshold(y_val, val_scores)
        preds_te = (test_scores >= tau).astype(int)

        rows.append(
            {
                "detector": name,
                "val_pr_auc": round(float(average_precision_score(y_val, val_scores)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, test_scores)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, test_scores)), 4),
                "f1_auto": round(float(f1_score(y_test, default_preds, zero_division=0)), 4),
                "test_prec": round(float(precision_score(y_test, preds_te, zero_division=0)), 4),
                "test_rec": round(float(recall_score(y_test, preds_te, zero_division=0)), 4),
                "test_f1_tuned": round(float(f1_score(y_test, preds_te, zero_division=0)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: scale_trap | Tác động chí mạng khi LOF thiếu StandardScaler với cảm biến biên độ lớn ===
def demonstrate_lof_scale_trap(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
) -> dict[str, float]:
    """Thêm cột motor_rpm (std ~ 450) vào telemetry để kiểm chứng LOF sụp đổ nếu quên Scaler."""
    rng = np.random.default_rng(seed)
    X_tr_s = X_train.copy()
    X_va_s = X_val.copy()
    X_te_s = X_test.copy()
    X_tr_s["motor_rpm"] = rng.normal(1500.0, 450.0, size=len(X_tr_s))
    X_va_s["motor_rpm"] = rng.normal(1500.0, 450.0, size=len(X_va_s))
    X_te_s["motor_rpm"] = rng.normal(1500.0, 450.0, size=len(X_te_s))

    X_tr_clean = X_tr_s[y_train == 0].to_numpy(dtype=np.float64)
    X_te_arr = X_te_s.to_numpy(dtype=np.float64)

    lof_raw = LocalOutlierFactor(n_neighbors=20, novelty=True, contamination="auto").fit(X_tr_clean)
    lof_pipe = Pipeline(
        [("scaler", StandardScaler()), ("lof", LocalOutlierFactor(n_neighbors=20, novelty=True, contamination="auto"))]
    ).fit(X_tr_clean)

    pr_raw = float(average_precision_score(y_test, -lof_raw.score_samples(X_te_arr)))
    pr_scaled = float(average_precision_score(y_test, -lof_pipe.score_samples(X_te_arr)))
    return {"lof_no_scaler_pr_auc": round(pr_raw, 4), "lof_with_scaler_pr_auc": round(pr_scaled, 4)}


def main() -> None:
    df, X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_telemetry()
    print("=== 1. Khám phá dữ liệu sensor_telemetry.csv ===")
    print(
        f"Kích thước: {df.shape} | Tỷ lệ bất thường: {df['is_anomaly'].mean():.4f} "
        f"({int(df['is_anomaly'].sum())}/{len(df)})"
    )
    print(f"Train={len(X_train)} (clean={(y_train == 0).sum()}), Val={len(X_val)} (anom={y_val.sum()}), Test={len(X_test)} (anom={y_test.sum()})")
    print("Độ lệch chuẩn 4 cảm biến:", X_train.std().round(3).to_dict())

    print("\n=== 2. Đa mật độ: LOF cục bộ vs IsolationForest toàn cục ===")
    dens_df = compare_local_vs_global_density(SEED)
    print(dens_df.to_string(index=False))

    print("\n=== 3. Đánh giá PR-AUC trên Test sensor_telemetry.csv (chống leakage) ===")
    eval_df = evaluate_telemetry_detectors(X_train, X_val, X_test, y_train, y_val, y_test)
    print(eval_df.to_string(index=False))

    print("\n=== 4. Bẫy quên StandardScaler khi thêm cảm biến motor_rpm biên độ lớn ===")
    trap = demonstrate_lof_scale_trap(X_train, X_val, X_test, y_train, y_val, y_test, SEED)
    print(trap)

    # Kiểm chứng khởi tạo biểu đồ không lỗi
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(eval_df["detector"], eval_df["test_pr_auc"], color=["#2563eb", "#60a5fa", "#16a34a", "#dc2626"])
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Test PR-AUC")
    ax.set_title("PR-AUC phát hiện bất thường trên sensor_telemetry.csv")
    plt.close(fig)


if __name__ == "__main__":
    main()
