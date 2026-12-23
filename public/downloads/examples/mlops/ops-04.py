"""OPS-04: Model Monitoring, Data Drift (PSI, KS-test) và Batch Inference."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "sensor_telemetry.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/sensor_telemetry.csv"
SENSOR_COLS = ["temp_c", "vibration_mm", "pressure_bar", "current_a"]


# === SNIPPET: psi_calculation | Tính Population Stability Index (PSI) từ ngưỡng phân vị Reference ===
def calculate_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Tính PSI đo độ dịch chuyển phân phối giữa dữ liệu chuẩn (Reference) và lô mới (Current)."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi


def psi_by_bin(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Số dòng của lô mới trong từng ô phân vị của Reference và phần PSI mỗi ô góp vào (cùng eps như trên)."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.clip(np.histogram(ref, bins=edges)[0] / len(ref), 1e-6, None)
    cur_counts = np.histogram(cur, bins=edges)[0]
    cur_pct = np.clip(cur_counts / len(cur), 1e-6, None)
    return cur_counts, (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)


def classify_psi(psi_val: float) -> str:
    """Phân loại mức cảnh báo chuẩn ngành cho PSI."""
    if psi_val < 0.10:
        return "OK"
    if psi_val < 0.25:
        return "WARN"
    return "DRIFT"


# === SNIPPET: psi_noise | PSI khi không có drift: trộn hai lô rồi chia lại đúng cỡ cũ ===
def expected_psi_noise(n_ref: int, n_cur: int, n_bins: int = 10) -> float:
    """Xấp xỉ PSI trung bình chỉ do nhiễu lấy mẫu: (B - 1) * (1/n_ref + 1/n_cur)."""
    return (n_bins - 1) * (1.0 / n_ref + 1.0 / n_cur)


def psi_noise_baseline(ref_vals: np.ndarray, cur_vals: np.ndarray, n_perm: int = 500, seed: int = SEED) -> np.ndarray:
    """Trộn hai lô rồi chia lại 300/150 nhiều lần. Hai nửa đến từ cùng một phân phối, nên PSI đo được chỉ là nhiễu."""
    rng = np.random.default_rng(seed)
    pooled = np.concatenate([np.asarray(ref_vals, dtype=np.float64), np.asarray(cur_vals, dtype=np.float64)])
    n_ref = len(ref_vals)
    out = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = rng.permutation(pooled)
        out[i] = calculate_psi(shuffled[:n_ref], shuffled[n_ref:], n_bins=10)
    return out


def psi_noise_table(ref_df: pd.DataFrame, batch_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """PSI của lô so với trung vị và mức 95% của PSI do nhiễu, từng cột."""
    rows = []
    for col in feature_cols:
        ref_vals, cur_vals = ref_df[col].to_numpy(), batch_df[col].to_numpy()
        noise = psi_noise_baseline(ref_vals, cur_vals)
        rows.append(
            {
                "feature": col,
                "psi_batch": round(calculate_psi(ref_vals, cur_vals), 4),
                "noise_median": round(float(np.median(noise)), 4),
                "noise_p95": round(float(np.quantile(noise, 0.95)), 4),
                "noise_warn": f"{np.mean(noise >= 0.10):.0%}",
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: ks_drift_report | Giám sát Data Drift từng đặc trưng bằng PSI và kiểm định KS-test ===
def compute_drift_report(
    ref_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Tính đồng bộ PSI, thống kê KS, p-value và độ lệch trung bình cho từng cột cảm biến."""
    rows = []
    for col in feature_cols:
        ref_vals = ref_df[col].to_numpy(dtype=np.float64)
        cur_vals = batch_df[col].to_numpy(dtype=np.float64)
        psi_val = calculate_psi(ref_vals, cur_vals, n_bins=10)
        ks_res = ks_2samp(ref_vals, cur_vals)
        rows.append(
            {
                "feature": col,
                "ref_mean": round(float(np.mean(ref_vals)), 3),
                "batch_mean": round(float(np.mean(cur_vals)), 3),
                "psi": round(psi_val, 4),
                "psi_status": classify_psi(psi_val),
                "ks_stat": round(float(ks_res.statistic), 4),
                "ks_pvalue": round(float(ks_res.pvalue), 6),
                "drift_alert": (psi_val >= 0.25) and (ks_res.pvalue < 0.05),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: batch_inference_and_retrain | Pipeline Batch Inference, Prediction Drift và quyết định tái huấn luyện ===
def run_batch_monitoring_cycle(
    model: Pipeline,
    ref_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    batch_name: str,
) -> dict[str, object]:
    """Chạy batch inference, đo Prediction Drift và đánh giá điều kiện kích hoạt Retrain."""
    missing = [c for c in SENSOR_COLS if c not in batch_df.columns]
    if missing:
        raise ValueError(f"Batch {batch_name} thiếu cột {missing}")

    ref_probs = model.predict_proba(ref_df[SENSOR_COLS])[:, 1]
    batch_probs = model.predict_proba(batch_df[SENSOR_COLS])[:, 1]

    feat_report = compute_drift_report(ref_df, batch_df, SENSOR_COLS)
    pred_psi = round(calculate_psi(ref_probs, batch_probs, n_bins=10), 4)
    n_drifted = int(feat_report["drift_alert"].sum())
    alert_rate = float(np.mean(batch_probs >= 0.5))
    ref_alert_rate = float(np.mean(ref_probs >= 0.5))

    if n_drifted >= 2 or pred_psi >= 0.25:
        decision = "TRIGGER_RETRAIN"
    elif n_drifted == 1 or pred_psi >= 0.10:
        decision = "INVESTIGATE"
    else:
        decision = "HEALTHY"

    return {
        "batch_name": batch_name,
        "n_rows": len(batch_df),
        "ref_alert_rate": round(ref_alert_rate, 4),
        "batch_alert_rate": round(alert_rate, 4),
        "pred_psi": pred_psi,
        "drifted_features": n_drifted,
        "decision": decision,
        "feature_report": feat_report,
    }


def alert_check(model: Pipeline, batch_df: pd.DataFrame) -> str:
    """Đếm cảnh báo của mô hình so với nhãn thật của lô (chỉ biết được ở đây vì drift là mô phỏng)."""
    alerts = model.predict_proba(batch_df[SENSOR_COLS])[:, 1] >= 0.5
    truth = batch_df["is_anomaly"].to_numpy() == 1
    return f"{int(alerts.sum())} cảnh báo, {int(truth.sum())} bất thường thật, bắt được {int((alerts & truth).sum())}"


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    src = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(src).sort_values("timestamp_idx").reset_index(drop=True)

    # Chia Reference (300 mẫu đầu), Batch 1 bình thường (150 mẫu giữa) và Batch 2 mô phỏng trôi cảm biến (150 mẫu cuối)
    ref_df = df.iloc[:300].copy().reset_index(drop=True)
    batch_normal = df.iloc[300:450].copy().reset_index(drop=True)
    batch_drifted = df.iloc[450:600].copy().reset_index(drop=True)
    batch_drifted["temp_c"] = batch_drifted["temp_c"] + 4.2
    batch_drifted["vibration_mm"] = batch_drifted["vibration_mm"] * 1.28
    batch_drifted["current_a"] = batch_drifted["current_a"] + 1.1

    model = Pipeline(
        [
            ("sc", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=SEED)),
        ]
    )
    model.fit(ref_df[SENSOR_COLS], ref_df["is_anomaly"])

    norm_probs = model.predict_proba(batch_normal[SENSOR_COLS])[:, 1]
    print("=== 1. HIỆU NĂNG MÔ HÌNH TRÊN BATCH 1 (CHƯA DRIFT) ===")
    print(
        f"Reference rows: {len(ref_df)} (anomaly={ref_df['is_anomaly'].mean():.2%}) | "
        f"Batch 1 ROC-AUC={roc_auc_score(batch_normal['is_anomaly'], norm_probs):.4f} | "
        f"PR-AUC={average_precision_score(batch_normal['is_anomaly'], norm_probs):.4f}"
    )

    rep_normal = run_batch_monitoring_cycle(model, ref_df, batch_normal, "Batch_1_Normal")
    rep_drift = run_batch_monitoring_cycle(model, ref_df, batch_drifted, "Batch_2_Drifted")

    print("\n=== 2. BÁO CÁO GIÁM SÁT BATCH 1 (BÌNH THƯỜNG) ===")
    print(rep_normal["feature_report"].to_string(index=False))
    print(
        f"Summary Batch 1 -> pred_psi={rep_normal['pred_psi']} | alert_rate={rep_normal['batch_alert_rate']} | "
        f"decision={rep_normal['decision']}"
    )
    print(f"Batch 1: {alert_check(model, batch_normal)}")

    print("\n=== 3. BÁO CÁO GIÁM SÁT BATCH 2 (CẢM BIẾN TRÔI DỮ LIỆU) ===")
    print(rep_drift["feature_report"].to_string(index=False))
    print(
        f"Summary Batch 2 -> pred_psi={rep_drift['pred_psi']} | alert_rate={rep_drift['batch_alert_rate']} | "
        f"drifted_features={rep_drift['drifted_features']} | decision={rep_drift['decision']}"
    )
    print(f"Batch 2 (nhãn giữ nguyên, chỉ đầu vào bị dời): {alert_check(model, batch_drifted)}")
    counts, parts = psi_by_bin(ref_df["temp_c"].to_numpy(), batch_drifted["temp_c"].to_numpy())
    print(f"temp_c Batch 2, số dòng mỗi ô phân vị: {counts.tolist()}")
    print(f"Ô 1 (trống) góp {parts[0]:.4f}, ô 10 góp {parts[-1]:.4f}, tổng {parts.sum():.4f}")

    print("\n=== 4. PSI KHI KHÔNG CÓ DRIFT (TRỘN RỒI CHIA LẠI 300/150, 500 LẦN) ===")
    print(f"Xấp xỉ (B-1)(1/n+1/m) = 9 x (1/300 + 1/150) = {expected_psi_noise(len(ref_df), len(batch_normal)):.4f}")
    print(psi_noise_table(ref_df, batch_normal, SENSOR_COLS).to_string(index=False))


if __name__ == "__main__":
    main()
