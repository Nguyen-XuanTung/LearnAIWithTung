"""Lời giải tham khảo OPS-04 (Dạng A-F): Tính PSI, KS-test phát hiện Data Drift và Retrain Gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]


def compute_psi_from_ref(reference: np.ndarray | list[float], current: np.ndarray | list[float], n_bins: int = 10) -> float:
    """Dạng B/D: Tính Population Stability Index (PSI) dùng biên phân vị từ reference và làm mịn 1e-6."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("Mảng reference và current không được rỗng.")
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_cnt, _ = np.histogram(ref, bins=edges)
    cur_cnt, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_cnt / float(len(ref)), 1e-6, None)
    cur_pct = np.clip(cur_cnt / float(len(cur)), 1e-6, None)
    return round(float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), 4)


def detect_sensor_drift_batch(df_sensor: pd.DataFrame, temp_shift: float = 4.2) -> dict[str, object]:
    """Dạng D/E: Kiểm định KS-test và PSI trên sensor_telemetry.csv giữa Reference (0..300) và lô bị trôi."""
    work = df_sensor.sort_values("timestamp_idx").reset_index(drop=True)
    ref = work.iloc[:300]
    batch = work.iloc[450:600].copy()
    batch["temp_c"] = batch["temp_c"] + temp_shift

    psi_temp = compute_psi_from_ref(ref["temp_c"].to_numpy(), batch["temp_c"].to_numpy())
    ks_res = ks_2samp(ref["temp_c"].to_numpy(), batch["temp_c"].to_numpy())
    psi_press = compute_psi_from_ref(ref["pressure_bar"].to_numpy(), batch["pressure_bar"].to_numpy())
    return {
        "temp_psi": psi_temp,
        "temp_ks_stat": round(float(ks_res.statistic), 4),
        "temp_ks_pval": round(float(ks_res.pvalue), 6),
        "temp_alert": bool(psi_temp >= 0.25 and ks_res.pvalue < 0.05),
        "pressure_psi": psi_press,
    }


def evaluate_retrain_policy(drifted_features: int, pred_psi: float) -> str:
    """Dạng A: Áp dụng luật ra quyết định HEALTHY / INVESTIGATE / TRIGGER_RETRAIN."""
    if drifted_features >= 2 or pred_psi >= 0.25:
        return "TRIGGER_RETRAIN"
    if drifted_features == 1 or pred_psi >= 0.10:
        return "INVESTIGATE"
    return "HEALTHY"


if __name__ == "__main__":
    df_s = pd.read_csv(ROOT / "datasets" / "sensor_telemetry.csv")
    print("EX1_psi:", compute_psi_from_ref([10.0, 12.0, 14.0, 16.0, 18.0, 20.0], [18.0, 20.0, 22.0, 24.0, 26.0, 28.0], n_bins=3))
    print("EX2_drift:", detect_sensor_drift_batch(df_s, temp_shift=4.2))
    print("EX3_policy:", [evaluate_retrain_policy(0, 0.05), evaluate_retrain_policy(1, 0.12), evaluate_retrain_policy(3, 0.62)])
