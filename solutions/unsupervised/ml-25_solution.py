"""Lời giải tham khảo ML-25 (Dạng A, B, C, E): Anomaly Detection với IsolationForest và LOF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
SENSOR_COLS = ["temp_c", "vibration_mm", "pressure_bar", "current_a"]


def analyze_anomaly_code() -> dict[str, object]:
    return {
        "score_sign_convention": "score_samples trả giá trị càng âm càng bất thường nên phải lấy -score_samples(X).",
        "lof_novelty_flag": True,
        "requires_scaler_for_lof": True,
        "why_drop_timestamp": "timestamp_idx chỉ là chỉ số thứ tự bản ghi, đưa vào mô hình sẽ làm sai lệch khoảng cách cảm biến.",
    }


def _split_telemetry(df: pd.DataFrame):
    X = df[SENSOR_COLS].to_numpy(dtype=np.float64)
    y = df["is_anomaly"].astype(int).to_numpy()
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def run_lof_k20_telemetry(df: pd.DataFrame) -> dict[str, float]:
    X_train, X_val, X_test, y_train, y_val, y_test = _split_telemetry(df)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lof", LocalOutlierFactor(n_neighbors=20, novelty=True, contamination="auto")),
        ]
    ).fit(X_train[y_train == 0])
    return {
        "val_pr_auc": round(float(average_precision_score(y_val, -pipe.score_samples(X_val))), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, -pipe.score_samples(X_test))), 4),
    }


def fixed_telemetry_detectors(df: pd.DataFrame) -> dict[str, float]:
    X_train, _, X_test, y_train, _, y_test = _split_telemetry(df)
    X_tr_clean = X_train[y_train == 0]

    iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED).fit(X_tr_clean)
    lof_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lof", LocalOutlierFactor(n_neighbors=20, novelty=True, contamination="auto")),
        ]
    ).fit(X_tr_clean)

    return {
        "if_test_pr_auc": round(float(average_precision_score(y_test, -iforest.score_samples(X_test))), 4),
        "lof_test_pr_auc": round(float(average_precision_score(y_test, -lof_pipe.score_samples(X_test))), 4),
    }


def improve_iforest_threshold(df: pd.DataFrame) -> dict[str, float]:
    X_train, X_val, X_test, y_train, y_val, y_test = _split_telemetry(df)
    iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED).fit(X_train[y_train == 0])

    val_scores = -iforest.score_samples(X_val)
    test_scores = -iforest.score_samples(X_test)
    default_f1 = float(f1_score(y_test, (iforest.predict(X_test) == -1).astype(int), zero_division=0))

    best_f1, best_tau = -1.0, float(val_scores[0])
    for tau in np.quantile(val_scores, np.linspace(0.75, 0.99, 97)):
        s = float(f1_score(y_val, (val_scores >= tau).astype(int), zero_division=0))
        if s > best_f1:
            best_f1, best_tau = s, float(tau)

    tuned_f1 = float(f1_score(y_test, (test_scores >= best_tau).astype(int), zero_division=0))
    return {
        "default_f1": round(default_f1, 4),
        "tuned_f1": round(tuned_f1, 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_scores)), 4),
    }


if __name__ == "__main__":
    df_tel = pd.read_csv(ROOT / "datasets" / "sensor_telemetry.csv")
    print("EX1:", analyze_anomaly_code())
    print("EX2:", run_lof_k20_telemetry(df_tel))
    print("EX3:", fixed_telemetry_detectors(df_tel))
    print("EX4:", improve_iforest_threshold(df_tel))
