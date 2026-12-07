"""Lời giải tham khảo PAP-02 (Dạng A-F): Thẩm định Ablation Study, Baseline công bằng và Limitations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def audit_ablation_components(ablation_rows: list[dict[str, float | str]]) -> list[dict[str, object]]:
    """Dạng A/D: Phân tích bảng Ablation (so sánh điểm khi bỏ từng thành phần với Full)."""
    full_auc = float(ablation_rows[0]["auc"])
    out = []
    for row in ablation_rows[1:]:
        delta_when_removed = float(row["auc"]) - full_auc
        decision = "PRUNE_UNNEEDED" if delta_when_removed >= 0.0 else "KEEP_HELPFUL"
        out.append({"variant": row["name"], "delta_when_removed": round(delta_when_removed, 4), "decision": decision})
    return out


def fair_baseline_tuning_check(df_churn: pd.DataFrame) -> dict[str, float]:
    """Dạng E/F: So sánh Weak_Baseline(C=0.002) với Fair_Tuned_Baseline(C=0.5) trên 5-fold CV."""
    X = df_churn.drop(columns=["churn"])
    y = df_churn["churn"].to_numpy(dtype=np.int64)
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    res = {}
    for label, c_val in [("weak_c0002", 0.002), ("fair_c05", 0.5)]:
        fold_aucs = []
        for tr, va in skf.split(X, y):
            prep = ColumnTransformer(
                [
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
                ]
            )
            pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=SEED))]).fit(X.iloc[tr], y[tr])
            fold_aucs.append(float(roc_auc_score(y[va], pipe.predict_proba(X.iloc[va])[:, 1])))
        res[label] = round(float(np.mean(fold_aucs)), 4)
    res["gap_closed"] = round(res["fair_c05"] - res["weak_c0002"], 4)
    return res


def compute_subgroup_limitations(y_true: list[int], y_prob: list[float], groups: list[str]) -> dict[str, dict[str, float]]:
    """Dạng D: Tính ROC-AUC và LogLoss riêng theo từng phân khúc để phát hiện Limitations."""
    df = pd.DataFrame({"y": y_true, "p": y_prob, "g": groups})
    out = {}
    for g_name, sub in df.groupby("g"):
        out[str(g_name)] = {
            "n": len(sub),
            "auc": round(float(roc_auc_score(sub["y"], sub["p"])), 4),
            "logloss": round(float(log_loss(sub["y"], np.clip(sub["p"], 1e-6, 1.0 - 1e-6))), 4),
        }
    return out


if __name__ == "__main__":
    df_c = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    sample_abl = [
        {"name": "Full_Proposed", "auc": 0.8365},
        {"name": "w/o_Domain_Ratios", "auc": 0.8389},
        {"name": "w/o_OOF_TE", "auc": 0.8383},
        {"name": "w/o_Key_Attention", "auc": 0.8120},
    ]
    print("EX1_ablation:", audit_ablation_components(sample_abl))
    print("EX2_fair_base:", fair_baseline_tuning_check(df_c))
    print(
        "EX3_subgroups:",
        compute_subgroup_limitations(
            [1, 0, 1, 0, 1, 0, 0, 0],
            [0.8, 0.3, 0.6, 0.4, 0.9, 0.2, 0.1, 0.3],
            ["A", "A", "A", "A", "B", "B", "B", "B"],
        ),
    )
