"""Lời giải bài tập DS-04: Thống kê đủ dùng với SciPy và Data Quality Audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]


def analyze_scipy_snippet() -> dict[str, object]:
    return {
        "uses_welch_t": True,
        "chi2_needs_crosstab": True,
        "p_lt_05_implies_causation": False,
        "drift_test_api": "ks_2samp",
    }


def churn_stats_audit(df: pd.DataFrame) -> dict[str, float]:
    g1 = df.loc[df["churn"] == 1, "monthly_fee"].to_numpy()
    g0 = df.loc[df["churn"] == 0, "monthly_fee"].to_numpy()
    t_res = stats.ttest_ind(g1, g0, equal_var=False)
    ct = pd.crosstab(df["contract_type"], df["churn"])
    c2_res = stats.chi2_contingency(ct)
    n_total = int(ct.to_numpy().sum())
    cramers_v = float(np.sqrt(c2_res.statistic / (n_total * (min(ct.shape) - 1))))
    return {
        "t_stat": round(float(t_res.statistic), 4),
        "t_pvalue": round(float(t_res.pvalue), 6),
        "chi2_stat": round(float(c2_res.statistic), 4),
        "cramers_v": round(cramers_v, 4),
    }


def compare_correlations_and_ks(df: pd.DataFrame) -> dict[str, object]:
    out: dict[str, object] = {}
    for col in ["area_m2", "distance_km", "house_age"]:
        sub = df[[col, "price_billion"]].dropna()
        out[col] = {
            "pearson": round(float(stats.pearsonr(sub[col], sub["price_billion"]).statistic), 4),
            "spearman": round(float(stats.spearmanr(sub[col], sub["price_billion"]).statistic), 4),
        }
    a_tr, a_te = train_test_split(df["area_m2"].dropna().to_numpy(), test_size=0.20, random_state=42)
    out["ks_clean_p"] = round(float(stats.ks_2samp(a_tr, a_te).pvalue), 4)
    return out


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")

    ex1 = analyze_scipy_snippet()
    ex2 = churn_stats_audit(df_churn)
    ex3 = compare_correlations_and_ks(df_house)

    assert ex1 == {
        "uses_welch_t": True,
        "chi2_needs_crosstab": True,
        "p_lt_05_implies_causation": False,
        "drift_test_api": "ks_2samp",
    }
    assert ex2 == {"t_stat": 3.1207, "t_pvalue": 0.001953, "chi2_stat": 114.1611, "cramers_v": 0.3778}
    assert ex3 == {
        "area_m2": {"pearson": 0.8255, "spearman": 0.7545},
        "distance_km": {"pearson": -0.4954, "spearman": -0.5432},
        "house_age": {"pearson": -0.1324, "spearman": -0.1518},
        "ks_clean_p": 0.4707,
    }

    print("EX1:", ex1)
    print("EX2:", ex2)
    print("EX3:", ex3)
