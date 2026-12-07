"""Lời giải tham khảo UNS-03 (Dạng A, B, C, D): Gaussian Mixture Model và đánh giá không nhãn."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
RFM_COLS = ["recency_days", "frequency", "monetary_million", "avg_basket"]


def analyze_gmm_eval_code() -> dict[str, object]:
    return {
        "bic_direction": "Thấp hơn là tốt hơn",
        "soft_prob_method": "predict_proba",
        "most_flexible_cov": "full",
        "davies_bouldin_direction": "Thấp hơn là tốt hơn (cụm gọn và tách xa nhau)",
    }


def run_gmm_tied_rfm(df: pd.DataFrame) -> dict[str, float]:
    X_sc = StandardScaler().fit_transform(df[RFM_COLS])
    gmm = GaussianMixture(
        n_components=4,
        covariance_type="tied",
        n_init=5,
        reg_covar=1e-5,
        random_state=SEED,
    ).fit(X_sc)
    labels = gmm.predict(X_sc)
    return {
        "bic": round(float(gmm.bic(X_sc)), 2),
        "silhouette": round(float(silhouette_score(X_sc, labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_sc, labels)), 4),
    }


def fixed_gmm_bic_search(df: pd.DataFrame) -> dict[str, object]:
    X_sc = StandardScaler().fit_transform(df[RFM_COLS])
    best_k, best_bic = -1, float("inf")
    for k in range(2, 7):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=5,
            reg_covar=1e-5,
            random_state=SEED,
        ).fit(X_sc)
        bic = float(gmm.bic(X_sc))
        if bic < best_bic:
            best_bic, best_k = bic, k
    return {"best_k": best_k, "best_bic": round(best_bic, 2)}


def evaluate_gmm_soft_and_stability(df: pd.DataFrame) -> dict[str, float]:
    X_sc = StandardScaler().fit_transform(df[RFM_COLS])
    g1 = GaussianMixture(n_components=4, covariance_type="full", n_init=5, reg_covar=1e-5, random_state=42).fit(X_sc)
    g2 = GaussianMixture(n_components=4, covariance_type="full", n_init=5, reg_covar=1e-5, random_state=101).fit(X_sc)
    max_probs = np.max(g1.predict_proba(X_sc), axis=1)
    return {
        "ambiguous_count": int(np.sum(max_probs < 0.80)),
        "seed_ari": round(float(adjusted_rand_score(g1.predict(X_sc), g2.predict(X_sc))), 4),
    }


if __name__ == "__main__":
    df_rfm = pd.read_csv(ROOT / "datasets" / "customer_rfm.csv")
    print("EX1:", analyze_gmm_eval_code())
    print("EX2:", run_gmm_tied_rfm(df_rfm))
    print("EX3:", fixed_gmm_bic_search(df_rfm))
    print("EX4:", evaluate_gmm_soft_and_stability(df_rfm))
