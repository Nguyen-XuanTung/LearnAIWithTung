"""Lời giải tham khảo ML-24 (Dạng A, B, C, F): PCA, t-SNE (max_iter) và UMAP vs PCA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_dim_reduction_code() -> dict[str, object]:
    return {
        "pca_leakage_safe": True,
        "tsne_iter_param_sklearn18": "max_iter",
        "tsne_supports_transform_new": False,
        "when_use_umap_vs_pca": "Dùng PCA cho nén chiều ổn định trong Pipeline ML; dùng UMAP/t-SNE để trực quan hóa 2D (UMAP nhanh hơn t-SNE trên tập lớn).",
    }


def run_tsne_rfm_p25(df: pd.DataFrame) -> dict[str, float]:
    rfm_cols = ["recency_days", "frequency", "monetary_million", "avg_basket"]
    X_sc = StandardScaler().fit_transform(df[rfm_cols])
    tsne = TSNE(
        n_components=2,
        perplexity=25.0,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
        random_state=SEED,
    )
    Z = tsne.fit_transform(X_sc)
    return {
        "kl_divergence": round(float(tsne.kl_divergence_), 4),
        "trustworthiness": round(float(trustworthiness(X_sc, Z, n_neighbors=10)), 4),
    }


def fixed_supervised_pca_churn(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    pipe = Pipeline(
        [
            ("prep", prep),
            ("pca", PCA(n_components=0.90, random_state=SEED)),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_te)[:, 1]
    return {
        "n_components": int(pipe.named_steps["pca"].n_components_),
        "test_roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
    }


def compare_pca_tsne_global_ratio() -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    n_per = 80
    A = rng.normal(0.0, 0.7, size=(n_per, 5))
    B = rng.normal([5.0, 0.0, 0.0, 0.0, 0.0], 0.7, size=(n_per, 5))
    C = rng.normal([50.0, 0.0, 0.0, 0.0, 0.0], 0.7, size=(n_per, 5))
    X_5d = np.vstack([A, B, C])
    labels = np.array([0] * n_per + [1] * n_per + [2] * n_per)

    def ratio(Z: np.ndarray) -> float:
        c0, c1, c2 = Z[labels == 0].mean(axis=0), Z[labels == 1].mean(axis=0), Z[labels == 2].mean(axis=0)
        return float(np.linalg.norm(c0 - c2) / np.linalg.norm(c0 - c1))

    Z_pca = PCA(n_components=2, random_state=SEED).fit_transform(X_5d)
    Z_tsne = TSNE(n_components=2, perplexity=30.0, max_iter=1000, init="pca", learning_rate="auto", random_state=SEED).fit_transform(X_5d)
    return {
        "true_ratio": round(ratio(X_5d), 3),
        "pca_ratio": round(ratio(Z_pca), 3),
        "tsne_ratio": round(ratio(Z_tsne), 3),
    }


if __name__ == "__main__":
    df_rfm = pd.read_csv(ROOT / "datasets" / "customer_rfm.csv")
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_dim_reduction_code())
    print("EX2:", run_tsne_rfm_p25(df_rfm))
    print("EX3:", fixed_supervised_pca_churn(df_churn))
    print("EX4:", compare_pca_tsne_global_ratio())
