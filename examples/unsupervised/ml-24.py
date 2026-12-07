"""ML-24: Giảm chiều dữ liệu: PCA, t-SNE (max_iter) và khi nào dùng UMAP vs PCA."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
RFM_PATH = Path(__file__).resolve().parents[2] / "datasets" / "customer_rfm.csv"
RFM_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/customer_rfm.csv"
CHURN_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
CHURN_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: scale_trap_pca | Ảnh hưởng bắt buộc của StandardScaler trước PCA trên RFM ===
def inspect_rfm_pca_scaling() -> dict[str, object]:
    """So sánh PCA thiếu StandardScaler vs có StandardScaler trên customer_rfm.csv."""
    source = RFM_PATH if RFM_PATH.exists() else RFM_URL
    df = pd.read_csv(source)
    rfm_cols = ["recency_days", "frequency", "monetary_million", "avg_basket"]
    X_rfm = df[rfm_cols].to_numpy(dtype=np.float64)

    pca_raw = PCA(n_components=4, random_state=SEED).fit(X_rfm)
    pipe_scaled = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=4, random_state=SEED))]).fit(X_rfm)
    pca_sc = pipe_scaled.named_steps["pca"]

    return {
        "cols": rfm_cols,
        "evr_unscaled": np.round(pca_raw.explained_variance_ratio_, 4).tolist(),
        "pc1_loadings_unscaled": np.round(np.abs(pca_raw.components_[0]), 4).tolist(),
        "evr_scaled": np.round(pca_sc.explained_variance_ratio_, 4).tolist(),
        "pc1_loadings_scaled": np.round(np.abs(pca_sc.components_[0]), 4).tolist(),
    }


# === SNIPPET: train_only_pipeline | Fit PCA chỉ trên Train trong Pipeline học có giám sát ===
def run_supervised_pca_pipelines() -> list[dict[str, object]]:
    """Đo hiệu năng nén chiều bằng PCA(fit trên Train) trên bộ digits (64D) và telecom_churn."""
    results: list[dict[str, object]] = []

    # 1. Bộ chữ số 64 chiều (nén chiều giữ 95% phương sai và tăng tốc LogisticRegression)
    X_dig, y_dig = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X_dig, y_dig, test_size=0.25, stratify=y_dig, random_state=SEED)

    for label, pca_step in [
        ("Digits Full (64D)", "passthrough"),
        ("Digits PCA (95% var)", PCA(n_components=0.95, random_state=SEED)),
        ("Digits PCA (90% var)", PCA(n_components=0.90, random_state=SEED)),
    ]:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", pca_step),
                ("clf", LogisticRegression(max_iter=1500, random_state=SEED)),
            ]
        )
        pipe.fit(X_tr, y_tr)
        n_dims = X_tr.shape[1] if pca_step == "passthrough" else int(pipe.named_steps["pca"].n_components_)
        acc = float(accuracy_score(y_te, pipe.predict(X_te)))
        results.append({"task": label, "n_dims": n_dims, "metric": "Test Acc", "score": round(acc, 4)})

    # 2. Bộ telecom_churn.csv: Pipeline fit StandardScaler + PCA chỉ trên X_train
    df_ch = pd.read_csv(CHURN_PATH if CHURN_PATH.exists() else CHURN_URL)
    X_c = df_ch.drop(columns=["churn"])
    y_c = df_ch["churn"].astype(int)
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X_c, y_c, test_size=0.20, stratify=y_c, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    for label, pca_step in [
        ("Churn Full Encoded", "passthrough"),
        ("Churn PCA (90% var)", PCA(n_components=0.90, random_state=SEED)),
    ]:
        pipe = Pipeline([("prep", prep), ("pca", pca_step), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
        pipe.fit(Xc_tr, yc_tr)
        n_dims = pipe.named_steps["prep"].transform(Xc_tr).shape[1] if pca_step == "passthrough" else int(pipe.named_steps["pca"].n_components_)
        auc = float(roc_auc_score(yc_te, pipe.predict_proba(Xc_te)[:, 1]))
        results.append({"task": label, "n_dims": n_dims, "metric": "Test ROC-AUC", "score": round(auc, 4)})

    return results


# === SNIPPET: tsne_distance_illusion | Chứng minh t-SNE làm méo khoảng cách toàn cục so với PCA ===
def compare_pca_vs_tsne_distances(seed: int = SEED) -> dict[str, object]:
    """Tạo 3 cụm 5D có d(A,C)/d(A,B) = 10x và đo độ méo khi chiếu xuống 2D bằng PCA và TSNE."""
    rng = np.random.default_rng(seed)
    n_per = 80
    A = rng.normal(0.0, 0.7, size=(n_per, 5))
    B = rng.normal([5.0, 0.0, 0.0, 0.0, 0.0], 0.7, size=(n_per, 5))
    C = rng.normal([50.0, 0.0, 0.0, 0.0, 0.0], 0.7, size=(n_per, 5))
    X_5d = np.vstack([A, B, C])
    labels = np.array([0] * n_per + [1] * n_per + [2] * n_per)

    def center_dist_ratio(Z: np.ndarray) -> float:
        c0, c1, c2 = Z[labels == 0].mean(axis=0), Z[labels == 1].mean(axis=0), Z[labels == 2].mean(axis=0)
        return float(np.linalg.norm(c0 - c2) / np.linalg.norm(c0 - c1))

    true_ratio = center_dist_ratio(X_5d)
    Z_pca = PCA(n_components=2, random_state=seed).fit_transform(X_5d)
    pca_ratio = center_dist_ratio(Z_pca)

    tsne_rows = []
    for perp in [10, 30, 50]:
        # Lưu ý scikit-learn >= 1.6 dùng max_iter thay cho n_iter đã gỡ bỏ
        Z_tsne = TSNE(
            n_components=2,
            perplexity=float(perp),
            max_iter=1000,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        ).fit_transform(X_5d)
        tsne_rows.append(
            {
                "perplexity": perp,
                "dist_ratio_AC_AB": round(center_dist_ratio(Z_tsne), 3),
                "trustworthiness": round(float(trustworthiness(X_5d, Z_tsne, n_neighbors=10)), 4),
            }
        )

    # Đối chiếu bảo toàn láng giềng cục bộ trên customer_rfm.csv
    df_rfm = pd.read_csv(RFM_PATH if RFM_PATH.exists() else RFM_URL)
    X_rfm_sc = StandardScaler().fit_transform(df_rfm[["recency_days", "frequency", "monetary_million", "avg_basket"]])
    Z_rfm_pca = PCA(n_components=2, random_state=seed).fit_transform(X_rfm_sc)
    Z_rfm_tsne = TSNE(
        n_components=2, perplexity=30.0, max_iter=1000, init="pca", learning_rate="auto", random_state=seed
    ).fit_transform(X_rfm_sc)

    return {
        "true_ratio_5d": round(true_ratio, 3),
        "pca_ratio_2d": round(pca_ratio, 3),
        "tsne_5d_rows": tsne_rows,
        "rfm_pca_trust": round(float(trustworthiness(X_rfm_sc, Z_rfm_pca, n_neighbors=10)), 4),
        "rfm_tsne_trust": round(float(trustworthiness(X_rfm_sc, Z_rfm_tsne, n_neighbors=10)), 4),
    }


def main() -> None:
    print("=== 1. Tác động của StandardScaler lên PCA trên customer_rfm.csv ===")
    rfm_pca = inspect_rfm_pca_scaling()
    print("Cột RFM:", rfm_pca["cols"])
    print("Thiếu StandardScaler -> EVR:", rfm_pca["evr_unscaled"], "| |loading PC1|:", rfm_pca["pc1_loadings_unscaled"])
    print("Có   StandardScaler -> EVR:", rfm_pca["evr_scaled"], "| |loading PC1|:", rfm_pca["pc1_loadings_scaled"])

    print("\n=== 2. Fit PCA chỉ trên Train trong Pipeline học có giám sát ===")
    pipe_rows = run_supervised_pca_pipelines()
    print(pd.DataFrame(pipe_rows).to_string(index=False))

    print("\n=== 3. So sánh PCA và t-SNE (sklearn.manifold.TSNE): ảo giác khoảng cách toàn cục ===")
    dist_info = compare_pca_vs_tsne_distances(SEED)
    print(f"Tỷ lệ d(A,C)/d(A,B) gốc 5D = {dist_info['true_ratio_5d']}x | PCA 2D = {dist_info['pca_ratio_2d']}x")
    print(pd.DataFrame(dist_info["tsne_5d_rows"]).to_string(index=False))
    print(f"Trustworthiness trên RFM 4D -> PCA 2D = {dist_info['rfm_pca_trust']} | t-SNE 2D = {dist_info['rfm_tsne_trust']}")

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(["PC1", "PC2", "PC3", "PC4"], rfm_pca["evr_scaled"], color="#2563eb")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("Phương sai giải thích sau StandardScaler trên RFM")
    plt.close(fig)


if __name__ == "__main__":
    main()
