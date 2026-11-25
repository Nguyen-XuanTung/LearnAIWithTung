"""ML-24: PCA qua Ma trận hiệp phương sai, SVD và cảnh báo khi diễn giải t-SNE 2D."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: hand_worked_pca | Kiểm chứng ví dụ tính tay PCA qua Ma trận hiệp phương sai và SVD ===
def verify_hand_worked_pca() -> dict[str, object]:
    """Đối chiếu phép tính PCA bằng tay trên bộ dữ liệu 5 mẫu, 2 đặc trưng."""
    X = np.array(
        [
            [-1.0, 3.0],
            [1.0, 1.0],
            [2.0, 4.0],
            [3.0, 7.0],
            [5.0, 5.0],
        ],
        dtype=np.float64,
    )
    n_samples = X.shape[0]

    # Bước 1: Tính vector trung bình và đưa dữ liệu về gốc tọa độ
    mu = np.mean(X, axis=0)
    X_centered = X - mu

    # Bước 2: Ma trận hiệp phương sai mẫu (chia cho n - 1 để ước lượng không chệch)
    cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)
    eigvals_raw, eigvecs_raw = np.linalg.eigh(cov_matrix)
    # eigh trả về thứ tự tăng dần nên đảo ngược để xếp từ phương sai lớn nhất
    order = np.argsort(eigvals_raw)[::-1]
    eigvals = eigvals_raw[order]
    eigvecs = eigvecs_raw[:, order]

    # Bước 3: Phân rã SVD trực tiếp trên X_centered để tránh bình phương điều kiện số
    _, singular_values, vt = np.linalg.svd(X_centered, full_matrices=False)
    eigvals_from_svd = (singular_values ** 2) / (n_samples - 1)

    # Căn chỉnh dấu vector riêng thứ nhất cho khớp hướng dương của thành phần đầu
    if vt[0, 0] < 0:
        vt[0] = -vt[0]
    if eigvecs[0, 0] < 0:
        eigvecs[:, 0] = -eigvecs[:, 0]

    # Bước 4: Chiếu xuống 1 chiều và tái tạo lại không gian gốc
    v1 = vt[0:1].T
    z1 = X_centered @ v1
    X_hat = mu + z1 @ v1.T
    recon_sq_norm = float(np.sum((X - X_hat) ** 2))
    recon_mse = float(np.mean((X - X_hat) ** 2))
    X_hat_clean = np.round(X_hat, 4) + 0.0

    # Đối chiếu với scikit-learn PCA
    sk_pca = PCA(n_components=1).fit(X)
    evr = eigvals_from_svd / np.sum(eigvals_from_svd)

    return {
        "mean": np.round(mu, 4).tolist(),
        "cov_matrix": np.round(cov_matrix, 4).tolist(),
        "singular_values": np.round(singular_values, 4).tolist(),
        "eigenvalues_svd": np.round(eigvals_from_svd, 4).tolist(),
        "eigenvalues_cov": np.round(eigvals, 4).tolist(),
        "explained_variance_ratio": np.round(evr, 4).tolist(),
        "pc1_direction": np.round(vt[0], 4).tolist(),
        "z1": np.round(z1.ravel(), 4).tolist(),
        "X_hat": X_hat_clean.tolist(),
        "recon_sq_norm": round(recon_sq_norm, 4),
        "recon_mse": round(recon_mse, 4),
        "sklearn_evr_pc1": round(float(sk_pca.explained_variance_ratio_[0]), 4),
    }


# === SNIPPET: scaling_effect_pca | Ảnh hưởng của StandardScaler trước PCA khi các đặc trưng khác đơn vị đo ===
def demonstrate_scaling_effect(seed: int = SEED) -> dict[str, object]:
    """Chứng minh biến có thang đo lớn sẽ chi phối PC1 nếu quên chuẩn hóa dữ liệu."""
    rng = np.random.default_rng(seed)
    n = 300
    latent = rng.normal(0.0, 1.0, size=n)

    # Tạo 4 đặc trưng cùng phản ánh một yếu tố ẩn nhưng có đơn vị đo lệch nhau hàng nghìn lần
    income_k_vnd = 20000.0 + 6000.0 * latent + rng.normal(0.0, 1500.0, size=n)
    exp_years = 8.0 + 3.0 * latent + rng.normal(0.0, 1.0, size=n)
    projects = 12.0 + 4.0 * latent + rng.normal(0.0, 1.2, size=n)
    eval_score = 7.5 + 0.8 * latent + rng.normal(0.0, 0.4, size=n)
    X = np.column_stack([income_k_vnd, exp_years, projects, eval_score])

    pca_raw = PCA(n_components=4).fit(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca_scaled = PCA(n_components=4).fit(X_scaled)

    # Đảm bảo dấu tải trọng PC1 dương để dễ so sánh đóng góp từng đặc trưng
    raw_loadings = pca_raw.components_[0].copy()
    if raw_loadings[0] < 0:
        raw_loadings = -raw_loadings
    scaled_loadings = pca_scaled.components_[0].copy()
    if scaled_loadings[0] < 0:
        scaled_loadings = -scaled_loadings

    return {
        "raw_evr": np.round(pca_raw.explained_variance_ratio_, 4).tolist(),
        "raw_pc1_loadings": np.round(raw_loadings, 4).tolist(),
        "scaled_evr": np.round(pca_scaled.explained_variance_ratio_, 4).tolist(),
        "scaled_pc1_loadings": np.round(scaled_loadings, 4).tolist(),
    }


# === SNIPPET: pca_downstream_pipeline | Giảm chiều dữ liệu bằng PCA trong Pipeline không rò rỉ dữ liệu ===
def run_digits_pca_pipeline(seed: int = SEED) -> dict[str, object]:
    """So sánh LogisticRegression trên 64 chiều gốc với không gian nén PCA giữ 95% phương sai."""
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    pipe_full = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
    ])
    # Đặt StandardScaler và PCA vào Pipeline để chỉ fit trung bình, độ lệch chuẩn và vector riêng trên X_train
    pipe_pca95 = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
    ])
    pipe_pca90 = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.90, random_state=seed)),
        ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
    ])

    pipe_full.fit(X_train, y_train)
    pipe_pca95.fit(X_train, y_train)
    pipe_pca90.fit(X_train, y_train)

    acc_full = float(accuracy_score(y_test, pipe_full.predict(X_test)))
    acc_pca95 = float(accuracy_score(y_test, pipe_pca95.predict(X_test)))
    acc_pca90 = float(accuracy_score(y_test, pipe_pca90.predict(X_test)))

    return {
        "n_samples": int(X.shape[0]),
        "orig_dims": int(X.shape[1]),
        "pca95_dims": int(pipe_pca95.named_steps["pca"].n_components_),
        "pca90_dims": int(pipe_pca90.named_steps["pca"].n_components_),
        "acc_full": round(acc_full, 4),
        "acc_pca95": round(acc_pca95, 4),
        "acc_pca90": round(acc_pca90, 4),
    }


# === SNIPPET: tsne_global_distance_trap | Vì sao không được diễn giải quá mức khoảng cách cụm trên t-SNE 2D ===
def compare_pca_vs_tsne_distances(seed: int = SEED) -> dict[str, object]:
    """So sánh tỷ lệ khoảng cách giữa các cụm trong không gian gốc, PCA 2D và t-SNE 2D."""
    rng = np.random.default_rng(seed)
    # Cụm B cách A 5 đơn vị, còn cụm C cách A tới 50 đơn vị (gấp 10 lần) trong không gian 5 chiều
    cluster_a = rng.normal(loc=[0.0, 0.0, 0.0, 0.0, 0.0], scale=0.8, size=(60, 5))
    cluster_b = rng.normal(loc=[5.0, 0.0, 0.0, 0.0, 0.0], scale=0.8, size=(60, 5))
    cluster_c = rng.normal(loc=[50.0, 0.0, 0.0, 0.0, 0.0], scale=0.8, size=(60, 5))
    X = np.vstack([cluster_a, cluster_b, cluster_c])

    def centroid_distance_metrics(Z: np.ndarray) -> dict[str, float]:
        c_a = np.mean(Z[:60], axis=0)
        c_b = np.mean(Z[60:120], axis=0)
        c_c = np.mean(Z[120:], axis=0)
        d_ab = float(np.linalg.norm(c_b - c_a))
        d_ac = float(np.linalg.norm(c_c - c_a))
        return {
            "dist_AB": round(d_ab, 3),
            "dist_AC": round(d_ac, 3),
            "ratio_AC_over_AB": round(d_ac / d_ab, 3),
        }

    pca_2d = PCA(n_components=2, random_state=seed).fit_transform(X)
    tsne_perp10 = TSNE(
        n_components=2, perplexity=10.0, init="random", learning_rate="auto", random_state=seed
    ).fit_transform(X)
    tsne_perp30 = TSNE(
        n_components=2, perplexity=30.0, init="random", learning_rate="auto", random_state=seed
    ).fit_transform(X)
    tsne_perp50 = TSNE(
        n_components=2, perplexity=50.0, init="random", learning_rate="auto", random_state=seed
    ).fit_transform(X)

    return {
        "original_5d": centroid_distance_metrics(X),
        "pca_2d": centroid_distance_metrics(pca_2d),
        "tsne_perp10": centroid_distance_metrics(tsne_perp10),
        "tsne_perp30": centroid_distance_metrics(tsne_perp30),
        "tsne_perp50": centroid_distance_metrics(tsne_perp50),
    }


def main() -> None:
    print("=== 1. Kiểm chứng ví dụ tính tay PCA (Covariance & SVD) ===")
    hand = verify_hand_worked_pca()
    print(f"Mean mu = {hand['mean']}")
    print(f"Sample covariance S = {hand['cov_matrix']}")
    print(f"Singular values sigma = {hand['singular_values']}")
    print(f"Eigenvalues from SVD = {hand['eigenvalues_svd']} | from Cov = {hand['eigenvalues_cov']}")
    print(f"Explained variance ratio = {hand['explained_variance_ratio']} (sklearn PC1 = {hand['sklearn_evr_pc1']})")
    print(f"PC1 direction v1 = {hand['pc1_direction']}")
    print(f"1D projection z1 = {hand['z1']}")
    print(f"Reconstructed X_hat = {hand['X_hat']}")
    print(f"Squared Frobenius error ||X - X_hat||_F^2 = {hand['recon_sq_norm']} | Recon MSE = {hand['recon_mse']}")

    print("\n=== 2. Ảnh hưởng của StandardScaler trước PCA ===")
    scaling = demonstrate_scaling_effect()
    print(f"Chưa scale -> EVR = {scaling['raw_evr']} | PC1 loadings = {scaling['raw_pc1_loadings']}")
    print(f"Đã scale   -> EVR = {scaling['scaled_evr']} | PC1 loadings = {scaling['scaled_pc1_loadings']}")

    print("\n=== 3. PCA trong Pipeline trên tập Digits (64 chiều) ===")
    digits = run_digits_pca_pipeline()
    print(
        f"Original dims = {digits['orig_dims']} -> Test Acc = {digits['acc_full']} | "
        f"PCA(95% var) dims = {digits['pca95_dims']} -> Test Acc = {digits['acc_pca95']} | "
        f"PCA(90% var) dims = {digits['pca90_dims']} -> Test Acc = {digits['acc_pca90']}"
    )

    print("\n=== 4. Khoảng cách cụm toàn cục: PCA 2D vs t-SNE 2D ===")
    dist_cmp = compare_pca_vs_tsne_distances()
    for method, metrics in dist_cmp.items():
        print(
            f"{method:<12} -> d(A, B)={metrics['dist_AB']:<6} | "
            f"d(A, C)={metrics['dist_AC']:<6} | ratio d(A, C)/d(A, B) = {metrics['ratio_AC_over_AB']}x"
        )


if __name__ == "__main__":
    main()
