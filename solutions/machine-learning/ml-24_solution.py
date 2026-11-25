"""Lời giải bài tập ML-24: Cài đặt PCA bằng phân rã SVD không rò rỉ dữ liệu."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


def fit_transform_pca_svd(
    X_train: np.ndarray,
    X_test: np.ndarray,
    n_components: int | None = None,
    variance_threshold: float | None = None,
    standardize: bool = True,
) -> dict[str, object]:
    """Huấn luyện PCA qua SVD chỉ trên X_train rồi chiếu cả X_train và X_test."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_te = np.asarray(X_test, dtype=np.float64)

    if X_tr.ndim != 2 or X_te.ndim != 2:
        raise ValueError("X_train và X_test phải là mảng 2 chiều có shape (n, d).")
    if X_tr.shape[0] < 2 or X_te.shape[0] == 0:
        raise ValueError("X_train phải có ít nhất 2 mẫu và X_test không được rỗng.")
    if X_tr.shape[1] == 0 or X_tr.shape[1] != X_te.shape[1]:
        raise ValueError("Số đặc trưng d của X_train và X_test phải dương và bằng nhau.")
    if (n_components is None) == (variance_threshold is None):
        raise ValueError("Phải truyền đúng một trong hai tham số n_components hoặc variance_threshold.")

    n_train, n_features = X_tr.shape
    max_rank = min(n_train, n_features)

    if n_components is not None:
        if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)):
            raise ValueError("n_components phải là số nguyên.")
        if n_components < 1 or n_components > max_rank:
            raise ValueError(f"n_components phải nằm trong [1, {max_rank}].")
    if variance_threshold is not None:
        if variance_threshold <= 0.0 or variance_threshold > 1.0:
            raise ValueError("variance_threshold phải nằm trong (0, 1].")

    # Chỉ ước lượng trung bình và độ lệch chuẩn từ X_train để tránh rò rỉ dữ liệu
    mean = np.mean(X_tr, axis=0)
    X_tr_norm = X_tr - mean
    X_te_norm = X_te - mean

    if standardize:
        std = np.std(X_tr, axis=0, ddof=0)
        std_safe = np.where(std == 0.0, 1.0, std)
        X_tr_norm = X_tr_norm / std_safe
        X_te_norm = X_te_norm / std_safe

    # Phân rã SVD trên ma trận đã chuẩn hóa; dùng full_matrices=False để tiết kiệm bộ nhớ
    _, singular_values, vt = np.linalg.svd(X_tr_norm, full_matrices=False)

    # Quy ước dấu giống scikit-learn: phần tử có trị tuyệt đối lớn nhất mỗi thành phần mang dấu dương
    max_abs_cols = np.argmax(np.abs(vt), axis=1)
    signs = np.sign(vt[np.arange(vt.shape[0]), max_abs_cols])
    signs = np.where(signs == 0.0, 1.0, signs)
    vt = vt * signs[:, np.newaxis]

    explained_var = (singular_values ** 2) / (n_train - 1)
    total_var = float(np.sum(explained_var))
    if total_var <= 0.0:
        raise ValueError("Tổng phương sai của X_train bằng 0, không thể phân tích PCA.")
    evr = explained_var / total_var

    if n_components is not None:
        k = int(n_components)
    else:
        cum_evr = np.cumsum(evr)
        k = int(np.searchsorted(cum_evr, float(variance_threshold), side="left") + 1)
        k = min(k, len(evr))

    components_k = vt[:k]
    X_tr_proj = X_tr_norm @ components_k.T
    X_te_proj = X_te_norm @ components_k.T

    X_tr_recon = X_tr_proj @ components_k
    train_recon_mse = float(np.mean((X_tr_norm - X_tr_recon) ** 2))

    return {
        "k": k,
        "components": np.round(components_k, 4).tolist(),
        "explained_variance": np.round(explained_var[:k], 4).tolist(),
        "explained_variance_ratio": np.round(evr[:k], 4).tolist(),
        "cumulative_variance_ratio": round(float(np.sum(evr[:k])), 4),
        "train_recon_mse": round(train_recon_mse, 4),
        "X_train_proj": np.round(X_tr_proj, 4).tolist(),
        "X_test_proj": np.round(X_te_proj, 4).tolist(),
    }


if __name__ == "__main__":
    X, y = load_wine(return_X_y=True)
    X_tr, X_te, _, _ = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    res = fit_transform_pca_svd(X_tr, X_te, variance_threshold=0.80, standardize=True)
    print("k selected:", res["k"])
    print("Explained variance ratio:", res["explained_variance_ratio"])
    print("Cumulative variance ratio:", res["cumulative_variance_ratio"])
    print("Train reconstruction MSE:", res["train_recon_mse"])
    print("Test projected shape:", np.asarray(res["X_test_proj"]).shape)
