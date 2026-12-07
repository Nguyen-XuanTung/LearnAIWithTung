"""Lời giải bài tập FND-06: Hậu nghiệm Bayes nhiều lớp."""

from __future__ import annotations

import numpy as np


def bayes_multi_class_posterior(
    priors: np.ndarray,
    likelihoods: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Tính phân phối hậu nghiệm P(Y=k | X=x) và xác suất biên P(X=x)."""
    priors_arr = np.asarray(priors, dtype=np.float64)
    likes_arr = np.asarray(likelihoods, dtype=np.float64)

    if priors_arr.ndim != 1 or likes_arr.ndim != 1 or priors_arr.shape != likes_arr.shape:
        raise ValueError("priors và likelihoods phải là mảng 1D có cùng kích thước.")
    if priors_arr.shape[0] < 2:
        raise ValueError("Cần ít nhất 2 lớp để tính phân phối hậu nghiệm.")
    if not np.all((priors_arr >= 0.0) & (priors_arr <= 1.0)):
        raise ValueError("Mọi giá trị trong priors phải nằm trong đoạn [0, 1].")
    if not np.all((likes_arr >= 0.0) & (likes_arr <= 1.0)):
        raise ValueError("Mọi giá trị trong likelihoods phải nằm trong đoạn [0, 1].")
    if not np.isclose(priors_arr.sum(), 1.0, atol=1e-6):
        raise ValueError("Tổng các xác suất tiên nghiệm priors phải bằng 1.0.")

    unnormalized = priors_arr * likes_arr
    evidence = float(unnormalized.sum())
    if not (evidence > 0.0):
        raise ValueError("Xác suất biên P(X=x) phải lớn hơn 0.")

    posteriors = unnormalized / evidence
    return posteriors, evidence


if __name__ == "__main__":
    priors_sample = np.array([0.5, 0.3, 0.2])
    likes_sample = np.array([0.1, 0.4, 0.8])
    post, ev = bayes_multi_class_posterior(priors_sample, likes_sample)
    print("Evidence P(X=x):", round(ev, 6))
    print("Posteriors P(Y=k | X=x):", np.round(post, 6).tolist())
