#!/usr/bin/env python3
"""Generate verified Python reference fixtures for TypeScript interactive playgrounds."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "playground_reference.json"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    # 1. Vector ops
    a = np.array([3.0, 1.0])
    b = np.array([1.0, 3.0])
    dot = float(np.dot(a, b))
    cos_sim = float(dot / (np.linalg.norm(a) * np.linalg.norm(b)))

    # 2. Linear regression 1D
    pts = np.array([[1, 2.1], [2, 3.8], [3, 5.2], [4, 6.9], [5, 8.7], [6, 10.4]])
    lr = LinearRegression().fit(pts[:, :1], pts[:, 1])
    mse_lr = float(np.mean((pts[:, 1] - lr.predict(pts[:, :1])) ** 2))

    # 3. PCA 2D
    pca_pts = np.array([[-2.0, -1.4], [-1.0, -0.9], [0.0, 0.1], [1.0, 0.95], [2.0, 1.4]])
    pca = PCA(n_components=2).fit(pca_pts)

    # 4. Softmax & Scaled dot-product attention
    logits = np.array([1.2, 0.5, -0.5])
    exps = np.exp(logits - np.max(logits))
    sm = (exps / np.sum(exps)).tolist()

    Q = np.array([[1.0, 0.2], [0.1, 1.0], [0.6, 0.6]])
    K = np.array([[1.0, 0.1], [0.1, 1.0], [0.7, 0.7]])
    V = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    scores = (Q @ K.T) / math.sqrt(2.0)
    scores_exp = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    att_w = scores_exp / np.sum(scores_exp, axis=1, keepdims=True)
    att_out = att_w @ V

    # 5. TF-IDF
    docs = ["hoc may la nen tang ai", "hoc sau va mang neural"]
    vec = TfidfVectorizer(norm=None, smooth_idf=True)
    mat = vec.fit_transform(docs).toarray()
    # Normalize per doc length to match our TF definition (count / len)
    vocab = sorted(vec.vocabulary_.keys())

    # 6. IoU
    box_a = (30, 30, 130, 130)
    box_b = (55, 55, 155, 155)
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    iou = inter / (100 * 100 + 100 * 100 - inter)

    fixtures = {
        "vectorOps": {"dotProduct": dot, "cosineSimilarity": cos_sim},
        "linearRegression": {"w": float(lr.coef_[0]), "b": float(lr.intercept_), "mse": mse_lr},
        "pca2D": {"explainedVarianceRatio": pca.explained_variance_ratio_.tolist()},
        "softmax": sm,
        "attention": {"weights": att_w.tolist(), "output": att_out.tolist()},
        "iou": iou,
        "tfidfVocab": vocab,
        "tfidfRawShape": list(mat.shape),
    }
    OUT.write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
