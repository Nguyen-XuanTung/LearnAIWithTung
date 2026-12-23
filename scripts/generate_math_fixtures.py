#!/usr/bin/env python3
"""Generate verified Python reference fixtures for TypeScript interactive playgrounds."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import SVC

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
    # Same rule as the NLP lesson and scikit-learn's defaults: raw counts, smooth idf, rows scaled to length 1.
    # The explorer splits on whitespace, so the token pattern is any run of non-space characters.
    vec = TfidfVectorizer(token_pattern=r"(?u)\S+")
    mat = vec.fit_transform(docs).toarray()
    vocab = sorted(vec.vocabulary_.keys())

    # 6. IoU
    box_a = (30, 30, 130, 130)
    box_b = (55, 55, 155, 155)
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    iou = inter / (100 * 100 + 100 * 100 - inter)

    # 7. SVM 2D (Linear & RBF)
    svm_pts = np.array(
        [
            [1.0, 1.0],
            [1.4, 2.0],
            [2.0, 1.2],
            [2.3, 2.4],
            [3.6, 3.4],
            [4.0, 4.4],
            [4.4, 3.6],
            [4.8, 4.8],
        ]
    )
    svm_y = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
    svc_lin = SVC(C=1.0, kernel="linear").fit(svm_pts, svm_y)
    svc_rbf = SVC(C=1.0, kernel="rbf", gamma=0.5).fit(svm_pts, svm_y)
    lin_margin = float(2.0 / np.linalg.norm(svc_lin.coef_[0]))

    # 8. ROC-AUC & Average Precision
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.92, 0.78, 0.56, 0.34, 0.71, 0.48, 0.42, 0.29, 0.15, 0.08])
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))

    # 9. DBSCAN 2D
    db_pts = np.array(
        [
            [1.0, 1.0],
            [1.2, 1.3],
            [1.5, 1.1],
            [1.3, 1.6],
            [4.0, 4.0],
            [4.3, 4.2],
            [4.1, 4.5],
            [2.6, 4.8],
        ]
    )
    db_labels = DBSCAN(eps=0.6, min_samples=3).fit_predict(db_pts).tolist()

    # 10. Conv2D (Sobel vertical) + MaxPool2d / AvgPool2d
    img5 = torch.tensor(
        [
            [1, 2, 0, 1, 3],
            [0, 1, 2, 2, 1],
            [3, 1, 1, 0, 2],
            [2, 0, 1, 3, 1],
            [1, 2, 2, 1, 0],
        ],
        dtype=torch.float32,
    ).unsqueeze(0).unsqueeze(0)
    sobel_v = torch.tensor(
        [[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)
    conv_out = F.conv2d(img5, sobel_v).squeeze().tolist()
    max_pool_out = F.max_pool2d(F.conv2d(img5, sobel_v), kernel_size=2, stride=2).squeeze().tolist()
    avg_pool_out = F.avg_pool2d(F.conv2d(img5, sobel_v), kernel_size=2, stride=2).squeeze().tolist()

    # 11. Corpus BPE reference
    bpe_corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3, "lowest": 4}
    bpe_state = {w: (list(w) + ["</w>"], f) for w, f in bpe_corpus.items()}
    bpe_merges = []
    for _ in range(5):
        pairs: dict[tuple[str, str], int] = {}
        for syms, freq in bpe_state.values():
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                pairs[p] = pairs.get(p, 0) + freq
        best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        # Deterministic tie-break: highest count, lexicographically smallest pair
        best_count = max(pairs.values())
        best = sorted([p for p, c in pairs.items() if c == best_count])[0]
        bpe_merges.append(list(best))
        for w, (syms, freq) in list(bpe_state.items()):
            new_syms = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best:
                    new_syms.append(best[0] + best[1])
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            bpe_state[w] = (new_syms, freq)

    fixtures = {
        "vectorOps": {"dotProduct": dot, "cosineSimilarity": cos_sim},
        "linearRegression": {"w": float(lr.coef_[0]), "b": float(lr.intercept_), "mse": mse_lr},
        "pca2D": {"explainedVarianceRatio": pca.explained_variance_ratio_.tolist()},
        "softmax": sm,
        "attention": {"weights": att_w.tolist(), "output": att_out.tolist()},
        "iou": iou,
        "tfidfVocab": vocab,
        "tfidfRawShape": list(mat.shape),
        "tfidfMatrix": mat.tolist(),
        "svm2D": {
            "linearMarginWidth": lin_margin,
            "linearAcc": float(svc_lin.score(svm_pts, svm_y)),
            "rbfAcc": float(svc_rbf.score(svm_pts, svm_y)),
        },
        "rocPr": {"rocAuc": roc_auc, "prAuc": pr_auc},
        "dbscanLabels": db_labels,
        "conv2dSobelV": conv_out,
        "maxPool2d": max_pool_out,
        "avgPool2d": avg_pool_out,
        "bpeMerges5": bpe_merges,
    }
    OUT.write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
