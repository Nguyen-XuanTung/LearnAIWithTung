"""Lời giải bài tập NLP-02: Cài đặt TF-IDF chuẩn hóa L2 và truy vấn Cosine Similarity bằng NumPy."""

from __future__ import annotations

import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def fit_transform_tfidf(
    docs: list[list[str]],
    sublinear_tf: bool = False,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Xây dựng từ vựng, vector IDF (smooth) và ma trận TF-IDF chuẩn hóa L2 từ danh sách token."""
    if not isinstance(docs, list) or len(docs) == 0:
        raise ValueError("docs phải là danh sách văn bản khác rỗng.")
    for doc in docs:
        if not isinstance(doc, list):
            raise ValueError("Mỗi phần tử trong docs phải là list[str] chứa các token.")

    vocab = sorted({tok for doc in docs for tok in doc})
    if len(vocab) == 0:
        raise ValueError("Từ vựng rỗng: cần ít nhất một token trong toàn bộ tập văn bản.")

    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    n_docs = len(docs)
    n_vocab = len(vocab)

    counts = np.zeros((n_docs, n_vocab), dtype=np.float64)
    for row_idx, doc in enumerate(docs):
        for tok in doc:
            counts[row_idx, token_to_idx[tok]] += 1.0

    # Document frequency và smoothed IDF theo quy ước scikit-learn
    df = np.sum(counts > 0.0, axis=0).astype(np.float64)
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

    if sublinear_tf:
        tf = np.where(counts > 0.0, 1.0 + np.log(np.maximum(counts, 1.0)), 0.0)
    else:
        tf = counts

    raw_tfidf = tf * idf
    norms = np.linalg.norm(raw_tfidf, axis=1, keepdims=True)
    tfidf_matrix = np.divide(raw_tfidf, norms, out=np.zeros_like(raw_tfidf), where=norms > 0.0)
    return vocab, idf, tfidf_matrix


def rank_documents_cosine(
    query_tokens: list[str],
    vocab: list[str],
    idf: np.ndarray,
    doc_matrix: np.ndarray,
    top_k: int = 3,
) -> list[tuple[int, float]]:
    """Chuyển câu truy vấn sang vector TF-IDF và xếp hạng top_k văn bản theo Cosine Similarity."""
    if top_k < 1:
        raise ValueError("top_k phải là số nguyên dương (>= 1).")
    if not isinstance(query_tokens, list):
        raise ValueError("query_tokens phải là list[str].")

    idf_arr = np.asarray(idf, dtype=np.float64)
    mat_arr = np.asarray(doc_matrix, dtype=np.float64)
    n_vocab = len(vocab)
    if idf_arr.shape != (n_vocab,):
        raise ValueError("Kích thước vector idf phải khớp với độ dài từ vựng vocab.")
    if mat_arr.ndim != 2 or mat_arr.shape[0] < 1 or mat_arr.shape[1] != n_vocab:
        raise ValueError("doc_matrix phải là mảng 2 chiều (N, V) khớp với vocab.")

    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    q_tf = np.zeros(n_vocab, dtype=np.float64)
    for tok in query_tokens:
        if tok in token_to_idx:
            q_tf[token_to_idx[tok]] += 1.0

    q_raw = q_tf * idf_arr
    q_norm = float(np.linalg.norm(q_raw))
    if q_norm == 0.0:
        scores = np.zeros(mat_arr.shape[0], dtype=np.float64)
    else:
        q_vec = q_raw / q_norm
        doc_norms = np.linalg.norm(mat_arr, axis=1)
        dots = mat_arr @ q_vec
        scores = np.divide(dots, doc_norms, out=np.zeros_like(dots), where=doc_norms > 0.0)

    k = min(top_k, mat_arr.shape[0])
    # Sắp xếp giảm dần theo điểm số, nếu hòa điểm thì ưu tiên chỉ số doc nhỏ hơn
    ordered = sorted(range(mat_arr.shape[0]), key=lambda idx: (-float(scores[idx]), idx))
    return [(int(idx), float(scores[idx])) for idx in ordered[:k]]


if __name__ == "__main__":
    docs_sample = [
        ["học_máy", "dữ_liệu", "dữ_liệu"],
        ["học_máy", "mô_hình", "vector"],
        ["học_máy", "tìm_kiếm", "vector"],
    ]
    vocab_out, idf_out, mat_out = fit_transform_tfidf(docs_sample, sublinear_tf=False)
    print(f"Vocab ({len(vocab_out)}): {vocab_out}")
    print(f"IDF: {[round(float(v), 4) for v in idf_out]}")
    print(f"Row 0 TF-IDF: {[round(float(v), 4) for v in mat_out[0]]}")

    ranked = rank_documents_cosine(["tìm_kiếm", "vector"], vocab_out, idf_out, mat_out, top_k=3)
    print(f"Top-3 ranking: {[(idx, round(score, 4)) for idx, score in ranked]}")
