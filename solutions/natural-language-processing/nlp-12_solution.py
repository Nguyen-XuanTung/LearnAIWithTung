"""Lời giải bài tập NLP-12: Tiền xử lý tiếng Việt và tìm kiếm ngữ nghĩa Hybrid."""

from __future__ import annotations

import re
import unicodedata

import numpy as np


def normalize_and_segment(
    text: str,
    compound_words: set[str],
    max_ngram: int | None = None,
) -> list[str]:
    """Chuẩn hóa Unicode NFC, làm sạch dấu câu và tách từ ghép Longest Matching."""
    if not isinstance(text, str):
        raise ValueError("Đầu vào text phải là chuỗi ký tự.")
    if max_ngram is not None and max_ngram < 1:
        raise ValueError("max_ngram phải lớn hơn hoặc bằng 1.")

    norm_lex = {unicodedata.normalize("NFC", w).strip().lower() for w in compound_words}
    effective_max = (
        max_ngram
        if max_ngram is not None
        else max((len(p.split()) for p in norm_lex), default=1)
    )

    nfc = unicodedata.normalize("NFC", text).lower()
    cleaned = re.sub(r"[^\w\s]", " ", nfc, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []

    syllables = cleaned.split(" ")
    tokens: list[str] = []
    idx = 0
    n = len(syllables)
    while idx < n:
        matched = False
        upper = min(effective_max, n - idx)
        for length in range(upper, 1, -1):
            phrase = " ".join(syllables[idx : idx + length])
            if phrase in norm_lex:
                tokens.append(phrase.replace(" ", "_"))
                idx += length
                matched = True
                break
        if not matched:
            tokens.append(syllables[idx])
            idx += 1
    return tokens


def _cosine_sim_1_to_many(query_vec: np.ndarray, doc_mat: np.ndarray) -> np.ndarray:
    """Tính cosine similarity giữa một vector (d,) và ma trận (N, d), an toàn khi norm = 0."""
    q_norm = float(np.linalg.norm(query_vec))
    if q_norm == 0.0:
        return np.zeros(doc_mat.shape[0], dtype=np.float64)
    d_norms = np.linalg.norm(doc_mat, axis=1)
    dots = doc_mat @ query_vec
    sims = np.zeros(doc_mat.shape[0], dtype=np.float64)
    valid = d_norms > 0.0
    sims[valid] = dots[valid] / (q_norm * d_norms[valid])
    return sims


def hybrid_semantic_search(
    query_dense: np.ndarray,
    doc_dense: np.ndarray,
    query_tfidf: np.ndarray,
    doc_tfidf: np.ndarray,
    alpha: float = 0.65,
    top_k: int = 3,
) -> list[tuple[int, float]]:
    """Kết hợp điểm cosine Dense Embedding và TF-IDF để xếp hạng top-k tài liệu."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Trọng số alpha phải nằm trong đoạn [0.0, 1.0].")
    if top_k < 1:
        raise ValueError("top_k phải lớn hơn hoặc bằng 1.")

    qd = np.asarray(query_dense, dtype=np.float64)
    dd = np.asarray(doc_dense, dtype=np.float64)
    qt = np.asarray(query_tfidf, dtype=np.float64)
    dt = np.asarray(doc_tfidf, dtype=np.float64)

    if qd.ndim != 1 or qt.ndim != 1 or dd.ndim != 2 or dt.ndim != 2:
        raise ValueError("Vector truy vấn phải là 1D và ma trận tài liệu phải là 2D.")
    if dd.shape[0] == 0 or dd.shape[0] != dt.shape[0]:
        raise ValueError("Ma trận tài liệu phải khác rỗng và có cùng số tài liệu N.")
    if qd.shape[0] != dd.shape[1] or qt.shape[0] != dt.shape[1]:
        raise ValueError("Số chiều giữa vector truy vấn và ma trận tài liệu phải khớp nhau.")

    sim_dense = _cosine_sim_1_to_many(qd, dd)
    sim_tfidf = _cosine_sim_1_to_many(qt, dt)
    hybrid_scores = float(alpha) * sim_dense + (1.0 - float(alpha)) * sim_tfidf

    k = min(top_k, dd.shape[0])
    ranked_indices = np.argsort(-hybrid_scores, kind="mergesort")[:k]
    return [(int(idx), round(float(hybrid_scores[idx]), 4)) for idx in ranked_indices]


if __name__ == "__main__":
    lexicon = {"học máy", "ngân hàng", "lãi suất", "sinh viên", "trí tuệ nhân tạo"}
    raw_nfd = unicodedata.normalize("NFD", "Sinh viên học máy và trí tuệ nhân tạo!")
    tokens = normalize_and_segment(raw_nfd, lexicon)
    print("Tokens:", tokens)

    q_dense = np.array([1.0, 0.0, 0.0])
    d_dense = np.array([[0.8, 0.6, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0]])
    q_tfidf = np.array([0.0, 1.0])
    d_tfidf = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    top_docs = hybrid_semantic_search(q_dense, d_dense, q_tfidf, d_tfidf, alpha=0.6, top_k=2)
    print("Top docs:", top_docs)
