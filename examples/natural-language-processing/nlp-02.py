"""NLP-02: Bag of Words, TF-IDF và Cosine Similarity trên văn bản tiếng Việt."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Thiết lập hạt giống ngẫu nhiên cho NumPy trên CPU."""
    np.random.seed(seed)


# === SNIPPET: bow_tfidf_hand_check | Xây dựng BoW và TF-IDF từ đầu bằng NumPy và đối chiếu scikit-learn ===
def build_bow_and_tfidf_from_scratch(
    tokenized_docs: list[list[str]],
    sublinear_tf: bool = False,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Tính ma trận BoW, vector IDF (kiểu sklearn smooth_idf) và ma trận TF-IDF chuẩn hóa L2."""
    vocab = sorted({tok for doc in tokenized_docs for tok in doc})
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    n_docs = len(tokenized_docs)
    n_vocab = len(vocab)

    bow = np.zeros((n_docs, n_vocab), dtype=np.float64)
    for row_idx, doc in enumerate(tokenized_docs):
        for tok in doc:
            bow[row_idx, token_to_idx[tok]] += 1.0

    # Document Frequency df(t): số văn bản chứa token t ít nhất một lần
    df = np.sum(bow > 0.0, axis=0).astype(np.float64)
    # Công thức smooth_idf mặc định trong scikit-learn: ln((1 + N) / (1 + df)) + 1
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

    if sublinear_tf:
        tf = np.where(bow > 0.0, 1.0 + np.log(np.maximum(bow, 1.0)), 0.0)
    else:
        tf = bow.copy()

    raw_tfidf = tf * idf
    norms = np.linalg.norm(raw_tfidf, axis=1, keepdims=True)
    tfidf_l2 = np.divide(raw_tfidf, norms, out=np.zeros_like(raw_tfidf), where=norms > 0.0)
    return vocab, bow, idf, tfidf_l2


def verify_hand_example() -> None:
    """Kiểm chứng ví dụ 3 văn bản tính bằng tay và đối chiếu CountVectorizer, TfidfVectorizer."""
    print("=== 1. KIỂM CHỨNG VÍ DỤ TÍNH TAY: BoW, TF-IDF VÀ COSINE SIMILARITY ===")
    raw_docs = [
        "học_máy dữ_liệu dữ_liệu",
        "học_máy mô_hình vector",
        "học_máy tìm_kiếm vector",
    ]
    tokenized_docs = [doc.split() for doc in raw_docs]
    query_str = "tìm_kiếm vector"
    query_tokens = query_str.split()

    vocab, bow_np, idf_np, tfidf_np = build_bow_and_tfidf_from_scratch(tokenized_docs)
    print(f"Từ vựng V={len(vocab)}: {vocab}")
    print(f"Ma trận BoW ({bow_np.shape}):\n{bow_np.astype(int)}")
    print(f"IDF (smooth_idf=True): {np.round(idf_np, 4)}")
    print(f"TF-IDF chuẩn hóa L2 (NumPy):\n{np.round(tfidf_np, 4)}")

    # So sánh với IDF chuẩn sách giáo khoa log10(N / df)
    df = np.sum(bow_np > 0.0, axis=0)
    idf_std_log10 = np.log10(len(raw_docs) / df)
    print(f"IDF chuẩn log10(N/df) [học_máy có df=N bị về 0]: {np.round(idf_std_log10, 4)}")

    # Đối chiếu trực tiếp với scikit-learn
    cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    bow_sk = cv.fit_transform(raw_docs).toarray().astype(np.float64)

    tv = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", norm="l2", smooth_idf=True)
    tfidf_sk = tv.fit_transform(raw_docs).toarray()

    print(f"BoW khớp scikit-learn: {bool(np.allclose(bow_np, bow_sk, atol=1e-12))}")
    print(f"IDF khớp scikit-learn: {bool(np.allclose(idf_np, tv.idf_, atol=1e-12))}")
    print(f"TF-IDF khớp scikit-learn: {bool(np.allclose(tfidf_np, tfidf_sk, atol=1e-12))}")

    # Vector hóa câu truy vấn q bằng từ vựng và IDF của tập huấn luyện
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    q_bow = np.zeros(len(vocab), dtype=np.float64)
    for tok in query_tokens:
        if tok in token_to_idx:
            q_bow[token_to_idx[tok]] += 1.0
    q_raw = q_bow * idf_np
    q_vec = q_raw / np.linalg.norm(q_raw)
    cos_np = tfidf_np @ q_vec
    cos_sk = cosine_similarity(tv.transform([query_str]), tfidf_sk).ravel()
    print(f"Vector truy vấn q='{query_str}': {np.round(q_vec, 4)}")
    print(f"Cosine(d_i, q) NumPy: {np.round(cos_np, 4)} | khớp sklearn: {bool(np.allclose(cos_np, cos_sk, atol=1e-12))}")


# === SNIPPET: cosine_vs_euclidean | So sánh Cosine Similarity và khoảng cách Euclid khi độ dài thay đổi ===
def demo_cosine_length_invariance_and_retrieval() -> None:
    """Chứng minh Cosine bất biến theo độ dài văn bản và demo truy xuất trên ma trận thưa."""
    print("\n=== 2. COSINE SIMILARITY vs KHOẢNG CÁCH EUCLID VÀ MA TRẬN THƯA ===")
    t0 = time.perf_counter()

    d1 = "học_máy dữ_liệu dữ_liệu"
    d1_double = "học_máy dữ_liệu dữ_liệu học_máy dữ_liệu dữ_liệu"
    d2 = "học_máy mô_hình vector"
    docs_len = [d1, d1_double, d2]

    cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    X_bow = cv.fit_transform(docs_len).toarray().astype(np.float64)
    tv = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", norm="l2", smooth_idf=True)
    X_tfidf = tv.fit_transform(docs_len).toarray()

    euclid_bow_d1_double = float(np.linalg.norm(X_bow[0] - X_bow[1]))
    euclid_bow_d1_d2 = float(np.linalg.norm(X_bow[0] - X_bow[2]))
    cos_d1_double = float(cosine_similarity(X_tfidf[0:1], X_tfidf[1:2])[0, 0])
    cos_d1_d2 = float(cosine_similarity(X_tfidf[0:1], X_tfidf[2:3])[0, 0])

    print(f"BoW thô ||d1 - d1_double||_2 = {euclid_bow_d1_double:.4f} (lệch lớn dù cùng nội dung!)")
    print(f"BoW thô ||d1 - d2||_2        = {euclid_bow_d1_d2:.4f}")
    print(f"Cosine(d1, d1_double)        = {cos_d1_double:.4f} (bất biến độ dài)")
    print(f"Cosine(d1, d2)               = {cos_d1_d2:.4f}")

    # Tập văn bản tiếng Việt gồm 12 tài liệu thuộc 3 chủ đề: AI/NLP, Cơ sở dữ liệu, Web
    corpus = [
        "học_máy xử_lý ngôn_ngữ tự_nhiên dùng vector tfidf",
        "tìm_kiếm văn_bản dựa trên cosine similarity và ma_trận thưa",
        "mạng nơ_ron học sâu trích_xuất đặc_trưng ngữ_nghĩa",
        "thuật_toán phân_loại văn_bản naive bayes và hồi_quy logistic",
        "cơ_sở dữ_liệu quan_hệ dùng chỉ_mục b_tree tăng_tốc truy_vấn sql",
        "tối_ưu câu lệnh join và giao_dịch acid trong postgresql",
        "chuẩn_hóa bảng dữ_liệu và khóa ngoại tránh dư_thừa",
        "sao_lưu dữ_liệu và phân_mảnh bảng lớn trên cụm máy_chủ",
        "xây_dựng giao_diện web phản_hồi nhanh bằng react và typescript",
        "tối_ưu api rest và bộ_nhớ đệm redis cho ứng_dụng web",
        "bảo_mật phiên đăng_nhập bằng mã_hóa token và https",
        "triển_khai dịch_vụ web trên container docker và cân_bằng tải",
    ]
    vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    X_sparse = vec.fit_transform(corpus)
    n_docs, n_vocab = X_sparse.shape
    nnz = X_sparse.nnz
    sparsity = 1.0 - nnz / (n_docs * n_vocab)
    dense_bytes = n_docs * n_vocab * 8
    sparse_bytes = X_sparse.data.nbytes + X_sparse.indices.nbytes + X_sparse.indptr.nbytes

    print(f"Ma trận TF-IDF thưa: shape=({n_docs}, {n_vocab}), phần tử khác 0={nnz}, độ thưa={sparsity:.2%}")
    print(f"Bộ nhớ dense float64={dense_bytes} bytes vs CSR sparse={sparse_bytes} bytes")

    query = "tìm_kiếm ngữ_nghĩa văn_bản bằng cosine và vector"
    q_sparse = vec.transform([query])
    scores = cosine_similarity(q_sparse, X_sparse).ravel()
    top_indices = np.argsort(-scores)[:3]
    print(f"Top-3 tài liệu khớp truy vấn '{query}':")
    for rank, idx in enumerate(top_indices, start=1):
        print(f"  #{rank} [doc={idx}, score={scores[idx]:.4f}]: {corpus[idx]}")
    print(f"Thời gian chạy phần 2 trên CPU: {time.perf_counter() - t0:.4f}s")


# === SNIPPET: bow_limitations_sublinear | Hạn chế mất thứ tự từ của BoW và tác dụng của sublinear_tf ===
def demo_limitations_and_sublinear_tf() -> None:
    """Minh họa hai điểm mù của BoW (mất thứ tự từ) và cách sublinear_tf giảm lặp từ khóa."""
    print("\n=== 3. HẠN CHẾ MẤT THỨ TỰ TỪ VÀ TÁC DỤNG CỦA sublinear_tf ===")
    sent_pos = "mô_hình dự_đoán đúng không hề sai"
    sent_neg = "mô_hình dự_đoán sai không hề đúng"

    tv_uni = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 1))
    X_uni = tv_uni.fit_transform([sent_pos, sent_neg])
    cos_uni = float(cosine_similarity(X_uni[0:1], X_uni[1:2])[0, 0])

    tv_bi = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2))
    X_bi = tv_bi.fit_transform([sent_pos, sent_neg])
    cos_bi = float(cosine_similarity(X_bi[0:1], X_bi[1:2])[0, 0])

    print(f"Câu A: '{sent_pos}'")
    print(f"Câu B: '{sent_neg}'")
    print(f"Cosine với unigram (1,1): {cos_uni:.4f} (không phân biệt được đảo nghĩa!)")
    print(f"Cosine với unigram+bigram (1,2): {cos_bi:.4f} (tách biệt nhờ cụm 2 từ)")

    # So sánh linear TF và sublinear_tf=True khi nhồi nhét từ khóa (keyword stuffing)
    doc_normal = "khóa_học python khoa_học dữ_liệu cơ_bản python"
    doc_stuffed = " ".join(["python"] * 20 + ["dữ_liệu"])
    doc_ref = "lập_trình hướng_dẫn python"
    docs_spam = [doc_normal, doc_stuffed, doc_ref]

    tv_lin = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=False, norm=None)
    tv_sub = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, norm=None)
    M_lin = tv_lin.fit_transform(docs_spam).toarray()
    M_sub = tv_sub.fit_transform(docs_spam).toarray()
    py_idx = list(tv_lin.get_feature_names_out()).index("python")

    ratio_lin = M_lin[1, py_idx] / M_lin[0, py_idx]
    ratio_sub = M_sub[1, py_idx] / M_sub[0, py_idx]
    print(
        f"Trọng số thô của 'python' (20 lần vs 2 lần): "
        f"TF tuyến tính={M_lin[1, py_idx]:.4f} vs {M_lin[0, py_idx]:.4f} (tỷ lệ {ratio_lin:.2f}x)"
    )
    print(
        f"Trọng số sublinear_tf=True (1 + ln(tf)):       "
        f"TF logarit={M_sub[1, py_idx]:.4f} vs {M_sub[0, py_idx]:.4f} (tỷ lệ {ratio_sub:.2f}x)"
    )


def main() -> None:
    set_seed(SEED)
    verify_hand_example()
    demo_cosine_length_invariance_and_retrieval()
    demo_limitations_and_sublinear_tf()


if __name__ == "__main__":
    main()
