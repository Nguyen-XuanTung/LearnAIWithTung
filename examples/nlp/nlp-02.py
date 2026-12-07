"""NLP-02: Bag of Words và TF-IDF thực chiến với scikit-learn trên product_reviews_vi.csv."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


# === SNIPPET: bow_tfidf_scratch | Kiểm chứng công thức smooth_idf và chuẩn hóa L2 từ đầu ===
def build_bow_and_tfidf_from_scratch(
    tokenized_docs: list[list[str]],
    sublinear_tf: bool = False,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Tính BoW, vector smooth_idf kiểu scikit-learn và ma trận TF-IDF chuẩn hóa L2."""
    vocab = sorted({tok for doc in tokenized_docs for tok in doc})
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    n_docs, n_vocab = len(tokenized_docs), len(vocab)

    bow = np.zeros((n_docs, n_vocab), dtype=np.float64)
    for r, doc in enumerate(tokenized_docs):
        for tok in doc:
            bow[r, token_to_idx[tok]] += 1.0

    df = np.sum(bow > 0.0, axis=0).astype(np.float64)
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    tf = np.where(bow > 0.0, 1.0 + np.log(np.maximum(bow, 1.0)), 0.0) if sublinear_tf else bow.copy()
    raw = tf * idf
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    tfidf_l2 = np.divide(raw, norms, out=np.zeros_like(raw), where=norms > 0.0)
    return vocab, bow, idf, tfidf_l2


# === SNIPPET: sklearn_tfidf_reviews | CountVectorizer vs TfidfVectorizer trên product_reviews_vi.csv ===
def inspect_vectorizers_on_reviews(train_texts: list[str], test_texts: list[str]) -> dict[str, object]:
    """So sánh CountVectorizer, TfidfVectorizer (1-gram) và (1,2)-gram trên tập train/test sạch."""
    cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    X_bow = cv.fit_transform(train_texts)

    tv_uni = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 1), sublinear_tf=True)
    X_uni = tv_uni.fit_transform(train_texts)

    tv_bi = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), min_df=2, max_df=0.90, sublinear_tf=True)
    X_bi_tr = tv_bi.fit_transform(train_texts)
    X_bi_te = tv_bi.transform(test_texts)

    csr_bytes = X_bi_tr.data.nbytes + X_bi_tr.indices.nbytes + X_bi_tr.indptr.nbytes
    dense_bytes = X_bi_tr.shape[0] * X_bi_tr.shape[1] * 8
    sparsity = 1.0 - (X_bi_tr.nnz / max(1, X_bi_tr.shape[0] * X_bi_tr.shape[1]))

    return {
        "bow_shape": X_bow.shape,
        "uni_shape": X_uni.shape,
        "bi_train_shape": X_bi_tr.shape,
        "bi_test_shape": X_bi_te.shape,
        "bi_nnz": int(X_bi_tr.nnz),
        "bi_sparsity": round(sparsity, 4),
        "csr_bytes": int(csr_bytes),
        "dense_bytes": int(dense_bytes),
        "vectorizer": tv_bi,
        "X_train_bi": X_bi_tr,
    }


def main() -> None:
    print("=== 1. Đối chiếu NumPy tự viết vs scikit-learn CountVectorizer / TfidfVectorizer ===")
    toy_docs = [
        "giao_hang nhanh dong_goi tot",
        "giao_hang cham dong_goi kem",
        "pin_trau man_hinh dep",
    ]
    vocab_np, bow_np, idf_np, tfidf_np = build_bow_and_tfidf_from_scratch([d.split() for d in toy_docs])
    sk_cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    sk_tv = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", norm="l2", smooth_idf=True)
    bow_sk = sk_cv.fit_transform(toy_docs).toarray().astype(np.float64)
    tfidf_sk = sk_tv.fit_transform(toy_docs).toarray()
    print(f"|V| = {len(vocab_np)} | BoW khớp: {bool(np.allclose(bow_np, bow_sk))} | IDF khớp: {bool(np.allclose(idf_np, sk_tv.idf_))} | TF-IDF khớp: {bool(np.allclose(tfidf_np, tfidf_sk))}")

    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    stats = inspect_vectorizers_on_reviews(train_df["text"].tolist(), test_df["text"].tolist())
    print("\n=== 2. Vector hóa product_reviews_vi.csv (chỉ fit trên Train) ===")
    print(f"CountVectorizer (1-gram) shape : {stats['bow_shape']}")
    print(f"TfidfVectorizer (1-gram) shape : {stats['uni_shape']}")
    print(f"TfidfVectorizer (1,2)-gram min_df=2: Train={stats['bi_train_shape']} | Test={stats['bi_test_shape']}")
    print(f"Độ thưa CSR: {stats['bi_sparsity']:.2%} | RAM CSR={stats['csr_bytes']} bytes vs Dense={stats['dense_bytes']} bytes")

    vec = stats["vectorizer"]
    X_tr = stats["X_train_bi"]
    assert isinstance(vec, TfidfVectorizer)
    feat_names = vec.get_feature_names_out()
    mean_tfidf = np.asarray(X_tr.mean(axis=0)).ravel()
    top_idx = np.argsort(-mean_tfidf)[:8]
    print("\nTop 8 n-gram TF-IDF trung bình cao nhất trên tập Train:")
    for idx in top_idx:
        print(f"  {feat_names[idx]:20s}: {mean_tfidf[idx]:.4f}")

    # Kiểm chứng lợi ích của (1, 2)-gram trên cặp câu đảo nghĩa
    neg_pair = ["san pham tot khong te", "san pham te khong tot"]
    tv_1 = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 1)).fit_transform(neg_pair)
    tv_2 = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2)).fit_transform(neg_pair)
    print(
        f"\nCosine câu đảo nghĩa: Unigram={float(cosine_similarity(tv_1[0:1], tv_1[1:2])[0,0]):.4f} vs "
        f"Bigram={float(cosine_similarity(tv_2[0:1], tv_2[1:2])[0,0]):.4f}"
    )

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh([feat_names[i] for i in reversed(top_idx)], [mean_tfidf[i] for i in reversed(top_idx)], color="#0f766e")
    ax.set_xlabel("Điểm TF-IDF trung bình")
    ax.set_title("Top n-gram đặc trưng trên product_reviews_vi.csv")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
