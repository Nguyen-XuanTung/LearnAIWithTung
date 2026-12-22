"""NLP-02: Bag of Words và TF-IDF: tính tay trên ba câu, đối chiếu scikit-learn, áp dụng lên product_reviews_vi.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"
TOKEN_PATTERN = r"(?u)\b\w+\b"  # giữ cả từ một ký tự; mặc định của scikit-learn bỏ chúng

TOY_DOCS = ["nhanh và tốt", "chậm và lỗi", "tốt và bền"]


# === SNIPPET: bow_tfidf_scratch | BoW, idf kiểu scikit-learn và chuẩn hóa L2 viết bằng NumPy ===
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


def toy_tables() -> dict[str, object]:
    """Bảng đếm và bảng TF-IDF của ba câu ngắn, kèm kiểm tra với scikit-learn."""
    vocab, bow, idf, tfidf = build_bow_and_tfidf_from_scratch([d.split() for d in TOY_DOCS])
    sk_cv = CountVectorizer(token_pattern=TOKEN_PATTERN)
    sk_tv = TfidfVectorizer(token_pattern=TOKEN_PATTERN)  # mặc định: smooth_idf=True, norm="l2"
    bow_sk = sk_cv.fit_transform(TOY_DOCS).toarray().astype(np.float64)
    tfidf_sk = sk_tv.fit_transform(TOY_DOCS).toarray()
    assert list(sk_tv.get_feature_names_out()) == vocab
    return {
        "vocab": vocab, "bow": bow, "idf": idf, "tfidf": tfidf,
        "match": bool(np.allclose(bow, bow_sk) and np.allclose(idf, sk_tv.idf_) and np.allclose(tfidf, tfidf_sk)),
    }


# === SNIPPET: ngram_cosine | Unigram không thấy trật tự từ, bigram thấy ===
def order_test(pair: list[str]) -> tuple[float, float]:
    """Cosine giữa hai câu cùng từ khác trật tự, với unigram và với (1, 2)-gram."""
    uni = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 1)).fit_transform(pair)
    bi = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2)).fit_transform(pair)
    return float(cosine_similarity(uni[0:1], uni[1:2])[0, 0]), float(cosine_similarity(bi[0:1], bi[1:2])[0, 0])


# === SNIPPET: sklearn_tfidf_reviews | TF-IDF trên product_reviews_vi.csv: bỏ trùng, chia, chỉ fit trên tập học ===
def load_unique_reviews() -> pd.DataFrame:
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    return df.drop_duplicates(subset=["text"]).reset_index(drop=True)


def review_weights(texts: list[str], k: int) -> list[tuple[str, float, int]]:
    """Trọng số TF-IDF từng từ của câu k (idf học trên cả tập), kèm số câu chứa từ đó."""
    lower = [t.lower() for t in texts]
    tv = TfidfVectorizer(token_pattern=TOKEN_PATTERN).fit(lower)
    names = tv.get_feature_names_out()
    df_count = np.asarray((CountVectorizer(token_pattern=TOKEN_PATTERN, binary=True)
                           .fit(lower).transform(lower)).sum(axis=0)).ravel()
    row = tv.transform([lower[k]]).toarray()[0]
    nz = np.nonzero(row)[0]
    return sorted([(str(names[j]), float(row[j]), int(df_count[j])) for j in nz], key=lambda r: (-r[1], r[0]))


def vectorize_split(train_texts: list[str], test_texts: list[str]) -> dict[str, object]:
    """(1, 2)-gram TF-IDF fit trên tập học, transform tập kiểm tra; đo độ thưa và bộ nhớ CSR."""
    tv = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2))
    X_tr = tv.fit_transform(train_texts)
    X_te = tv.transform(test_texts)
    csr_bytes = X_tr.data.nbytes + X_tr.indices.nbytes + X_tr.indptr.nbytes
    return {
        "train_shape": X_tr.shape, "test_shape": X_te.shape, "nnz": int(X_tr.nnz),
        "zero_share": 1.0 - X_tr.nnz / (X_tr.shape[0] * X_tr.shape[1]),
        "csr_bytes": int(csr_bytes), "dense_bytes": int(X_tr.shape[0] * X_tr.shape[1] * 8),
    }


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    print("=== 1. Ba câu, tính tay ===")
    t = toy_tables()
    print("Từ điển:", " ".join(t["vocab"]))
    print("Bảng đếm:")
    for doc, row in zip(TOY_DOCS, t["bow"]):
        print(f"  {doc:<13}{' '.join(str(int(v)) for v in row)}")
    print("idf:", " ".join(f"{w} {v:.3f}" for w, v in zip(t["vocab"], t["idf"]) if w in ("nhanh", "tốt", "và")))
    print("câu 1:", " ".join(f"{w} {v:.3f}" for w, v in zip(t["vocab"], t["tfidf"][0]) if v > 0))
    print("NumPy khớp scikit-learn:", t["match"])
    _, _, idf4, _ = build_bow_and_tfidf_from_scratch([d.split() for d in TOY_DOCS + ["giao nhanh"]])
    vocab4 = sorted({w for d in TOY_DOCS + ["giao nhanh"] for w in d.split()})
    print(f"Thêm câu 'giao nhanh': idf và {idf4[vocab4.index('và')]:.3f}")

    print("\n=== 2. Đảo trật tự từ ===")
    uni, bi = order_test(["sản phẩm tốt không tệ", "sản phẩm tệ không tốt"])
    print(f"cosine unigram {uni:.4f}")
    print(f"cosine (1, 2)-gram {bi:.4f}")

    print("\n=== 3. Một đánh giá trong 28 câu khác nhau ===")
    unique_df = load_unique_reviews()
    texts = unique_df["text"].tolist()
    print(texts[0])
    weights = review_weights(texts, 0)
    print(f"{'từ':<7}{'số câu':>7}{'TF-IDF':>8}")
    for w, v, n in weights:
        print(f"{w:<7}{n:>7}{v:>8.3f}")
    print(f"Đếm rồi chuẩn hóa L2: mỗi từ {1 / np.sqrt(len(weights)):.3f}")
    k3 = review_weights(texts, 3)
    print(texts[3])
    print("  lớn nhất: " + ", ".join(f"{w} {v:.3f}" for w, v, _ in k3[:2]))
    print("  " + ", ".join(f"{w} {v:.3f}" for w, v, _ in k3 if w == "khong"))

    print("\n=== 4. Học trên 20 câu, áp lên 8 câu ===")
    s = vectorize_split(texts[:20], texts[20:])
    print(f"Tập học {s['train_shape']}, kiểm tra {s['test_shape']}")
    print(f"Số 0 trong ma trận học: {s['zero_share']:.1%}")
    print(f"Ô khác 0: {s['nnz']}")
    print(f"CSR {s['csr_bytes']} byte, mảng đầy {s['dense_bytes']} byte")


if __name__ == "__main__":
    main()
