"""Lời giải đầy đủ cho bài tập NLP-02: Bag of Words và TF-IDF với scikit-learn."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

LOCAL_CSV = Path("datasets/product_reviews_vi.csv")
RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


def scratch_tfidf(docs: list[str]) -> np.ndarray:
    tokenized = [d.lower().split() for d in docs]
    vocab = sorted({w for doc in tokenized for w in doc})
    w2i = {w: i for i, w in enumerate(vocab)}
    n_docs = len(docs)
    tf = np.zeros((n_docs, len(vocab)), dtype=np.float64)
    for r, doc in enumerate(tokenized):
        for w in doc:
            tf[r, w2i[w]] += 1.0
    df = np.sum(tf > 0, axis=0)
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    mat = tf * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


def main() -> None:
    docs = ["giao hang rat nhanh", "pin tot giao hang on", "giao hang qua cham"]
    sk_mat = TfidfVectorizer().fit_transform(docs).toarray()
    my_mat = scratch_tfidf(docs)
    max_diff = float(np.max(np.abs(sk_mat - my_mat)))
    assert max_diff < 1e-10
    print(f"Ex1 max_diff={max_diff:.2e}")

    pair = ["học máy rất tốt không hề tệ", "tệ không hề tốt máy rất học"]
    c1 = float(cosine_similarity(TfidfVectorizer(ngram_range=(1, 1)).fit_transform(pair))[0, 1])
    c2 = float(cosine_similarity(TfidfVectorizer(ngram_range=(1, 2)).fit_transform(pair))[0, 1])
    assert round(c1, 4) == 1.0 and c2 < 0.7
    print(f"Ex2 Unigram={c1:.4f} vs Bigram={c2:.4f}")

    df = pd.read_csv(LOCAL_CSV if LOCAL_CSV.exists() else RAW_URL)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    tr_texts = df.iloc[tr_idx]["text"].tolist()
    te_texts = df.iloc[te_idx]["text"].tolist()

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_tr = vec.fit_transform(tr_texts)
    X_te = vec.transform(te_texts)
    sparsity = 100.0 * (1.0 - X_tr.nnz / (X_tr.shape[0] * X_tr.shape[1]))
    csr_bytes = X_tr.data.nbytes + X_tr.indices.nbytes + X_tr.indptr.nbytes
    dense_bytes = X_tr.shape[0] * X_tr.shape[1] * 8
    print(f"Ex3 Train={X_tr.shape} Test={X_te.shape} | Sparsity={sparsity:.2f}% | CSR={csr_bytes}B vs Dense={dense_bytes}B")

    means = np.asarray(X_tr.mean(axis=0)).ravel()
    names = vec.get_feature_names_out()
    top8 = [(str(names[i]), round(float(means[i]), 4)) for i in np.argsort(-means)[:8]]
    print("Ex4 top8 n-grams:", top8)

    # Bài 5: sublinear_tf chống spam lặp chữ
    spam_docs = ["tot " * 15, "giao hang tot pin on"]
    raw_v = TfidfVectorizer(use_idf=False, norm=None, sublinear_tf=False).fit_transform(spam_docs).toarray()
    sub_v = TfidfVectorizer(use_idf=False, norm=None, sublinear_tf=True).fit_transform(spam_docs).toarray()
    idx_tot = list(TfidfVectorizer(use_idf=False).fit(spam_docs).get_feature_names_out()).index("tot")
    print(f"Ex5 tf='tot'(x15) raw={raw_v[0, idx_tot]:.1f} vs sublinear={sub_v[0, idx_tot]:.4f} (1+ln15={1+math.log(15):.4f})")


if __name__ == "__main__":
    main()
