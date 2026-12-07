"""Lời giải đầy đủ cho bài tập NLP-12: Dự án NLP hoàn chỉnh tiếng Việt."""
from __future__ import annotations

import re
import tempfile
import time
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LOCAL_CSV = Path("datasets/product_reviews_vi.csv")
RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"

CHALLENGE_REVIEWS = [
    ("Giao hang nhanh nhung san pham bi loi nut nguon", 0),
    ("Khong he ben nhu quang cao, dung hai ngay da hong", 0),
    ("Vai dep nhung form bi chat va nhan nhieu", 0),
    ("Nhan tin hoi bao hanh khong thay tra loi, that vong", 0),
    ("Hop hoi mop ben ngoai nhung may chay em va ben", 1),
    ("Giao hoi cham mot chut nhung nhan vien tu van nhiet tinh", 1),
    ("Tai nghe am thanh ro net, pin trau ca tuan", 1),
    ("Gia hop ly, dong goi can than, dung rat ung y", 1),
]


def preprocess_vietnamese_review(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = re.sub(r"<[^>]+>|https?://\S+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


def extract_word_and_char3(text: str) -> list[str]:
    clean = preprocess_vietnamese_review(text)
    tokens: list[str] = []
    for w in clean.split():
        tokens.append(w)
        padded = f"<{w}>"
        if len(padded) >= 3:
            for i in range(len(padded) - 2):
                tokens.append(f"c3:{padded[i : i + 3]}")
    return tokens


class NeuralSubwordClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.head = nn.Linear(emb_dim, 2)

    def encode(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != 0).unsqueeze(-1).float()
        pooled = (self.emb(ids) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, p=2, dim=-1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(ids))


def main() -> None:
    toks = extract_word_and_char3("<b>Pin</b> tụt nhanh!!!")
    assert "pin" in toks and "c3:<pi" in toks
    print("Ex1 sample word+char3 tokens:", toks[:8])

    df = pd.read_csv(LOCAL_CSV if LOCAL_CSV.exists() else RAW_URL)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]

    tr_x = [preprocess_vietnamese_review(t) for t in tr_df["text"]]
    te_x = [preprocess_vietnamese_review(t) for t in te_df["text"]]
    ch_x = [preprocess_vietnamese_review(t) for t, _ in CHALLENGE_REVIEWS]
    y_tr, y_te = tr_df["sentiment"].to_numpy(), te_df["sentiment"].to_numpy()
    ch_y = [y for _, y in CHALLENGE_REVIEWS]

    t0 = time.perf_counter()
    lr_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
    ]).fit(tr_x, y_tr)
    lr_ms = (time.perf_counter() - t0) * 1000.0
    lr_f1 = f1_score(y_te, lr_pipe.predict(te_x), average="macro")
    lr_ch = f1_score(ch_y, lr_pipe.predict(ch_x), average="macro")

    t0 = time.perf_counter()
    svc_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ("clf", LinearSVC(C=1.0, random_state=42)),
    ]).fit(tr_x, y_tr)
    svc_ms = (time.perf_counter() - t0) * 1000.0
    svc_f1 = f1_score(y_te, svc_pipe.predict(te_x), average="macro")
    svc_ch = f1_score(ch_y, svc_pipe.predict(ch_x), average="macro")

    print(f"Ex2 LogReg   : GroupF1={lr_f1:.4f} | ChallengeF1={lr_ch:.4f} | {lr_ms:.2f}ms")
    print(f"Ex2 LinearSVC: GroupF1={svc_f1:.4f} | ChallengeF1={svc_ch:.4f} | {svc_ms:.2f}ms")

    probe = preprocess_vietnamese_review("Pin hoi yeu nhung giao hang rat nhanh")
    p_orig = float(lr_pipe.predict_proba([probe])[0, 1])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sentiment_vi_pipeline.joblib"
        joblib.dump(lr_pipe, path)
        size_b = path.stat().st_size
        loaded = joblib.load(path)
        p_load = float(loaded.predict_proba([probe])[0, 1])
    assert np.isclose(p_orig, p_load, atol=1e-9)
    print(f"Ex3 joblib size={size_b}B | P_orig={p_orig:.6f} vs P_load={p_load:.6f}")

    uniq_df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    tfidf_step = lr_pipe.named_steps["tfidf"]
    mat_uniq = tfidf_step.transform([preprocess_vietnamese_review(t) for t in uniq_df["text"]])
    q_vec = tfidf_step.transform([preprocess_vietnamese_review("Pin tut nhanh sac khong vao dien")])
    sims = cosine_similarity(q_vec, mat_uniq)[0]
    for idx in np.argsort(-sims)[:2]:
        print(f"Ex4 [score={sims[idx]:.4f}] {uniq_df.loc[idx, 'text']}")

    torch.manual_seed(42)
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for t in tr_x:
        for tok in extract_word_and_char3(t):
            if tok not in vocab:
                vocab[tok] = len(vocab)

    def encode_c3(texts: list[str], max_len: int = 64) -> torch.Tensor:
        arr = np.zeros((len(texts), max_len), dtype=np.int64)
        for r, t in enumerate(texts):
            for c, tok in enumerate(extract_word_and_char3(t)[:max_len]):
                arr[r, c] = vocab.get(tok, 1)
        return torch.from_numpy(arr)

    X_tr_t, X_te_t, X_ch_t = encode_c3(tr_x), encode_c3(te_x), encode_c3(ch_x)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    t0 = time.perf_counter()
    nn_clf = NeuralSubwordClassifier(len(vocab))
    opt = torch.optim.AdamW(nn_clf.parameters(), lr=0.03, weight_decay=1e-2)
    for _ in range(45):
        nn_clf.train()
        opt.zero_grad()
        F.cross_entropy(nn_clf(X_tr_t), y_tr_t).backward()
        opt.step()
    nn_ms = (time.perf_counter() - t0) * 1000.0
    nn_clf.eval()
    with torch.no_grad():
        nn_f1 = f1_score(y_te, nn_clf(X_te_t).argmax(-1).numpy(), average="macro")
        nn_ch = f1_score(ch_y, nn_clf(X_ch_t).argmax(-1).numpy(), average="macro")
    print(f"Ex5 NeuralSubword: GroupF1={nn_f1:.4f} | ChallengeF1={nn_ch:.4f} | {nn_ms:.2f}ms")


if __name__ == "__main__":
    main()
