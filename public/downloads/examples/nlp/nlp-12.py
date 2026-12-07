"""NLP-12: Dự án NLP hoàn chỉnh tiếng Việt trên product_reviews_vi.csv kèm Error Analysis & joblib."""

from __future__ import annotations

import os
import re
import tempfile
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


# === SNIPPET: vi_preprocessor | Tiền xử lý tiếng Việt NFC + Subword 3-gram giảm OOV ===
def preprocess_vietnamese_review(text: str) -> str:
    """Chuẩn hóa Unicode NFC, gỡ HTML/URL và giữ nguyên từ phủ định."""
    nfc = unicodedata.normalize("NFC", str(text)).lower()
    nfc = re.sub(r"<[^>]+>|https?://\S+", " ", nfc)
    nfc = re.sub(r"[^\w\s]", " ", nfc, flags=re.UNICODE)
    return re.sub(r"\s+", " ", nfc).strip()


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


# === SNIPPET: neural_encoder | Bộ phân loại PyTorch Neural Subword Embedding + Mean Pooling ===
class NeuralSubwordClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.head = nn.Linear(emb_dim, num_classes)

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(token_ids)
        mask = (token_ids != 0).unsqueeze(-1).float()
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, p=2, dim=-1)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(token_ids))


def encode_subword_ids(texts: list[str], vocab: dict[str, int], max_len: int = 64) -> torch.Tensor:
    mat = np.zeros((len(texts), max_len), dtype=np.int64)
    for r, t in enumerate(texts):
        for c, tok in enumerate(extract_word_and_char3(t)[:max_len]):
            mat[r, c] = vocab.get(tok, 1)
    return torch.from_numpy(mat)


# === SNIPPET: train_compare_save | Huấn luyện đa mô hình, Error Analysis và lưu joblib Pipeline ===
def build_challenge_reviews() -> tuple[list[str], np.ndarray]:
    """Tập kiểm thử thực tế ngoài CSV (chứa phủ định, câu trộn khen-chê và NFD)."""
    cases = [
        ("Giao hang nhanh nhung san pham bi loi nut nguon", 0),
        ("Khong he ben nhu quang cao, dung hai ngay da hong", 0),
        ("Vai dep nhung form bi chat va nhan nhieu", 0),
        ("Nhan tin hoi bao hanh khong thay tra loi, that vong", 0),
        ("Hop hoi mop ben ngoai nhung may chay em va ben", 1),
        ("Giao hoi cham mot chut nhung nhan vien tu van nhiet tinh", 1),
        ("Tai nghe am thanh ro net, pin trau ca tuan", 1),
        ("Gia hop ly, dong goi can than, dung rat ung y", 1),
    ]
    return [c[0] for c in cases], np.array([c[1] for c in cases], dtype=np.int64)


def main() -> None:
    set_seed(SEED)
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)

    # Chia theo GroupShuffleSplit để bảo đảm không rò rỉ câu trùng mẫu từ Train sang Test
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    X_tr = [preprocess_vietnamese_review(t) for t in train_df["text"]]
    y_tr = train_df["sentiment"].to_numpy()
    X_te = [preprocess_vietnamese_review(t) for t in test_df["text"]]
    y_te = test_df["sentiment"].to_numpy()

    chal_raw, y_ch = build_challenge_reviews()
    X_ch = [preprocess_vietnamese_review(t) for t in chal_raw]

    print("=== 1. Tổng quan dữ liệu product_reviews_vi.csv ===")
    print(f"CSV: {df.shape} | Train={len(train_df)} ({train_df['text'].nunique()} câu) | Test={len(test_df)} ({test_df['text'].nunique()} câu)")

    # 1. Pipeline TF-IDF + LogisticRegression
    t0 = time.perf_counter()
    lr_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=SEED)),
        ]
    ).fit(X_tr, y_tr)
    lr_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Pipeline TF-IDF + LinearSVC
    t0 = time.perf_counter()
    svc_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
            ("clf", LinearSVC(C=1.0, random_state=SEED)),
        ]
    ).fit(X_tr, y_tr)
    svc_ms = (time.perf_counter() - t0) * 1000.0

    # 3. PyTorch NeuralSubwordClassifier (fit từ điển chỉ trên X_tr)
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for t in X_tr:
        for tok in extract_word_and_char3(t):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    t_tr_ids = encode_subword_ids(X_tr, vocab)
    t_te_ids = encode_subword_ids(X_te, vocab)
    t_ch_ids = encode_subword_ids(X_ch, vocab)

    t0 = time.perf_counter()
    nn_model = NeuralSubwordClassifier(vocab_size=len(vocab), emb_dim=32, num_classes=2)
    opt = torch.optim.AdamW(nn_model.parameters(), lr=0.03, weight_decay=1e-2)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    for _ in range(45):
        nn_model.train()
        opt.zero_grad()
        loss = F.cross_entropy(nn_model(t_tr_ids), y_tr_t)
        loss.backward()
        opt.step()
    nn_ms = (time.perf_counter() - t0) * 1000.0

    nn_model.eval()
    with torch.no_grad():
        nn_te_pred = nn_model(t_te_ids).argmax(dim=1).numpy()
        nn_ch_pred = nn_model(t_ch_ids).argmax(dim=1).numpy()

    rows = [
        {
            "model": "TF-IDF + LogisticRegression",
            "group_test_f1": round(float(f1_score(y_te, lr_pipe.predict(X_te), average="macro")), 4),
            "challenge_f1": round(float(f1_score(y_ch, lr_pipe.predict(X_ch), average="macro")), 4),
            "train_ms": round(lr_ms, 2),
        },
        {
            "model": "TF-IDF + LinearSVC",
            "group_test_f1": round(float(f1_score(y_te, svc_pipe.predict(X_te), average="macro")), 4),
            "challenge_f1": round(float(f1_score(y_ch, svc_pipe.predict(X_ch), average="macro")), 4),
            "train_ms": round(svc_ms, 2),
        },
        {
            "model": "PyTorch Neural Subword",
            "group_test_f1": round(float(f1_score(y_te, nn_te_pred, average="macro")), 4),
            "challenge_f1": round(float(f1_score(y_ch, nn_ch_pred, average="macro")), 4),
            "train_ms": round(nn_ms, 2),
        },
    ]
    print("\n=== 2. So sánh mô hình trên Group Test & Challenge Set ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # Error Analysis trên TF-IDF + LogisticRegression (mô hình có xác suất predict_proba)
    ch_preds = lr_pipe.predict(X_ch)
    ch_probs = lr_pipe.predict_proba(X_ch)[:, 1]
    print("\n=== 3. Error Analysis (Confusion Matrix & Ca sai trên Challenge Set) ===")
    print("Confusion Matrix:\n", confusion_matrix(y_ch, ch_preds))
    for text, gold, pred, p1 in zip(chal_raw, y_ch, ch_preds, ch_probs):
        if gold != pred:
            print(f"  [SAI] Gold={gold}, Pred={pred}, P(pos)={p1:.3f} | '{text}'")

    # Lưu và tải lại Pipeline bằng joblib để kiểm chứng bất biến train-serve
    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_path = Path(tmpdir) / "sentiment_vi_pipeline.joblib"
        joblib.dump({"pipeline": lr_pipe, "version": "1.0", "seed": SEED}, bundle_path)
        loaded = joblib.load(bundle_path)
        raw_nfd_query = unicodedata.normalize("NFD", "Giao hang cham, thieu phu kien va rat that vong!")
        clean_q = preprocess_vietnamese_review(raw_nfd_query)
        p_orig = float(lr_pipe.predict_proba([clean_q])[0, 1])
        p_load = float(loaded["pipeline"].predict_proba([clean_q])[0, 1])
        print(f"\n=== 4. Kiểm chứng joblib Serialization (train-serve parity) ===")
        print(f"File: {bundle_path.name} ({bundle_path.stat().st_size} bytes) | P_orig={p_orig:.6f} vs P_loaded={p_load:.6f}")

    # Tìm Top-2 phản hồi tương tự nhất trong CSV để hỗ trợ CSKH
    unique_texts = df["text"].drop_duplicates().tolist()
    tfidf_mat = lr_pipe.named_steps["tfidf"].transform([preprocess_vietnamese_review(t) for t in unique_texts])
    q_vec = lr_pipe.named_steps["tfidf"].transform([preprocess_vietnamese_review("Pin nhanh het va sac khong vao")])
    sims = cosine_similarity(q_vec, tfidf_mat).ravel()
    top2 = np.argsort(-sims)[:2]
    print("\n=== 5. Tìm phản hồi tương tự hỗ trợ CSKH ===")
    for idx in top2:
        print(f"  [score={sims[idx]:.4f}] {unique_texts[idx]}")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar([r["model"].split("+ ")[-1] for r in rows], [r["challenge_f1"] for r in rows], color=["#2563eb", "#16a34a", "#d97706"])
    ax.set_ylim(0.0, 1.1)
    ax.set_ylabel("Macro-F1 (Challenge Set)")
    ax.set_title("So sánh mô hình phân loại đánh giá tiếng Việt")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
