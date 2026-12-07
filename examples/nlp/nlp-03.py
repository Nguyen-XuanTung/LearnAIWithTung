"""NLP-03: Phân loại văn bản và Sentiment Analysis (Truyền thống vs Hiện đại) trên product_reviews_vi.csv."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


# === SNIPPET: split_audit | Phát hiện bẫy trùng lặp mẫu giữa Train và Test bằng GroupShuffleSplit ===
def load_and_split_reviews(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Đọc product_reviews_vi.csv và chia Train/Test sạch không trùng câu văn bản."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)

    # Bẫy phổ biến: nếu gọi train_test_split thường trên 300 dòng, cùng câu text lọt vào cả Train và Test!
    X_naive_tr, X_naive_te = train_test_split(df["text"], test_size=0.25, stratify=df["sentiment"], random_state=SEED)
    naive_overlap = len(set(X_naive_tr) & set(X_naive_te))

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)
    group_overlap = len(set(train_df["text"]) & set(test_df["text"]))

    audit = {
        "total_rows": len(df),
        "unique_texts": int(df["text"].nunique()),
        "naive_text_overlap": naive_overlap,
        "group_text_overlap": group_overlap,
    }
    return df, train_df, test_df, audit


# === SNIPPET: sklearn_pipelines | Đóng gói TfidfVectorizer + LinearSVC / LogisticRegression vào Pipeline ===
def build_sentiment_pipelines() -> dict[str, Pipeline]:
    """Tạo các Pipeline chuẩn chống data leakage để so sánh truyền thống vs bigram."""
    return {
        "TF-IDF(1g) + MultinomialNB": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 1), token_pattern=r"(?u)\b\w+\b")),
                ("clf", MultinomialNB(alpha=0.3)),
            ]
        ),
        "TF-IDF(1,2g) + LogisticRegression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=SEED)),
            ]
        ),
        "TF-IDF(1,2g) + LinearSVC": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
                ("clf", LinearSVC(C=1.0, random_state=SEED)),
            ]
        ),
    }


# === SNIPPET: challenge_audit | Kiểm tra câu thực tế mới có phủ định, hỗn hợp và từ khóa OOV ===
def unseen_vietnamese_challenge_set() -> tuple[list[str], np.ndarray]:
    """Tập kiểm thử mở rộng gồm các câu mới chưa có trong CSV (phủ định, khen chê lẫn lộn)."""
    samples = [
        ("Giao hang nhanh nhung san pham ben trong bi loi nang", 0),
        ("Ao vai dep nhung mac bi nong va nhan nhieu", 0),
        ("Khong he tot nhu quang cao, dung hai ngay da hong", 0),
        ("Nhan vien phan hoi cham, rat that vong ve bao hanh", 0),
        ("Hop hoi mop nhe ben ngoai nhung may ben trong chay rat em", 1),
        ("Giao hoi tre mot ngay nhung nhan vien ho tro nhiet tinh", 1),
        ("Tai nghe am thanh trong tre, pin ben va de su dung", 1),
        ("Gia hop ly so voi chat luong, dong goi can than", 1),
    ]
    texts = [s[0] for s in samples]
    labels = np.array([s[1] for s in samples], dtype=np.int64)
    return texts, labels


def main() -> None:
    df, train_df, test_df, audit = load_and_split_reviews()
    print("=== 1. Kiểm toán dữ liệu và chống trùng lặp mẫu ===")
    print(f"CSV: {audit['total_rows']} dòng ({audit['unique_texts']} câu duy nhất)")
    print(f"Naive split bị trùng văn bản giữa Train/Test: {audit['naive_text_overlap']} câu")
    print(f"GroupShuffleSplit trùng văn bản           : {audit['group_text_overlap']} câu")
    print(f"Train={len(train_df)} dòng ({train_df['text'].nunique()} câu) | Test={len(test_df)} dòng ({test_df['text'].nunique()} câu)")

    X_tr, y_tr = train_df["text"].tolist(), train_df["sentiment"].to_numpy()
    X_te, y_te = test_df["text"].tolist(), test_df["sentiment"].to_numpy()
    chal_texts, chal_labels = unseen_vietnamese_challenge_set()

    pipelines = build_sentiment_pipelines()
    print("\n=== 2. So sánh mô hình trên Group Test & Challenge Set (Unseen) ===")
    rows = []
    best_pipe = None
    best_chal_f1 = -1.0
    for name, pipe in pipelines.items():
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        pred_te = pipe.predict(X_te)
        pred_ch = pipe.predict(chal_texts)
        ms = (time.perf_counter() - t0) * 1000.0
        te_f1 = float(f1_score(y_te, pred_te, average="macro"))
        ch_f1 = float(f1_score(chal_labels, pred_ch, average="macro"))
        rows.append(
            {
                "model": name,
                "group_test_acc": round(float(accuracy_score(y_te, pred_te)), 4),
                "group_test_f1": round(te_f1, 4),
                "challenge_acc": round(float(accuracy_score(chal_labels, pred_ch)), 4),
                "challenge_f1": round(ch_f1, 4),
                "time_ms": round(ms, 2),
            }
        )
        if ch_f1 > best_chal_f1:
            best_chal_f1 = ch_f1
            best_pipe = pipe

    print(pd.DataFrame(rows).to_string(index=False))

    assert best_pipe is not None
    chal_pred = best_pipe.predict(chal_texts)
    print("\n=== 3. Confusion Matrix & Error Audit trên Challenge Set ===")
    print("Confusion Matrix:\n", confusion_matrix(chal_labels, chal_pred))
    print(classification_report(chal_labels, chal_pred, target_names=["Tiêu cực (0)", "Tích cực (1)"], zero_division=0))
    print("Các câu bị dự đoán nhầm trên Challenge Set:")
    for text, gold, pred in zip(chal_texts, chal_labels, chal_pred):
        if gold != pred:
            print(f"  [Gold={gold}, Pred={pred}] {text}")

    # Trọng số từ khóa quyết định nhất của LogisticRegression
    logreg_pipe = pipelines["TF-IDF(1,2g) + LogisticRegression"]
    feats = logreg_pipe.named_steps["tfidf"].get_feature_names_out()
    coefs = logreg_pipe.named_steps["clf"].coef_[0]
    top_neg = [feats[i] for i in np.argsort(coefs)[:5]]
    top_pos = [feats[i] for i in np.argsort(-coefs)[:5]]
    print("\nTừ khóa kéo mạnh nhất về Tiêu cực:", top_neg)
    print("Từ khóa kéo mạnh nhất về Tích cực:", top_pos)

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar([r["model"].split("+ ")[1] for r in rows], [r["challenge_f1"] for r in rows], color=["#64748b", "#2563eb", "#16a34a"])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Macro-F1 (Challenge Set)")
    ax.set_title("Độ bền mô hình tuyến tính với câu phủ định mới")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
