"""Lời giải đầy đủ cho bài tập NLP-03: Text Classification và Sentiment Analysis."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LOCAL_CSV = Path("datasets/product_reviews_vi.csv")
RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"

CHALLENGE_TEXTS = [
    ("Giao hang nhanh nhung san pham ben trong bi loi nang", 0),
    ("May chay em ru, pin ben va rat dang mua", 1),
    ("Khong nhu quang cao, chat luong qua kem", 0),
    ("Nhan vien tu van nhiet tinh, giao dung hen", 1),
    ("Dong goi so sai lam vo hop va tray xuoc", 0),
    ("Gia hop ly so voi chat luong, dong goi can than", 1),
    ("Nhan hang bi thieu phu kien, hoi thi khong ai tra loi", 0),
    ("Hoat dong on dinh, dung mot thang van rat muot", 1),
]


def cascade_route(pipe: Pipeline, texts: list[str], low_th: float = 0.2, high_th: float = 0.8) -> dict[str, object]:
    probs = pipe.predict_proba(texts)[:, 1]
    routes = []
    for p in probs:
        if p <= low_th:
            routes.append("AUTO_NEGATIVE")
        elif p >= high_th:
            routes.append("AUTO_POSITIVE")
        else:
            routes.append("ESCALATE_TO_LLM")
    auto_pct = 100.0 * sum(1 for r in routes if r != "ESCALATE_TO_LLM") / len(routes)
    return {"routes": routes, "auto_handled_pct": round(auto_pct, 1)}


def main() -> None:
    df = pd.read_csv(LOCAL_CSV if LOCAL_CSV.exists() else RAW_URL)

    tr_n, te_n = train_test_split(df, test_size=0.25, random_state=42, stratify=df["sentiment"])
    naive_overlap = len(set(tr_n["text"]) & set(te_n["text"]))

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(splitter.split(df, df["sentiment"], groups=df["text"]))
    tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
    group_overlap = len(set(tr_df["text"]) & set(te_df["text"]))
    assert group_overlap == 0
    print(f"Ex1 Naive overlap={naive_overlap} | GroupShuffleSplit overlap={group_overlap}")

    pipes = {
        "NB(1g)": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 1))), ("clf", MultinomialNB())]),
        "LogReg(1,2g)": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "LinearSVC(1,2g)": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LinearSVC(random_state=42))]),
    }
    for name, p in pipes.items():
        t0 = time.perf_counter()
        p.fit(tr_df["text"], tr_df["sentiment"])
        preds = p.predict(te_df["text"])
        ms = (time.perf_counter() - t0) * 1000
        print(f"Ex2 {name:15s} | Acc={accuracy_score(te_df['sentiment'], preds):.4f} | F1={f1_score(te_df['sentiment'], preds, average='macro'):.4f} | {ms:.2f}ms")

    lr_pipe = pipes["LogReg(1,2g)"]
    c_texts = [t for t, _ in CHALLENGE_TEXTS]
    c_gold = [y for _, y in CHALLENGE_TEXTS]
    c_pred = lr_pipe.predict(c_texts)
    print("Ex3 Challenge CM:\n", confusion_matrix(c_gold, c_pred))
    for txt, g, pr in zip(c_texts, c_gold, c_pred):
        if g != pr:
            print(f"  Misclassified [Gold={g}, Pred={pr}]: {txt}")
    names = lr_pipe.named_steps["tfidf"].get_feature_names_out()
    coef = lr_pipe.named_steps["clf"].coef_[0]
    print("  Top neg:", names[np.argsort(coef)[:5]].tolist())
    print("  Top pos:", names[np.argsort(-coef)[:5]].tolist())

    routed = cascade_route(lr_pipe, c_texts, low_th=0.25, high_th=0.75)
    print("Ex4 cascade:", routed)

    # Bài 5: Bổ sung mẫu tương phản cân bằng vào Train
    extra_texts = [
        "Giao nhanh nhung san pham bi loi nang",
        "Giao hang rat nhanh nhung dung duoc hai ngay thi hong",
        "Giao hang hoi cham nhung san pham dung rat tot va ben",
        "Gia hoi cao nhung chat luong rat xuat sac va dang mua",
    ]
    extra_labels = [0, 0, 1, 1]
    aug_x = tr_df["text"].tolist() + extra_texts
    aug_y = tr_df["sentiment"].tolist() + extra_labels
    aug_pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(C=3.0, max_iter=1000, random_state=42))])
    aug_pipe.fit(aug_x, aug_y)
    pred_contrast = int(aug_pipe.predict(["Giao hang nhanh nhung san pham ben trong bi loi nang"])[0])
    print("Ex5 pred on contrast sentence after data-centric fix:", pred_contrast)


if __name__ == "__main__":
    main()
