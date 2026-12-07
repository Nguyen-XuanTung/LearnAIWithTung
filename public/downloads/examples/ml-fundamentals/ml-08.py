"""ML-08: Naive Bayes (MultinomialNB, BernoulliNB, GaussianNB) trên bình luận tiếng Việt và dữ liệu y tế."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


# === SNIPPET: text_nb | Phân loại bình luận tiếng Việt (product_reviews_vi.csv) bằng MultinomialNB ===
def benchmark_text_naive_bayes(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, Pipeline, pd.DataFrame]:
    """Đọc product_reviews_vi.csv, tách train/test trước khi fit vectorizer và so sánh các mô hình."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X_text = df["text"]
    y = df["sentiment"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_text, y, test_size=0.20, stratify=y, random_state=SEED
    )

    configs = {
        "MultinomialNB(TF-IDF, alpha=1.0)": Pipeline(
            [("vec", TfidfVectorizer(ngram_range=(1, 2))), ("clf", MultinomialNB(alpha=1.0))]
        ),
        "MultinomialNB(Count, alpha=1.0)": Pipeline(
            [("vec", CountVectorizer(ngram_range=(1, 2))), ("clf", MultinomialNB(alpha=1.0))]
        ),
        "MultinomialNB(Count, alpha=1e-4)": Pipeline(
            [("vec", CountVectorizer(ngram_range=(1, 2))), ("clf", MultinomialNB(alpha=1e-4))]
        ),
        "BernoulliNB(alpha=1.0)": Pipeline(
            [("vec", CountVectorizer(binary=True, ngram_range=(1, 2))), ("clf", BernoulliNB(alpha=1.0))]
        ),
        "LogisticRegression(TF-IDF)": Pipeline(
            [("vec", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]
        ),
    }

    rows = []
    best_pipe: Pipeline | None = None
    for name, pipe in configs.items():
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        if name == "MultinomialNB(TF-IDF, alpha=1.0)":
            best_pipe = pipe

        pred = pipe.predict(X_te)
        prob = pipe.predict_proba(X_te)[:, 1]
        rows.append(
            {
                "model": name,
                "test_acc": round(float(accuracy_score(y_te, pred)), 4),
                "test_f1": round(float(f1_score(y_te, pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
                "log_loss": round(float(log_loss(y_te, prob)), 4),
                "fit_ms": round(fit_ms, 2),
            }
        )
    assert best_pipe is not None
    return df, best_pipe, pd.DataFrame(rows)


# === SNIPPET: gaussian_nb | Dùng GaussianNB trên dữ liệu số liên tục load_breast_cancer ===
def benchmark_gaussian_nb_cancer() -> pd.DataFrame:
    """So sánh GaussianNB với LogisticRegression về độ chính xác và độ hiệu chỉnh xác suất (Brier score)."""
    data = load_breast_cancer(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.20, stratify=data.target, random_state=SEED
    )

    models = {
        "GaussianNB(default)": GaussianNB(),
        "GaussianNB(var_smoothing=1e-2)": GaussianNB(var_smoothing=1e-2),
        "Scaler + LogisticRegression": Pipeline(
            [("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]
        ),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        prob = model.predict_proba(X_te)[:, 1]
        rows.append(
            {
                "model": name,
                "test_acc": round(float(accuracy_score(y_te, pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
                "log_loss": round(float(log_loss(y_te, prob)), 4),
                "brier_score": round(float(brier_score_loss(y_te, prob)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: inspect | Soi từ khóa đặc trưng nhất và dự đoán bình luận mới ===
def inspect_top_tokens_and_predict(nb_pipe: Pipeline) -> None:
    """Lấy chênh lệch log P(w|pos) - log P(w|neg) để giải thích từ khóa và thử dự đoán mới."""
    vec = nb_pipe.named_steps["vec"]
    clf = nb_pipe.named_steps["clf"]
    vocab = np.array(vec.get_feature_names_out())
    log_ratio = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]

    top_pos_idx = np.argsort(log_ratio)[-5:][::-1]
    top_neg_idx = np.argsort(log_ratio)[:5]
    print("\nTop 5 cụm từ kéo xác suất về Tích cực (sentiment=1):", vocab[top_pos_idx].tolist())
    print("Top 5 cụm từ kéo xác suất về Tiêu cực (sentiment=0):", vocab[top_neg_idx].tolist())

    new_reviews = [
        "Giao hang rat nhanh, san pham dep va dung chat luong",
        "Hang kem chat luong, dong goi qua te va giao cham",
    ]
    probs = nb_pipe.predict_proba(new_reviews)[:, 1]
    preds = nb_pipe.predict(new_reviews)
    for text, label, prob in zip(new_reviews, preds, probs):
        print(f"Review: '{text}' -> nhãn={int(label)}, P(tich cuc)={prob:.4f}")


def main() -> None:
    df_rev, nb_pipe, text_df = benchmark_text_naive_bayes()
    print("=== 1. Tổng quan product_reviews_vi.csv ===")
    print(f"Shape: {df_rev.shape} | Phân bố nhãn: {df_rev['sentiment'].value_counts().to_dict()}")

    print("\n=== 2. So sánh MultinomialNB, BernoulliNB và LogisticRegression trên văn bản ===")
    print(text_df.to_string(index=False))

    inspect_top_tokens_and_predict(nb_pipe)

    print("\n=== 3. GaussianNB trên dữ liệu số liên tục load_breast_cancer (569x30) ===")
    cancer_df = benchmark_gaussian_nb_cancer()
    print(cancer_df.to_string(index=False))


if __name__ == "__main__":
    main()
