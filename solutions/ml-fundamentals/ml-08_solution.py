"""Lời giải tham khảo ML-08 (Dạng A-E): Naive Bayes cho phân loại nhanh."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_naive_bayes_design() -> dict[str, object]:
    return {
        "zero_prob_fix": "Laplace smoothing (alpha > 0)",
        "independence_assumption": True,
        "best_for_text": "MultinomialNB",
        "log_space_reason": "Tránh tràn số dưới (underflow) khi nhân nhiều xác suất nhỏ",
    }


def evaluate_text_nb(df: pd.DataFrame) -> dict[str, float]:
    X_tr, X_te, y_tr, y_te = train_test_split(df["text"], df["sentiment"], test_size=0.20, stratify=df["sentiment"], random_state=SEED)
    pipe = Pipeline([("vec", TfidfVectorizer(ngram_range=(1, 2))), ("clf", MultinomialNB(alpha=1.0))]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    prob = pipe.predict_proba(X_te)[:, 1]
    sample_prob = float(pipe.predict_proba(["Hang kem chat luong, dong goi qua te va giao cham"])[0, 1])
    return {
        "test_acc": round(float(accuracy_score(y_te, pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
        "test_log_loss": round(float(log_loss(y_te, prob)), 4),
        "neg_review_prob": round(sample_prob, 4),
    }


def fixed_text_pipeline(df: pd.DataFrame) -> dict[str, float | int]:
    X_tr, X_te, y_tr, y_te = train_test_split(df["text"], df["sentiment"], test_size=0.20, stratify=df["sentiment"], random_state=SEED)
    pipe = Pipeline([("vec", TfidfVectorizer(ngram_range=(1, 2))), ("clf", MultinomialNB(alpha=1.0))]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    prob = pipe.predict_proba(X_te)[:, 1]
    vocab_size = len(pipe.named_steps["vec"].vocabulary_)
    return {
        "test_acc": round(float(accuracy_score(y_te, pred)), 4),
        "test_log_loss": round(float(log_loss(y_te, prob)), 4),
        "vocab_size": int(vocab_size),
    }


def sweep_gaussian_var_smoothing() -> dict[str, dict[str, float]]:
    data = load_breast_cancer(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.20, stratify=data.target, random_state=SEED)
    out: dict[str, dict[str, float]] = {}
    for vs in (1e-9, 1e-4, 1e-2):
        clf = GaussianNB(var_smoothing=vs).fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        prob = clf.predict_proba(X_te)[:, 1]
        out[str(vs)] = {
            "test_acc": round(float(accuracy_score(y_te, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
            "brier_score": round(float(brier_score_loss(y_te, prob)), 4),
        }
    return out


def compare_gnb_vs_logistic() -> dict[str, dict[str, float]]:
    data = load_breast_cancer(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.20, stratify=data.target, random_state=SEED)

    models = {
        "GaussianNB": GaussianNB(),
        "LogisticRegression": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
    }
    out: dict[str, dict[str, float]] = {}
    for name, est in models.items():
        est.fit(X_tr, y_tr)
        pred = est.predict(X_te)
        prob = est.predict_proba(X_te)[:, 1]
        out[name] = {
            "test_acc": round(float(accuracy_score(y_te, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
            "log_loss": round(float(log_loss(y_te, prob)), 4),
            "brier_score": round(float(brier_score_loss(y_te, prob)), 4),
        }
    return out


if __name__ == "__main__":
    df_rev = pd.read_csv(ROOT / "datasets" / "product_reviews_vi.csv")
    print("EX1:", analyze_naive_bayes_design())
    print("EX2:", evaluate_text_nb(df_rev))
    print("EX3:", fixed_text_pipeline(df_rev))
    print("EX4:", sweep_gaussian_var_smoothing())
    print("EX5:", compare_gnb_vs_logistic())
