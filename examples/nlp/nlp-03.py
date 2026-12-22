"""NLP-03: Phân loại cảm xúc bằng TF-IDF và mô hình tuyến tính: đánh giá trung thực và đọc trọng số."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, LeaveOneOut, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"
TOKEN_PATTERN = r"(?u)\b\w+\b"


# === SNIPPET: sklearn_pipelines | TfidfVectorizer và bộ phân loại trong cùng một Pipeline ===
def build_sentiment_pipelines() -> dict[str, Pipeline]:
    """Ba Pipeline: vectorizer nằm trong Pipeline nên chỉ học trên phần dữ liệu được fit."""
    return {
        "MultinomialNB": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 1), token_pattern=TOKEN_PATTERN)),
            ("clf", MultinomialNB(alpha=0.3)),
        ]),
        "LogisticRegression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=TOKEN_PATTERN)),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=SEED)),
        ]),
        "LinearSVC": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=TOKEN_PATTERN)),
            ("clf", LinearSVC(C=1.0, random_state=SEED)),
        ]),
    }


# === SNIPPET: split_audit | Chia ngẫu nhiên trên dòng trùng lặp và đánh giá trên câu khác nhau ===
def load_reviews() -> pd.DataFrame:
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    df["text"] = df["text"].str.lower()
    return df


def naive_split_scores(df: pd.DataFrame, n_seeds: int = 50) -> dict[str, object]:
    """train_test_split ngẫu nhiên trên mọi dòng: cùng một câu lọt vào cả hai tập."""
    accs, overlap = [], None
    for seed in range(n_seeds):
        tr, te = train_test_split(df, test_size=0.25, stratify=df["sentiment"], random_state=seed)
        pipe = build_sentiment_pipelines()["LogisticRegression"].fit(tr["text"], tr["sentiment"])
        accs.append(float(accuracy_score(te["sentiment"], pipe.predict(te["text"]))))
        if seed == SEED:
            overlap = len(set(tr["text"]) & set(te["text"]))
    return {"accs": accs, "overlap_seed42": overlap}


def leave_one_out_correct(unique_df: pd.DataFrame) -> dict[str, int]:
    """Mỗi câu lần lượt làm tập kiểm tra một mình; đếm số câu đoán đúng."""
    X, y = unique_df["text"], unique_df["sentiment"].to_numpy()
    models = {"luôn đoán lớp đông": DummyClassifier(strategy="most_frequent"), **build_sentiment_pipelines()}
    return {name: int((cross_val_predict(model, X, y, cv=LeaveOneOut()) == y).sum())
            for name, model in models.items()}


def grouped_split_scores(unique_df: pd.DataFrame, n_seeds: int = 200) -> list[float]:
    """Độ chính xác của LogisticRegression trên 200 cách chia 21 câu học, 7 câu kiểm tra."""
    accs = []
    for seed in range(n_seeds):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        tr, te = next(gss.split(unique_df, unique_df["sentiment"], groups=unique_df["text"]))
        pipe = build_sentiment_pipelines()["LogisticRegression"]
        pipe.fit(unique_df["text"].iloc[tr], unique_df["sentiment"].iloc[tr])
        accs.append(float(accuracy_score(unique_df["sentiment"].iloc[te], pipe.predict(unique_df["text"].iloc[te]))))
    return accs


# === SNIPPET: read_weights | Đọc trọng số và tách điểm của một câu thành từng phần ===
def top_weights(pipe: Pipeline, k: int = 6) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """k đặc trưng kéo mạnh nhất về chê (hệ số âm) và về khen (hệ số dương)."""
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_[0]
    # Cột giống hệt nhau (luôn đi cùng nhau trong mọi câu) có hệ số bằng nhau; làm tròn để thứ tự
    # của chúng chỉ phụ thuộc tên, không phụ thuộc sai số cuối của bộ giải.
    c6 = np.round(coef, 6)
    neg = [(str(names[j]), float(coef[j])) for j in sorted(range(len(coef)), key=lambda j: (c6[j], names[j]))[:k]]
    pos = [(str(names[j]), float(coef[j])) for j in sorted(range(len(coef)), key=lambda j: (-c6[j], names[j]))[:k]]
    return neg, pos


def explain_score(pipe: Pipeline, text: str) -> dict[str, object]:
    """Điểm = tổng (giá trị TF-IDF x hệ số) trên các đặc trưng có trong câu, cộng hệ số chặn b."""
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = tfidf.transform([text]).toarray()[0]
    names = tfidf.get_feature_names_out()
    coef = clf.coef_[0]
    parts = sorted([(str(names[j]), float(x[j]), float(coef[j])) for j in np.nonzero(x)[0]],
                   key=lambda r: (-abs(r[1] * r[2]), r[0]))
    total = float(sum(v * w for _, v, w in parts))
    b = float(clf.intercept_[0])
    return {"parts": parts, "total": total, "b": b, "score": float(pipe.decision_function([text])[0]),
            "unseen": [w for w in text.split() if w not in tfidf.vocabulary_]}


# === SNIPPET: challenge_audit | Tám câu tự viết chưa có trong tập dữ liệu ===
def unseen_vietnamese_challenge_set() -> tuple[list[str], np.ndarray]:
    """Câu mới viết cho bài học: khen chê lẫn lộn, có 'nhung' (nhưng) và phủ định."""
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
    texts = [s[0].lower() for s in samples]
    labels = np.array([s[1] for s in samples], dtype=np.int64)
    return texts, labels


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    df = load_reviews()
    unique_df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    print("=== 1. Chia ngẫu nhiên trên 300 dòng ===")
    naive = naive_split_scores(df)
    print(f"Câu có ở cả hai tập (seed 42): {naive['overlap_seed42']}/{len(unique_df)}")
    print(f"50 lần chia: độ chính xác thấp nhất {min(naive['accs']):.3f}")

    print("\n=== 2. Trên 28 câu khác nhau ===")
    print("Để riêng từng câu (leave-one-out):")
    for name, correct in leave_one_out_correct(unique_df).items():
        print(f"  {name:<20}{correct}/{len(unique_df)}")
    accs = grouped_split_scores(unique_df)
    q = np.percentile(accs, [0, 50, 100])
    print("200 lần chia 21 câu học, 7 câu kiểm tra:")
    print(f"  thấp nhất {q[0]:.3f}, giữa {q[1]:.3f}, cao nhất {q[2]:.3f}")

    print("\n=== 3. Mô hình học từ nào ===")
    pipe = build_sentiment_pipelines()["LogisticRegression"].fit(unique_df["text"], unique_df["sentiment"])
    neg, pos = top_weights(pipe)
    print("kéo về chê:", ", ".join(f"{w} {c:.3f}" for w, c in neg[:3]))
    print("  " + ", ".join(f"{w} {c:.3f}" for w, c in neg[3:]))
    print("kéo về khen:", ", ".join(f"{w} {c:.3f}" for w, c in pos[:3]))
    print("  " + ", ".join(f"{w} {c:.3f}" for w, c in pos[3:]))

    print("\n=== 4. Điểm của một câu ===")
    sent = "giao hang nhanh nhung san pham ben trong bi loi nang"
    ex = explain_score(pipe, sent)
    for w, v, c in ex["parts"][:4]:
        print(f"{w:<7}{v:.3f} x {c:>6.3f} = {v * c:>6.3f}")
    rest = sum(v * c for _, v, c in ex["parts"][4:])
    print(f"{len(ex['parts']) - 4} đặc trưng còn lại: {rest:.3f}")
    print(f"Tổng {ex['total']:.3f}, cộng b {ex['b']:.3f}: {ex['score']:.3f}")
    print(f"Xác suất khen: {1 / (1 + np.exp(-ex['score'])):.3f}")
    print("Không có trong từ điển:", ", ".join(ex["unseen"]))

    print("\n=== 5. Tám câu tự viết ===")
    texts, labels = unseen_vietnamese_challenge_set()
    pred = pipe.predict(texts)
    print(f"Đúng {int((pred == labels).sum())}/{len(labels)}")
    print("Ma trận nhầm lẫn:", confusion_matrix(labels, pred).tolist())
    for text, gold, p in zip(texts, labels, pred):
        if gold != p:
            print(f"  nhãn {gold}, đoán {p}: {text}")


if __name__ == "__main__":
    main()
