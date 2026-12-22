"""NLP-12: Dự án NLP hoàn chỉnh tiếng Việt trên product_reviews_vi.csv.

Đi đủ các bước của một dự án: kiểm tra dữ liệu, đánh giá trung thực, phân tích lỗi, lưu pipeline,
và một tính năng dùng được ngay (tìm phản hồi giống nhất).
"""

from __future__ import annotations

import re
import tempfile
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


# === SNIPPET: vi_preprocessor | Tiền xử lý tiếng Việt: NFC, chữ thường, bỏ HTML, URL và dấu câu ===
def preprocess_vietnamese_review(text: str) -> str:
    """Chuẩn hóa Unicode NFC, gỡ HTML/URL, bỏ dấu câu và khoảng trắng thừa."""
    nfc = unicodedata.normalize("NFC", str(text)).lower()
    nfc = re.sub(r"<[^>]+>|https?://\S+", " ", nfc)
    nfc = re.sub(r"[^\w\s]", " ", nfc, flags=re.UNICODE)
    return re.sub(r"\s+", " ", nfc).strip()


# === SNIPPET: audit_groups | Kiểm tra dữ liệu: câu lặp và nhóm câu gần trùng ===
def load_reviews() -> pd.DataFrame:
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    return pd.read_csv(source)


def near_duplicate_groups(texts: list[str], threshold: float = 0.5) -> list[int]:
    """Gom hai câu vào một nhóm khi tỉ lệ từ chung (Jaccard) của chúng từ ngưỡng trở lên."""
    word_sets = [set(preprocess_vietnamese_review(t).split()) for t in texts]
    parent = list(range(len(texts)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            jac = len(word_sets[i] & word_sets[j]) / len(word_sets[i] | word_sets[j])
            if jac >= threshold:
                parent[root(j)] = root(i)
    roots = [root(i) for i in range(len(texts))]
    order = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [order[r] for r in roots]


# === SNIPPET: grouped_eval | Pipeline TF-IDF + LogReg, chấm bằng cách để riêng cả nhóm ===
def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=preprocess_vietnamese_review, ngram_range=(1, 2),
                                      sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=SEED)),
        ]
    )


def grouped_holdout_probs(texts: list[str], labels: np.ndarray, groups: list[int]) -> np.ndarray:
    """Với mỗi nhóm: học trên các nhóm còn lại, ghi P(khen) cho mọi câu của nhóm bị để riêng."""
    probs = np.zeros(len(texts))
    g = np.asarray(groups)
    for grp in sorted(set(groups)):
        test = np.where(g == grp)[0]
        train = np.where(g != grp)[0]
        pipe = make_pipeline().fit([texts[i] for i in train], labels[train])
        probs[test] = pipe.predict_proba([texts[i] for i in test])[:, 1]
    return probs


def word_contributions(pipe: Pipeline, text: str, top: int = 3) -> list[tuple[str, float]]:
    """Đóng góp của từng đặc trưng vào logit của lớp khen: giá trị TF-IDF nhân hệ số."""
    vec = pipe.named_steps["tfidf"].transform([text]).toarray()[0]
    coef = pipe.named_steps["clf"].coef_[0]
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    contrib = vec * coef
    idx = np.argsort(-np.abs(contrib))[:top]
    return [(str(names[i]), float(contrib[i])) for i in idx if vec[i] > 0]


# === SNIPPET: challenge_save_search | Câu thử mới, lưu và nạp lại pipeline, tìm phản hồi giống nhất ===
CHALLENGE = [
    ("Giao hang nhanh nhung san pham bi loi nut nguon", 0),
    ("Khong he ben nhu quang cao, dung hai ngay da hong", 0),
    ("Vai dep nhung form bi chat va nhan nhieu", 0),
    ("Nhan tin hoi bao hanh khong thay tra loi, that vong", 0),
    ("Hop hoi mop ben ngoai nhung may chay em va ben", 1),
    ("Giao hoi cham mot chut nhung nhan vien tu van nhiet tinh", 1),
    ("Tai nghe am thanh ro net, pin trau ca tuan", 1),
    ("Gia hop ly, dong goi can than, dung rat ung y", 1),
    ("Giao hàng nhanh, đóng gói cẩn thận", 1),
    ("San pham khong loi, dung rat on", 1),
    ("Khong hai long chut nao", 0),
    ("Pin khong trau nhu quang cao", 0),
    ("Tam on, khong co gi dac biet", 0),
    ("Shop giao thieu hang, goi mai khong ai nghe", 0),
]


def save_and_reload(pipe: Pipeline, query: str) -> tuple[float, float]:
    """Lưu cả pipeline (tiền xử lý, TF-IDF, mô hình) rồi nạp lại và chấm cùng một câu."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "sentiment_vi_pipeline.joblib"
        joblib.dump({"pipeline": pipe, "version": "1.0"}, path)
        loaded = joblib.load(path)["pipeline"]
    return float(pipe.predict_proba([query])[0, 1]), float(loaded.predict_proba([query])[0, 1])


def similar_reviews(pipe: Pipeline, texts: list[str], query: str, k: int = 2) -> list[tuple[float, str]]:
    tfidf = pipe.named_steps["tfidf"]
    sims = cosine_similarity(tfidf.transform([query]), tfidf.transform(texts)).ravel()
    return [(float(sims[i]), texts[i]) for i in np.argsort(-sims, kind="stable")[:k]]


def run_project() -> dict[str, object]:
    df = load_reviews()
    uniq = df.drop_duplicates("text").reset_index(drop=True)
    texts = uniq["text"].tolist()
    labels = uniq["sentiment"].to_numpy()
    groups = near_duplicate_groups(texts)
    holdout = grouped_holdout_probs(texts, labels, groups)
    final = make_pipeline().fit(texts, labels)
    ch_texts = [t for t, _ in CHALLENGE]
    ch_labels = np.array([y for _, y in CHALLENGE])
    ch_probs = final.predict_proba(ch_texts)[:, 1]
    return {"df": df, "texts": texts, "labels": labels, "groups": groups, "holdout": holdout,
            "final": final, "ch_texts": ch_texts, "ch_labels": ch_labels, "ch_probs": ch_probs}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    r = run_project()
    df, texts, labels, groups = r["df"], r["texts"], r["labels"], r["groups"]
    n = len(texts)
    sizes = pd.Series(groups).value_counts()
    print("=== 1. Kiểm tra dữ liệu ===")
    print(f"{len(df)} dòng, {n} câu khác nhau, {len(sizes)} nhóm")
    print(f"Số lần lặp mỗi câu: {sorted(set(df['text'].value_counts()))}")
    print(f"Nhóm 3 câu gần trùng: {int((sizes == 3).sum())}")
    print(f"Khen/chê theo câu: {int(labels.sum())}/{n - int(labels.sum())}")
    big = int(sizes.index[0])
    for i in [i for i in range(n) if groups[i] == big]:
        print(f"  {texts[i]}")

    holdout = r["holdout"]
    pred = (holdout >= 0.5).astype(int)
    print("\n=== 2. Để riêng cả nhóm, đoán từng câu ===")
    print(f"Luôn đoán khen:  {int(labels.sum())}/{n}")
    print(f"TF-IDF + LogReg: {int((pred == labels).sum())}/{n}")
    print(f"P(khen) từ {holdout.min():.2f} đến {holdout.max():.2f}")

    print("\n=== 3. Vì sao sai: một câu chê ===")
    i = texts.index("San pham de hong, dung hai ngay da loi va nong may")
    g = np.asarray(groups)
    train = np.where(g != groups[i])[0]
    pipe = make_pipeline().fit([texts[j] for j in train], labels[train])
    print(f"{texts[i]}")
    n_pos = int(labels[train].sum())
    print(f"Câu học: {n_pos} khen, {len(train) - n_pos} chê")
    intercept = float(pipe.named_steps["clf"].intercept_[0])
    top = word_contributions(pipe, texts[i])
    vec = pipe.named_steps["tfidf"].transform([texts[i]]).toarray()[0]
    total = float(vec @ pipe.named_steps["clf"].coef_[0])
    print(f"hệ số chặn:          {intercept:+.2f}")
    for name, c in top:
        print(f"{name + ':':20} {c:+.2f}")
    print(f"các đặc trưng khác:  {total - sum(c for _, c in top):+.2f}")
    print(f"logit {intercept + total:.2f} -> P(khen) {holdout[i]:.2f}")
    shared = [texts[j] for j in train if "san pham" in preprocess_vietnamese_review(texts[j])]
    print(f"Câu học có 'san pham': {len(shared)}, đều "
          + ("khen" if all(labels[texts.index(t)] == 1 for t in shared) else "lẫn hai nhãn"))

    ch_probs, ch_labels = r["ch_probs"], r["ch_labels"]
    ch_pred = (ch_probs >= 0.5).astype(int)
    print(f"\n=== 4. {len(ch_labels)} câu thử mới, học trên cả {n} câu ===")
    print(f"Luôn đoán khen: {int(ch_labels.sum())}/{len(ch_labels)}")
    print(f"TF-IDF + LogReg: {int((ch_pred == ch_labels).sum())}/{len(ch_labels)}")
    print(f"P(khen) từ {ch_probs.min():.2f} đến {ch_probs.max():.2f}")
    for t, y, p in zip(r["ch_texts"], ch_labels, ch_probs):
        if (p >= 0.5) != (y == 1):
            print(f"  sai: {p:.3f} {t}")

    print("\n=== 5. Lưu và nạp lại pipeline ===")
    raw_nfd = unicodedata.normalize("NFD", "Giao hàng chậm, thiếu phụ kiện!")
    same = preprocess_vietnamese_review(raw_nfd) == preprocess_vietnamese_review("giao hàng chậm thiếu phụ kiện")
    print(f"Câu NFD sau tiền xử lý giống câu NFC: {same}")
    p_before, p_after = save_and_reload(r["final"], raw_nfd)
    print(f"P(khen) trước và sau khi nạp: {p_before:.3f} {p_after:.3f}")

    print("\n=== 6. Tìm phản hồi giống nhất ===")
    for score, text in similar_reviews(r["final"], texts, "Pin nhanh het va sac khong vao"):
        print(f"{score:.2f} {text}")


if __name__ == "__main__":
    main()
