"""Lời giải đầy đủ cho bài tập NLP-01: Tiền xử lý văn bản và tiếng Việt thực chiến."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

LOCAL_CSV = Path("datasets/product_reviews_vi.csv")
RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"

MULTIWORDS = {"giao hàng", "thất vọng", "bảo hành", "đóng gói"}
STOPWORDS = {"tại", "thì", "là", "và", "không", "rất"}
NEGATIONS = {"không", "khong", "chưa", "chẳng", "ít"}


def clean_vietnamese_text(text: str) -> str:
    txt = unicodedata.normalize("NFC", text)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"https?://\S+", " ", txt)
    txt = re.sub(r"[!?.,:;\"'()\[\]{}]+", " ", txt.lower())
    return re.sub(r"\s+", " ", txt).strip()


def preprocess_tokens(text: str) -> list[str]:
    words = clean_vietnamese_text(text).split()
    segmented: list[str] = []
    i = 0
    while i < len(words):
        if i + 1 < len(words) and f"{words[i]} {words[i + 1]}" in MULTIWORDS:
            segmented.append(f"{words[i]}_{words[i + 1]}")
            i += 2
        else:
            segmented.append(words[i])
            i += 1
    effective_stop = STOPWORDS - NEGATIONS
    return [w for w in segmented if w not in effective_stop]


class TextTokenizer:
    def __init__(self) -> None:
        self.word2id: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}

    def fit(self, train_texts: list[str]) -> "TextTokenizer":
        for text in train_texts:
            for tok in preprocess_tokens(text):
                if tok not in self.word2id:
                    self.word2id[tok] = len(self.word2id)
        return self

    def encode(self, text: str, max_len: int = 14) -> list[int]:
        ids = [self.word2id.get(tok, 1) for tok in preprocess_tokens(text)[:max_len]]
        return ids + [0] * (max_len - len(ids))


def encode_batch(texts: list[str], tokenizer: TextTokenizer, max_len: int = 14) -> tuple[np.ndarray, np.ndarray]:
    input_ids = np.zeros((len(texts), max_len), dtype=np.int64)
    attention_mask = np.zeros((len(texts), max_len), dtype=np.int64)
    for row_idx, text in enumerate(texts):
        toks = preprocess_tokens(text)[:max_len]
        for col_idx, tok in enumerate(toks):
            input_ids[row_idx, col_idx] = tokenizer.word2id.get(tok, 1)
            attention_mask[row_idx, col_idx] = 1
    return input_ids, attention_mask


def main() -> None:
    cleaned = clean_vietnamese_text("<b>Hòa</b> mạng chậm quá https://example.com   !!!")
    assert cleaned == "hòa mạng chậm quá"
    print("Ex1 cleaned:", repr(cleaned))

    toks = preprocess_tokens("giao hàng chậm tại không thấy phản hồi rất thất vọng")
    assert "không" in toks and "giao_hàng" in toks
    print("Ex2 tokens:", toks)

    tz = TextTokenizer().fit(["giao hang nhanh"])
    encoded = tz.encode("giao hang sieu_toc", max_len=6)
    assert encoded == [2, 3, 1, 0, 0, 0]
    print("Ex3 encoded OOV->1, PAD->0:", encoded)

    df = pd.read_csv(LOCAL_CSV if LOCAL_CSV.exists() else RAW_URL)
    uniq = df.drop_duplicates(subset=["text"])
    all_toks = [t for txt in uniq["text"] for t in preprocess_tokens(str(txt))]
    avg_len = sum(len(preprocess_tokens(str(txt))) for txt in uniq["text"]) / len(uniq)
    top5 = Counter(all_toks).most_common(5)
    print(f"Ex4 shape={df.shape} | nulls={int(df.isna().sum().sum())} | unique={len(uniq)} | avg_len={avg_len:.2f} | top5={top5}")

    ids, mask = encode_batch(["giao hang nhanh", "san pham dung tot khong loi"], tz, max_len=10)
    assert ids.shape == (2, 10) and mask.sum(axis=1).tolist() == [3, 6]
    print("Ex5 batch shape=", ids.shape, "mask_sums=", mask.sum(axis=1).tolist())


if __name__ == "__main__":
    main()
