"""NLP-01: Tiền xử lý văn bản và tiếng Việt thực chiến trên product_reviews_vi.csv."""

from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import pandas as pd

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "product_reviews_vi.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/product_reviews_vi.csv"


# === SNIPPET: unicode_norm | Chuẩn hóa Unicode NFC và làm sạch regex (HTML, URL, khoảng trắng) ===
def inspect_unicode_forms(text: str) -> dict[str, object]:
    """So sánh biểu diễn NFC (tổ hợp sẵn) và NFD (tách rời dấu) của chuỗi tiếng Việt."""
    nfc_text = unicodedata.normalize("NFC", text)
    nfd_text = unicodedata.normalize("NFD", text)
    return {
        "nfc_len": len(nfc_text),
        "nfd_len": len(nfd_text),
        "equal_raw": nfc_text == nfd_text,
        "equal_after_nfc": unicodedata.normalize("NFC", nfd_text) == nfc_text,
        "nfc_codepoints": [f"U+{ord(ch):04X}" for ch in nfc_text],
        "nfd_codepoints": [f"U+{ord(ch):04X}" for ch in nfd_text],
    }


def clean_vietnamese_text(text: str, lowercase: bool = True) -> str:
    """Chuẩn hóa Unicode NFC, gỡ thẻ HTML/URL, tách dấu câu nhẹ và gom khoảng trắng."""
    cleaned = unicodedata.normalize("NFC", str(text))
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    if lowercase:
        cleaned = cleaned.lower()
    cleaned = re.sub(r"([.,!?;:()\"'])", r" \1 ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# === SNIPPET: segmentation_stopwords | Tách từ ghép Longest Matching và lọc Stopword giữ từ phủ định ===
VIETNAMESE_COMPOUND_LEXICON: set[str] = {
    "giao hang", "giao hàng", "dong goi", "đóng gói", "san pham", "sản phẩm",
    "chat luong", "chất lượng", "bao hanh", "bảo hành", "nhan vien", "nhân viên",
    "ban phim", "bàn phím", "tai nghe", "dong ho", "đồng hồ", "thong minh", "thông minh",
    "noi chien", "nồi chiên", "khong dau", "không dầu", "dieu khien", "điều khiển",
    "tu xa", "từ xa", "phu kien", "phụ kiện", "hoc may", "học máy", "sinh vien", "sinh viên",
    "xu ly ngon ngu tu nhien", "xử lý ngôn ngữ tự nhiên", "that vong", "thất vọng",
    "nhiet tinh", "nhiệt tình", "doi tra", "đổi trả", "khach hang", "khách hàng",
}

# Tuyệt đối không đưa từ phủ định ("khong", "không", "chua", "chưa", "nhung", "nhưng") vào stopword cảm xúc!
SAFE_VIETNAMESE_STOPWORDS: set[str] = {
    "va", "và", "la", "là", "cua", "của", "cho", "voi", "với",
    "khi", "sau", "nay", "này", "da", "đã", "bi", "bị", "thi", "thì",
}


def longest_matching_segment(
    syllables: list[str],
    lexicon: set[str] | None = None,
    max_ngram: int = 6,
) -> list[str]:
    """Tách từ ghép tiếng Việt từ trái sang phải theo độ dài cụm lớn nhất khớp từ điển."""
    if lexicon is None:
        lexicon = VIETNAMESE_COMPOUND_LEXICON
    norm_lex = {unicodedata.normalize("NFC", item).strip().lower() for item in lexicon}
    tokens: list[str] = []
    idx, n = 0, len(syllables)
    while idx < n:
        matched = False
        upper = min(max_ngram, n - idx)
        for length in range(upper, 1, -1):
            candidate = " ".join(syllables[idx : idx + length])
            if candidate in norm_lex:
                tokens.append("_".join(syllables[idx : idx + length]))
                idx += length
                matched = True
                break
        if not matched:
            tokens.append(syllables[idx])
            idx += 1
    return tokens


def preprocess_for_sentiment(
    text: str,
    remove_stopwords: bool = True,
    keep_punctuation: bool = False,
) -> list[str]:
    """Chuỗi tiền xử lý thực chiến cho bài toán cảm xúc, bảo toàn từ phủ định."""
    cleaned = clean_vietnamese_text(text, lowercase=True)
    if not cleaned:
        return []
    raw_tokens = cleaned.split(" ")
    if not keep_punctuation:
        raw_tokens = [tok for tok in raw_tokens if tok not in {".", ",", "!", "?", ";", ":", "(", ")", '"', "'"}]
    segmented = longest_matching_segment(raw_tokens)
    if remove_stopwords:
        segmented = [tok for tok in segmented if tok not in SAFE_VIETNAMESE_STOPWORDS]
    return segmented


# === SNIPPET: vocab_audit | Tạo từ điển chỉ trên Train và kiểm tra chất lượng product_reviews_vi.csv ===
class TextTokenizer:
    """Bộ mã hóa chuỗi token sang ID cố định độ dài, fit duy nhất trên tập train."""

    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"

    def __init__(self, min_freq: int = 1, max_len: int = 16) -> None:
        self.min_freq = min_freq
        self.max_len = max_len
        self.token_to_id_: dict[str, int] = {}

    def fit(self, tokenized_corpus: list[list[str]]) -> "TextTokenizer":
        counts: Counter[str] = Counter()
        for toks in tokenized_corpus:
            counts.update(toks)
        self.token_to_id_ = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        for tok in sorted([t for t, f in counts.items() if f >= self.min_freq], key=lambda t: (-counts[t], t)):
            self.token_to_id_[tok] = len(self.token_to_id_)
        return self

    def encode(self, tokens: list[str]) -> list[int]:
        unk_id = self.token_to_id_[self.UNK_TOKEN]
        pad_id = self.token_to_id_[self.PAD_TOKEN]
        ids = [self.token_to_id_.get(tok, unk_id) for tok in tokens[: self.max_len]]
        ids.extend([pad_id] * max(0, self.max_len - len(ids)))
        return ids


def main() -> None:
    print("=== 1. Kiểm tra Unicode NFC vs NFD cho tiếng Việt ===")
    u_report = inspect_unicode_forms("tiếng")
    print(f"NFC len={u_report['nfc_len']}, NFD len={u_report['nfd_len']}, equal_raw={u_report['equal_raw']}, after_nfc={u_report['equal_after_nfc']}")

    noisy_nfd = unicodedata.normalize("NFD", "<b>Giao   hàng quá chậm</b> tại https://shop.vn,   rất thất vọng!!")
    print("Chuỗi nhiễu NFD -> Token sạch:", preprocess_for_sentiment(noisy_nfd))

    # Chứng minh sai lầm nếu xóa nhầm từ phủ định khỏi câu cảm xúc
    neg_review = "Nhan tin hoi bao hanh khong thay phan hoi, rat that vong"
    naive_bad_stops = SAFE_VIETNAMESE_STOPWORDS | {"khong", "không"}
    toks_safe = preprocess_for_sentiment(neg_review, remove_stopwords=True)
    toks_broken = [t for t in preprocess_for_sentiment(neg_review, remove_stopwords=False) if t not in naive_bad_stops]
    print("\n=== 2. Bẫy Stopword làm mất tín hiệu phủ định ===")
    print("Giữ từ phủ định ('khong'):", toks_safe)
    print("Xóa nhầm 'khong' (NGUY HIỂM):", toks_broken)

    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    unique_count = int(df["text"].nunique())
    dup_count = int(df.duplicated(subset=["text"]).sum())
    print("\n=== 3. Kiểm tra chất lượng datasets/product_reviews_vi.csv ===")
    print(f"Shape: {df.shape} | Nulls: {int(df.isna().sum().sum())} | Câu duy nhất: {unique_count} | Trùng lặp mẫu: {dup_count}")

    unique_df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    tokenized_unique = [preprocess_for_sentiment(t) for t in unique_df["text"]]
    lengths = [len(toks) for toks in tokenized_unique]
    tokenizer = TextTokenizer(min_freq=1, max_len=14).fit(tokenized_unique[:20])
    sample_ids = tokenizer.encode(tokenized_unique[21])
    print(f"Độ dài token trung bình (28 câu duy nhất): {sum(lengths)/len(lengths):.2f} (min={min(lengths)}, max={max(lengths)})")
    print(f"Kích thước từ điển fit trên 20 câu đầu: |V| = {len(tokenizer.token_to_id_)}")
    print("Ví dụ câu test [21]:", tokenized_unique[21], "-> IDs:", sample_ids)

    freq_all = Counter(tok for toks in tokenized_unique for tok in toks)
    top10 = freq_all.most_common(10)
    print("Top 10 token xuất hiện nhiều nhất:", top10)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh([k for k, _ in reversed(top10)], [v for _, v in reversed(top10)], color="#2563eb")
    ax.set_xlabel("Tần suất trên 28 câu mẫu duy nhất")
    ax.set_title("Top 10 từ/cụm từ sau tách ghép & giữ phủ định")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
