"""NLP-01: Tiền xử lý văn bản tiếng Việt: NFC, làm sạch, ghép từ, stopword và từ điển chỉ học trên tập huấn luyện."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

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


# === SNIPPET: segmentation_stopwords | Tách từ ghép Longest Matching và lọc stopword giữ từ phủ định ===
VIETNAMESE_COMPOUND_LEXICON: set[str] = {
    "giao hang", "giao hàng", "dong goi", "đóng gói", "san pham", "sản phẩm",
    "chat luong", "chất lượng", "bao hanh", "bảo hành", "nhan vien", "nhân viên",
    "ban phim", "bàn phím", "tai nghe", "dong ho", "đồng hồ", "thong minh", "thông minh",
    "noi chien", "nồi chiên", "khong dau", "không dầu", "dieu khien", "điều khiển",
    "tu xa", "từ xa", "phu kien", "phụ kiện", "hoc may", "học máy", "sinh vien", "sinh viên",
    "xu ly ngon ngu tu nhien", "xử lý ngôn ngữ tự nhiên", "that vong", "thất vọng",
    "nhiet tinh", "nhiệt tình", "doi tra", "đổi trả", "khach hang", "khách hàng",
}

# Không đưa từ phủ định ("khong", "không", "chua", "chưa") vào stopword của bài toán cảm xúc.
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
    """Chuỗi tiền xử lý cho bài toán cảm xúc, bảo toàn từ phủ định."""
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


# === SNIPPET: normalize_steps | Một câu qua từng bước và số từ khác nhau sau mỗi bước ===
# 12 câu đánh giá tự viết cho bài học. Các câu ở NFD_ROWS được đưa sang dạng tách dấu (NFD),
# giống văn bản lấy từ một bộ gõ đặt chế độ Unicode tổ hợp.
SAMPLE_REVIEWS: list[str] = [
    "Giao hàng chậm, hộp bị móp.",
    "<b>Giao hàng</b> nhanh, đóng gói cẩn thận!",
    "GIAO HÀNG CHẬM quá, không thấy ai gọi lại",
    "Sản phẩm tốt, giao hàng nhanh. Xem thêm https://shop.vn/sp1",
    "Hàng không giống ảnh, chất lượng kém!!",
    "Nhân viên tư vấn nhiệt tình, đổi trả nhanh",
    "Pin yếu, sạc không vào điện sau một tuần",
    "<i>Chất lượng</i> tốt so với giá",
    "Đóng gói cẩn thận, sản phẩm đúng mô tả",
    "Tai nghe không dây, âm thanh rõ, pin trâu",
    "Giao hàng chậm, nhân viên không nhiệt tình. www.shop.vn",
    "Sản phẩm đúng mô tả, giao hàng nhanh!",
]
NFD_ROWS: set[int] = {2, 5, 8, 10}


def sample_reviews() -> list[str]:
    """12 câu mẫu, trong đó các dòng NFD_ROWS ở dạng tách dấu."""
    return [unicodedata.normalize("NFD", t) if i in NFD_ROWS else t for i, t in enumerate(SAMPLE_REVIEWS)]


def normalization_steps(text: str) -> list[tuple[str, str]]:
    """Trả về chuỗi sau từng bước: gốc, NFC, bỏ thẻ và URL, chữ thường, bỏ dấu câu."""
    steps = [("tách theo dấu cách", text)]
    text = unicodedata.normalize("NFC", text)
    steps.append(("+ NFC", text))
    text = re.sub(r"<[^>]+>|https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    steps.append(("+ bỏ thẻ, URL", text))
    text = text.lower()
    steps.append(("+ chữ thường", text))
    text = re.sub(r"[.,!?;:()\"']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    steps.append(("+ bỏ dấu câu", text))
    return steps


def vocab_after_steps(texts: list[str]) -> list[tuple[str, int, int]]:
    """Số từ khác nhau và tổng số token của cả tập sau mỗi bước."""
    per_text = [normalization_steps(t) for t in texts]
    rows = []
    for k, (name, _) in enumerate(per_text[0]):
        tokens = [tok for steps in per_text for tok in steps[k][1].split()]
        rows.append((name, len(set(tokens)), len(tokens)))
    return rows


# === SNIPPET: vocab_audit | Từ điển chỉ học trên tập huấn luyện và kiểm tra product_reviews_vi.csv ===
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


def load_reviews() -> pd.DataFrame:
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    return pd.read_csv(source)


def word_contexts(texts: list[str], word: str) -> Counter[str]:
    """Đếm các cặp hai âm tiết chứa `word` (từ đứng trước hoặc sau nó)."""
    found: Counter[str] = Counter()
    for t in texts:
        toks = re.sub(r"[.,!?]", " ", t.lower()).split()
        for i, tok in enumerate(toks):
            if tok != word:
                continue
            if i + 1 < len(toks):
                found[f"{tok} {toks[i + 1]}"] += 1
            else:
                found[f"{toks[i - 1]} {tok}"] += 1
    return found


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    print("=== 1. Một chữ, hai cách lưu ===")
    e = inspect_unicode_forms("ế")
    print("'ế' NFC:", " ".join(e["nfc_codepoints"]))
    print("'ế' NFD:", " ".join(e["nfd_codepoints"]))
    t = inspect_unicode_forms("tiếng")
    print(f"'tiếng': NFC {t['nfc_len']}, NFD {t['nfd_len']} code point")
    print("So sánh thẳng:", t["equal_raw"])
    print("Sau khi cùng về NFC:", t["equal_after_nfc"])
    v = inspect_unicode_forms("Việt")
    print(f"'Việt': NFC {v['nfc_len']}, NFD {v['nfd_len']} code point")
    print("'ệ' NFD:", " ".join(inspect_unicode_forms("ệ")["nfd_codepoints"]))
    same = unicodedata.normalize("NFC", "hoà") == unicodedata.normalize("NFC", "hòa")
    print("'hoà' và 'hòa' sau NFC:", same)

    print("\n=== 2. Một câu qua từng bước ===")
    raw = unicodedata.normalize("NFD", "<b>Giao hàng</b> CHẬM quá!! http://x.vn")
    steps = normalization_steps(raw)
    print(f"gốc (NFD): {len(steps[0][1])} code point")
    print(f"sau NFC: {len(steps[1][1])} code point")
    for name, text in steps[2:]:
        print(f"{name.lstrip('+ ')}: {text}")
    print("ghép từ:", " ".join(longest_matching_segment(steps[-1][1].split())))

    print("\n=== 3. Số từ khác nhau trên 12 câu ===")
    reviews = sample_reviews()
    print(f"{'bước':<20}{'khác':>5}{'tổng':>6}")
    for name, n_types, n_tokens in vocab_after_steps(reviews):
        print(f"{name:<20}{n_types:>5}{n_tokens:>6}")
    forms = sorted({tok for r in reviews for tok in r.split()
                    if re.sub(r"[.,!?]", "", unicodedata.normalize("NFC", tok)).lower() == "chậm"},
                   key=lambda s: (len(s), s))
    print(f"'chậm' viết {len(forms)} kiểu trước NFC:")
    for f in forms:
        print(f"  {f!r} {len(f)} code point")

    print("\n=== 4. Ghép từ ghép bằng từ điển ===")
    syl = "nhân viên tư vấn nhiệt tình".split()
    print(" ".join(longest_matching_segment(syl)))
    tricky = "học sinh học sinh học".split()
    print(" ".join(longest_matching_segment(tricky, {"học sinh", "sinh học"})))

    print("\n=== 5. Bỏ 'không' như một stopword ===")
    sentence = "hàng không giống ảnh"
    print("giữ 'không':", sentence)
    print("bỏ 'không':", " ".join(w for w in sentence.split() if w != "không"))

    print("\n=== 6. datasets/product_reviews_vi.csv ===")
    df = load_reviews()
    unique_df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"{len(df)} dòng, {len(unique_df)} câu khác nhau")
    has_khong = unique_df[unique_df["text"].str.lower().str.contains(r"\bkhong\b")]
    neg = int((has_khong["sentiment"] == 0).sum())
    print(f"'khong' có trong {len(has_khong)} câu:")
    print(f"  {neg} câu chê, {len(has_khong) - neg} câu khen")
    pos_pairs = word_contexts(has_khong[has_khong["sentiment"] == 1]["text"].tolist(), "khong")
    print("  câu khen:", ", ".join(sorted(pos_pairs)))
    dung = word_contexts(unique_df["text"].tolist(), "dung")
    print(f"'dung' xuất hiện {sum(dung.values())} lần:")
    pairs = [f"{k} {c}" for k, c in sorted(dung.items(), key=lambda kv: (-kv[1], kv[0]))]
    print("  " + ", ".join(pairs[:3]))
    print("  " + ", ".join(pairs[3:]))

    tokenized = [preprocess_for_sentiment(t) for t in unique_df["text"]]
    train, test = tokenized[:20], tokenized[20:]
    tokenizer = TextTokenizer(min_freq=1, max_len=10).fit(train)
    test_tokens = [tok for toks in test for tok in toks]
    unseen = sum(tok not in tokenizer.token_to_id_ for tok in test_tokens)
    print(f"Từ điển học trên 20 câu: {len(tokenizer.token_to_id_)} mục")
    print(f"8 câu còn lại: {unseen}/{len(test_tokens)} token chưa gặp")
    k = max(range(len(test)), key=lambda i: (sum(t not in tokenizer.token_to_id_ for t in test[i]), -i))
    print(" ".join(test[k]))
    print(tokenizer.encode(test[k]))


if __name__ == "__main__":
    main()
