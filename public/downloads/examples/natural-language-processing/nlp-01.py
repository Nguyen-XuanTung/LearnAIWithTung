"""NLP-01: Biểu diễn và tiền xử lý văn bản tiếng Việt."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter


# === SNIPPET: unicode_norm | Chuẩn hóa Unicode NFC và NFD cho tiếng Việt ===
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


def normalize_vietnamese_unicode(text: str) -> str:
    """Chuẩn hóa toàn bộ văn bản về chuẩn NFC và gom khoảng trắng thừa."""
    nfc = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", nfc).strip()


# === SNIPPET: vietnamese_segment | Làm sạch và tách từ ghép tiếng Việt bằng Longest Matching ===
VIETNAMESE_COMPOUND_LEXICON: set[str] = {
    "học máy",
    "sinh viên",
    "trí tuệ nhân tạo",
    "xử lý ngôn ngữ tự nhiên",
    "ngôn ngữ tự nhiên",
    "nghiên cứu",
    "khoa học dữ liệu",
    "dữ liệu",
    "hệ thống",
    "văn bản",
    "tiếng việt",
    "mạng nơ ron",
    "mạng nơ-ron",
    "thực hành",
    "bài tập",
    "đại học",
    "công nghệ thông tin",
}


def clean_text(text: str, lowercase: bool = True) -> list[str]:
    """Chuẩn hóa NFC, xử lý dấu câu cơ bản và tách thành các âm tiết."""
    normalized = normalize_vietnamese_unicode(text)
    if lowercase:
        normalized = normalized.lower()
    # Tách dấu câu phổ biến thành token riêng nhưng giữ lại dấu gạch nối trong từ như nơ-ron
    normalized = re.sub(r"([.,!?;:()\"'])", r" \1 ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return []
    return normalized.split(" ")


def longest_matching_segment(
    syllables: list[str],
    lexicon: set[str] | None = None,
    max_ngram: int = 6,
) -> list[str]:
    """Tách từ ghép tiếng Việt theo thuật toán khớp dài nhất từ trái sang phải."""
    if lexicon is None:
        lexicon = VIETNAMESE_COMPOUND_LEXICON
    norm_lexicon = {unicodedata.normalize("NFC", item).strip().lower() for item in lexicon}
    tokens: list[str] = []
    n = len(syllables)
    idx = 0
    while idx < n:
        matched = False
        upper = min(max_ngram, n - idx)
        for length in range(upper, 1, -1):
            candidate = " ".join(syllables[idx : idx + length])
            if candidate in norm_lexicon:
                tokens.append("_".join(syllables[idx : idx + length]))
                idx += length
                matched = True
                break
        if not matched:
            tokens.append(syllables[idx])
            idx += 1
    return tokens


# === SNIPPET: vocab_encode | Xây dựng từ điển và mã hóa chuỗi sang chỉ số ===
class TextTokenizer:
    """Bộ mã hóa từ văn bản tiếng Việt sang chuỗi chỉ số nguyên có độ dài cố định."""

    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"

    def __init__(self, min_freq: int = 1, max_len: int = 8) -> None:
        if min_freq < 1:
            raise ValueError("min_freq phải lớn hơn hoặc bằng 1.")
        if max_len < 1:
            raise ValueError("max_len phải lớn hơn hoặc bằng 1.")
        self.min_freq = min_freq
        self.max_len = max_len
        self.token_to_id_: dict[str, int] = {}
        self.id_to_token_: dict[int, str] = {}

    def fit(self, tokenized_corpus: list[list[str]]) -> "TextTokenizer":
        """Xây dựng từ điển chỉ từ tập huấn luyện."""
        counts: Counter[str] = Counter()
        for tokens in tokenized_corpus:
            counts.update(tokens)

        self.token_to_id_ = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        # Sắp xếp giảm dần theo tần suất, rồi theo thứ tự chữ cái để đảm bảo tính tất định
        sorted_tokens = sorted(
            [tok for tok, freq in counts.items() if freq >= self.min_freq],
            key=lambda tok: (-counts[tok], tok),
        )
        for tok in sorted_tokens:
            if tok not in self.token_to_id_:
                self.token_to_id_[tok] = len(self.token_to_id_)

        self.id_to_token_ = {idx: tok for tok, idx in self.token_to_id_.items()}
        return self

    def encode(self, tokens: list[str]) -> list[int]:
        """Chuyển danh sách token thành danh sách ID có đệm [PAD] hoặc cắt bớt."""
        if not self.token_to_id_:
            raise RuntimeError("Cần gọi fit() trước khi gọi encode().")
        unk_id = self.token_to_id_[self.UNK_TOKEN]
        pad_id = self.token_to_id_[self.PAD_TOKEN]
        ids = [self.token_to_id_.get(tok, unk_id) for tok in tokens[: self.max_len]]
        if len(ids) < self.max_len:
            ids.extend([pad_id] * (self.max_len - len(ids)))
        return ids

    def oov_rate(self, tokens: list[str]) -> float:
        """Tính tỉ lệ token ngoài từ điển trên một chuỗi token."""
        if not tokens:
            return 0.0
        oov_count = sum(1 for tok in tokens if tok not in self.token_to_id_)
        return oov_count / len(tokens)


def main() -> None:
    # 1. Minh họa sự khác biệt giữa Unicode NFC và NFD
    word_report = inspect_unicode_forms("tiếng")
    print("=== 1. Kiểm tra Unicode NFC và NFD cho từ 'tiếng' ===")
    print(f"Độ dài NFC: {word_report['nfc_len']} | Code points: {word_report['nfc_codepoints']}")
    print(f"Độ dài NFD: {word_report['nfd_len']} | Code points: {word_report['nfd_codepoints']}")
    print(f"So sánh trực tiếp NFC == NFD: {word_report['equal_raw']}")
    print(f"So sánh sau chuẩn hóa NFC: {word_report['equal_after_nfc']}")

    # 2. So sánh tách theo khoảng trắng và tách từ ghép Longest Matching
    # Cố tình tạo một câu đầu vào ở dạng NFD có khoảng trắng thừa và dấu câu dính liền
    raw_sentence_nfd = unicodedata.normalize("NFD", "  Sinh   viên nghiên cứu học máy, xử lý ngôn ngữ tự nhiên! ")
    whitespace_tokens = raw_sentence_nfd.strip().split()
    syllables = clean_text(raw_sentence_nfd, lowercase=True)
    segmented_tokens = longest_matching_segment(syllables)

    print("\n=== 2. Tách từ tiếng Việt ===")
    print("Tách bằng .split() thô:", whitespace_tokens)
    print("Tách âm tiết sau làm sạch:", syllables)
    print("Tách từ ghép (Longest Matching):", segmented_tokens)

    # 3. Kiểm chứng khớp với ví dụ tính bằng tay
    hand_syllables = clean_text("Sinh viên học máy", lowercase=True)
    hand_segmented = longest_matching_segment(hand_syllables)
    print("\n=== 3. Khớp ví dụ tính bằng tay ===")
    print("Câu 'Sinh viên học máy' ->", hand_segmented)

    # 4. Xây dựng từ điển từ tập huấn luyện và mã hóa câu mới
    train_texts = [
        "Sinh viên đại học nghiên cứu dữ liệu văn bản.",
        "Hệ thống xử lý ngôn ngữ tự nhiên tiếng Việt.",
        "Sinh viên thực hành bài tập công nghệ thông tin.",
    ]
    train_corpus = [longest_matching_segment(clean_text(s)) for s in train_texts]

    tokenizer = TextTokenizer(min_freq=1, max_len=8).fit(train_corpus)
    test_sentence = "Sinh viên học máy trên văn bản tiếng Việt"
    test_tokens = longest_matching_segment(clean_text(test_sentence))
    encoded_ids = tokenizer.encode(test_tokens)
    oov = tokenizer.oov_rate(test_tokens)

    print("\n=== 4. Từ điển và mã hóa sang ID ===")
    print("Kích thước từ điển |V|:", len(tokenizer.token_to_id_))
    print("5 mục đầu trong từ điển:", list(tokenizer.token_to_id_.items())[:5])
    print("Token câu kiểm thử:", test_tokens)
    print("Vector ID (max_len=8):", encoded_ids)
    print(f"Tỉ lệ OOV trên câu kiểm thử: {oov:.4f}")


if __name__ == "__main__":
    main()
