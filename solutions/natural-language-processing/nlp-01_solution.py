"""Lời giải bài tập NLP-01: Chuẩn hóa NFC và tách từ ghép tiếng Việt bằng Longest Matching."""

from __future__ import annotations

import re
import unicodedata


def preprocess_and_segment(
    text: str,
    lexicon: set[str],
    max_ngram: int = 3,
) -> list[str]:
    """Chuẩn hóa NFC, loại bỏ dấu câu cơ bản và tách từ ghép từ trái sang phải."""
    if max_ngram < 1:
        raise ValueError("max_ngram phải lớn hơn hoặc bằng 1.")

    normalized = unicodedata.normalize("NFC", text).lower()
    cleaned = re.sub(r"[.,!?;:()\"']+", " ", normalized)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []

    norm_lexicon = {unicodedata.normalize("NFC", item).strip().lower() for item in lexicon}
    syllables = cleaned.split(" ")

    tokens: list[str] = []
    idx = 0
    n = len(syllables)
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


if __name__ == "__main__":
    sample_nfd = unicodedata.normalize("NFD", "  Sinh   viên   học máy, nghiên cứu dữ liệu! ")
    sample_lexicon = {"sinh viên", "học máy", "nghiên cứu", "dữ liệu"}
    result = preprocess_and_segment(sample_nfd, sample_lexicon, max_ngram=3)
    print("Input NFD:", repr(sample_nfd))
    print("Segmented:", result)
    assert result == ["sinh_viên", "học_máy", "nghiên_cứu", "dữ_liệu"]
    assert preprocess_and_segment("   !!!  ", sample_lexicon) == []
    print("Tất cả kiểm tra đạt yêu cầu.")
