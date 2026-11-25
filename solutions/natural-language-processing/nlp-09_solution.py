"""Lời giải bài tập NLP-09: Học quy tắc gộp BPE và mã hóa từ thành subword."""

from __future__ import annotations

from collections import Counter


def learn_bpe_merges(word_freqs: dict[str, int], num_merges: int) -> list[tuple[str, str]]:
    """Học tối đa num_merges cặp gộp BPE từ từ điển tần suất word_freqs.

    Mỗi từ được khởi tạo thành danh sách ký tự kèm ký hiệu kết thúc '</w>'.
    Tại mỗi bước, chọn cặp có tổng tần suất cao nhất (ưu tiên thứ tự từ điển khi hòa).
    """
    if num_merges < 0:
        raise ValueError("num_merges phải là số nguyên không âm.")
    splits: dict[str, list[str]] = {}
    for word, freq in word_freqs.items():
        if not word:
            raise ValueError("Từ trong word_freqs không được rỗng.")
        if freq <= 0:
            raise ValueError(f"Tần suất của '{word}' phải dương.")
        splits[word] = list(word) + ["</w>"]

    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for word, freq in word_freqs.items():
            syms = splits[word]
            for idx in range(len(syms) - 1):
                pair_counts[(syms[idx], syms[idx + 1])] += freq
        if not pair_counts:
            break
        best_pair, _ = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        merges.append(best_pair)

        first, second = best_pair
        merged_tok = first + second
        for word, syms in splits.items():
            new_syms: list[str] = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == first and syms[i + 1] == second:
                    new_syms.append(merged_tok)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            splits[word] = new_syms

    return merges


def encode_word_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Tách một từ đầu vào thành danh sách subword theo thứ tự quy tắc merges."""
    if not word:
        raise ValueError("word không được rỗng.")
    symbols = list(word) + ["</w>"]
    for first, second in merges:
        merged_tok = first + second
        new_syms: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == first and symbols[i + 1] == second:
                new_syms.append(merged_tok)
                i += 2
            else:
                new_syms.append(symbols[i])
                i += 1
        symbols = new_syms
    return symbols


if __name__ == "__main__":
    toy_freqs = {"code": 5, "coder": 4, "coding": 2, "mode": 3}
    merges = learn_bpe_merges(toy_freqs, num_merges=4)
    print("Merges:", merges)
    for w in ("code", "coder", "coding", "node"):
        print(f"{w}: {encode_word_bpe(w, merges)}")
