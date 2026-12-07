"""Lời giải đầy đủ cho bài tập NLP-09: Tokenization hiện đại (BPE và WordPiece)."""
from __future__ import annotations

import unicodedata
from collections import Counter


def learn_bpe(word_freqs: dict[tuple[str, ...], int], num_merges: int = 10) -> list[tuple[str, str]]:
    freqs = dict(word_freqs)
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for word_syms, freq in freqs.items():
            for a, b in zip(word_syms, word_syms[1:]):
                pair_counts[(a, b)] += freq
        if not pair_counts:
            break
        best = max(pair_counts, key=lambda p: (pair_counts[p], p))
        if pair_counts[best] < 2:
            break
        merges.append(best)
        new_freqs: dict[tuple[str, ...], int] = {}
        joined = best[0] + best[1]
        for word_syms, freq in freqs.items():
            out: list[str] = []
            i = 0
            while i < len(word_syms):
                if i + 1 < len(word_syms) and (word_syms[i], word_syms[i + 1]) == best:
                    out.append(joined)
                    i += 2
                else:
                    out.append(word_syms[i])
                    i += 1
            new_freqs[tuple(out)] = freq
        freqs = new_freqs
    return merges


def encode_word_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    syms = list(unicodedata.normalize("NFC", word)) + ["</w>"]
    for a, b in merges:
        i = 0
        merged: list[str] = []
        while i < len(syms):
            if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                merged.append(a + b)
                i += 2
            else:
                merged.append(syms[i])
                i += 1
        syms = merged
    return syms


def tokenize_word_wordpiece(word: str, vocab: set[str]) -> list[str]:
    word = unicodedata.normalize("NFC", word)
    tokens: list[str] = []
    start = 0
    while start < len(word):
        end = len(word)
        found = None
        while start < end:
            sub = word[start:end] if start == 0 else "##" + word[start:end]
            if sub in vocab:
                found = sub
                break
            end -= 1
        if found is None:
            return ["[UNK]"]
        tokens.append(found)
        start = end
    return tokens


def pack_transformer_pair(
    ids_a: list[int],
    ids_b: list[int],
    max_len: int = 10,
    cls_id: int = 2,
    sep_id: int = 3,
    pad_id: int = 0,
) -> dict[str, list[int]]:
    budget = max_len - 3
    a = list(ids_a)
    b = list(ids_b)
    while len(a) + len(b) > budget:
        if len(a) >= len(b) and a:
            a.pop()
        elif b:
            b.pop()
    input_ids = [cls_id] + a + [sep_id] + b + [sep_id]
    attention_mask = [1] * len(input_ids)
    token_type_ids = [0] * (len(a) + 2) + [1] * (len(b) + 1)
    pad_len = max_len - len(input_ids)
    return {
        "input_ids": input_ids + [pad_id] * pad_len,
        "attention_mask": attention_mask + [0] * pad_len,
        "token_type_ids": token_type_ids + [0] * pad_len,
    }


def main() -> None:
    wf = {
        tuple("code") + ("</w>",): 5,
        tuple("coder") + ("</w>",): 2,
        tuple("coding") + ("</w>",): 2,
        tuple("mode") + ("</w>",): 3,
    }
    merges = learn_bpe(wf, num_merges=10)
    print("Ex1 top4 merges:", merges[:4])
    print("Ex1 coder=", encode_word_bpe("coder", merges), "| node=", encode_word_bpe("node", merges))

    wp = tokenize_word_wordpiece("họctập", {"học", "##tập", "##sinh"})
    assert wp == ["học", "##tập"]
    print("Ex2 WordPiece('họctập')=", wp)

    # Bài 3: So sánh vỡ token NFD vs NFC
    text_nfc = "tiếng việt chuẩn hóa đồng nhất"
    text_nfd = unicodedata.normalize("NFD", text_nfc)
    train_words = (text_nfc + " " + text_nfc).split()
    wf_vi: Counter[tuple[str, ...]] = Counter(tuple(w) + ("</w>",) for w in train_words)
    vi_merges = learn_bpe(dict(wf_vi), num_merges=15)
    vocab_chars = {ch for w in wf_vi for ch in w}
    raw_nfd_toks = sum(len(list(w) + ["</w>"]) for w in text_nfd.split())
    norm_nfc_toks = sum(len(encode_word_bpe(w, vi_merges)) for w in unicodedata.normalize("NFC", text_nfd).split())
    assert norm_nfc_toks < raw_nfd_toks and len(vocab_chars) > 0
    print(f"Ex3 raw NFD fragments={raw_nfd_toks} vs normalized NFC BPE tokens={norm_nfc_toks}")

    packed = pack_transformer_pair([1, 1], [1, 1], max_len=10)
    assert packed["input_ids"] == [2, 1, 1, 3, 1, 1, 3, 0, 0, 0]
    assert packed["token_type_ids"] == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    print("Ex4 packed=", packed)

    # Bài 5: Đường cong Fertility trên dữ liệu song ngữ nhỏ
    bi_train = "giao hàng nhanh đóng gói cẩn thận fast delivery good packaging".split() * 3
    bi_test = ["đóng", "gói", "cẩn", "nhanh", "delivered", "packaging"]
    wf_bi = Counter(tuple(w) + ("</w>",) for w in bi_train)
    for k in (5, 15, 30):
        m_k = learn_bpe(dict(wf_bi), num_merges=k)
        tok_cnt = sum(len(encode_word_bpe(w, m_k)) for w in bi_test)
        print(f"Ex5 BPE-{k:2d} | merges={len(m_k):2d} | test_fertility={tok_cnt / len(bi_test):.2f}")


if __name__ == "__main__":
    main()
