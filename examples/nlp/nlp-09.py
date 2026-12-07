"""NLP-09: Tokenization hiện đại - BPE, WordPiece, Special Tokens và tác động tiếng Việt."""

from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

SEED = 42


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def pre_tokenize(text: str, use_nfc: bool = True) -> list[str]:
    cleaned = normalize_nfc(text) if use_nfc else text
    return re.findall(r"\w+|[^\w\s]", cleaned, flags=re.UNICODE)


# === SNIPPET: bpe_trainer | Huấn luyện bảng gộp BPE tối giản bằng Python thuần ===
def build_word_freqs(texts: list[str], use_nfc: bool = True) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for line in texts:
        for word in pre_tokenize(line, use_nfc=use_nfc):
            counts[word] += 1
    return dict(counts)


def learn_bpe(word_freqs: dict[str, int], num_merges: int) -> tuple[list[tuple[str, str]], list[str]]:
    """Học bảng quy tắc gộp BPE từ từ vựng huấn luyện (kèm biên từ </w>)."""
    splits: dict[str, list[str]] = {word: list(word) + ["</w>"] for word in word_freqs}
    vocab_set: set[str] = {sym for syms in splits.values() for sym in syms}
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
        merged = best_pair[0] + best_pair[1]
        vocab_set.add(merged)

        new_splits: dict[str, list[str]] = {}
        for word, syms in splits.items():
            out: list[str] = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best_pair:
                    out.append(merged)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            new_splits[word] = out
        splits = new_splits

    return merges, sorted(vocab_set)


def encode_word_bpe(
    word: str,
    merges_rank: dict[tuple[str, str], int],
    known_symbols: set[str],
    unk_token: str = "[UNK]",
) -> list[str]:
    """Áp dụng quy tắc BPE theo thứ hạng ưu tiên nhỏ nhất (rank)."""
    symbols = [ch if ch in known_symbols else unk_token for ch in word] + ["</w>"]
    while len(symbols) > 1:
        best_rank: int | None = None
        best_pair: tuple[str, str] | None = None
        for idx in range(len(symbols) - 1):
            pair = (symbols[idx], symbols[idx + 1])
            rank = merges_rank.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        merged = best_pair[0] + best_pair[1]
        out: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                out.append(merged)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    return symbols


# === SNIPPET: wordpiece_and_pack | Thuật toán MaxMatch WordPiece và đóng gói tensor Transformer ===
def tokenize_word_wordpiece(word: str, vocab_set: set[str], unk_token: str = "[UNK]") -> list[str]:
    """Tách subword theo MaxMatch từ trái sang phải, gắn tiền tố ## cho mảnh nối tiếp."""
    tokens: list[str] = []
    start, n = 0, len(word)
    while start < n:
        end, matched = n, None
        while start < end:
            sub = word[start:end] if start == 0 else f"##{word[start:end]}"
            if sub in vocab_set:
                matched = sub
                break
            end -= 1
        if matched is None:
            return [unk_token]
        tokens.append(matched)
        start = end
    return tokens


def pack_transformer_pair(
    tokens_a: list[str],
    tokens_b: list[str],
    token_to_id: dict[str, int],
    max_length: int = 16,
) -> dict[str, list[int]]:
    """Đóng gói cặp câu [CLS] A [SEP] B [SEP] + truncation + padding + masks."""
    max_pair_tokens = max_length - 3
    a, b = list(tokens_a), list(tokens_b)
    while len(a) + len(b) > max_pair_tokens:
        if len(a) >= len(b) and a:
            a.pop()
        elif b:
            b.pop()
    seq = ["[CLS]"] + a + ["[SEP]"] + b + ["[SEP]"]
    type_ids = [0] * (len(a) + 2) + [1] * (len(b) + 1)
    unk_id, pad_id = token_to_id["[UNK]"], token_to_id["[PAD]"]
    input_ids = [token_to_id.get(t, unk_id) for t in seq]
    attn_mask = [1] * len(seq)
    pad_len = max_length - len(input_ids)
    input_ids.extend([pad_id] * pad_len)
    attn_mask.extend([0] * pad_len)
    type_ids.extend([0] * pad_len)
    return {"input_ids": input_ids, "attention_mask": attn_mask, "token_type_ids": type_ids}


def main() -> None:
    print("=== 1. Kiểm chứng tay BPE trên ngữ liệu code/coder/coding/mode ===")
    toy_freqs = {"code": 5, "coder": 4, "coding": 2, "mode": 3}
    toy_merges, toy_vocab = learn_bpe(toy_freqs, num_merges=4)
    toy_ranks = {p: i for i, p in enumerate(toy_merges)}
    toy_syms = set(toy_vocab)
    print("4 phép gộp đầu:", toy_merges)
    print("Tách 'coder':", encode_word_bpe("coder", toy_ranks, toy_syms))
    print("Tách 'node' (chưa thấy lúc train):", encode_word_bpe("node", toy_ranks, toy_syms))

    print("\n=== 2. Huấn luyện BPE trên văn bản song ngữ Việt-Anh và đo OOV / Fertility ===")
    train_texts = [
        "sinh viên học máy xử lý ngôn ngữ tự nhiên với transformer và tokenization",
        "mô hình ngôn ngữ tiếng việt chuẩn hóa unicode nfc trước khi tách subword",
        "giao hàng nhanh đóng gói cẩn thận sản phẩm chất lượng xuất sắc",
        "pin tụt nhanh sạc không vào điện cần đổi trả bảo hành trong ngày",
        "bàn phím cơ gõ êm tay kết nối ổn định màn hình sắc nét",
        "transformer encoder decoder tokenization subword embedding attention",
    ]
    test_texts = [
        "sinh viên tối ưu tokenizer cho văn bản tiếng việt",
        "đồng hồ thông minh pin trâu giao hàng đúng hẹn",
    ]
    word_freqs = build_word_freqs(train_texts, use_nfc=True)
    word_vocab = set(word_freqs.keys())

    test_words = [w for s in test_texts for w in pre_tokenize(s, use_nfc=True)]
    word_oov = sum(1 for w in test_words if w not in word_vocab) / len(test_words)

    rows = []
    for num_merges in (20, 60, 120):
        merges, bpe_vocab = learn_bpe(word_freqs, num_merges=num_merges)
        ranks = {p: i for i, p in enumerate(merges)}
        syms = set(bpe_vocab)
        subwords = [sw for w in test_words for sw in encode_word_bpe(w, ranks, syms)]
        oov = sum(1 for sw in subwords if sw == "[UNK]") / len(subwords)
        fertility = len(subwords) / len(test_words)
        rows.append({"strategy": f"BPE-{num_merges}", "vocab_size": len(bpe_vocab), "oov_rate": round(oov, 4), "fertility": round(fertility, 2)})
        if num_merges == 120:
            best_ranks, best_syms, best_vocab = ranks, syms, bpe_vocab

    print(f"Word-level (|V|={len(word_vocab)}): OOV rate = {word_oov:.2%}, fertility = 1.00")
    for r in rows:
        print(f"  {r['strategy']:8s} | |V|={r['vocab_size']:3d} | OOV={r['oov_rate']:.2%} | fertility={r['fertility']:.2f} tokens/từ")

    print("\n=== 3. Bẫy NFD vs NFC và so sánh độ dài token Tiếng Việt vs Tiếng Anh ===")
    vi_nfc = "tiếng việt chuẩn hóa đồng nhất"
    vi_nfd = unicodedata.normalize("NFD", vi_nfc)
    en_eq = "standardized vietnamese text"
    toks_nfc = [sw for w in pre_tokenize(vi_nfc, use_nfc=False) for sw in encode_word_bpe(w, best_ranks, best_syms)]
    toks_nfd = [sw for w in pre_tokenize(vi_nfd, use_nfc=False) for sw in encode_word_bpe(w, best_ranks, best_syms)]
    print(f"NFC tokens ({len(toks_nfc)}): {toks_nfc}")
    print(f"NFD bị vỡ ({len(toks_nfd)}): {toks_nfd[:12]} ...")
    print(f"Số ký tự: VI='{vi_nfc}' ({len(vi_nfc)}) vs EN='{en_eq}' ({len(en_eq)}) -> Tiếng Việt nhiều dấu cần kiểm soát max_length!")

    # Đóng gói WordPiece + Special Tokens
    wp_vocab = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "tiếng", "việt", "học", "##tập", "nhanh"}
    print("WordPiece MaxMatch('họctập'):", tokenize_word_wordpiece("họctập", wp_vocab))
    t2id = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for tok in best_vocab:
        if tok not in t2id:
            t2id[tok] = len(t2id)
    packed = pack_transformer_pair(["sinh", "viên"], ["tiếng", "việt"], t2id, max_length=10)
    print("Packed input_ids:", packed["input_ids"])
    print("attention_mask  :", packed["attention_mask"])
    print("token_type_ids  :", packed["token_type_ids"])

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(["Word-level"] + [r["strategy"] for r in rows], [1.0] + [r["fertility"] for r in rows], color=["#dc2626", "#f59e0b", "#3b82f6", "#16a34a"])
    ax.set_ylabel("Fertility (subwords / từ)")
    ax.set_title("Độ dài chuỗi tăng giảm theo số phép gộp BPE")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
