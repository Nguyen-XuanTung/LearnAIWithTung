"""NLP-09: Tokenization hiện đại (BPE, WordPiece và Special Tokens)."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
import unicodedata


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa chuỗi văn bản về dạng tổ hợp chuẩn Unicode NFC."""
    return unicodedata.normalize("NFC", text)


def pre_tokenize(text: str, use_nfc: bool = True) -> list[str]:
    """Tách văn bản thành các từ/dấu câu thô trước khi tách subword."""
    cleaned = normalize_nfc(text) if use_nfc else text
    return re.findall(r"\w+|[^\w\s]", cleaned, flags=re.UNICODE)


# === SNIPPET: bpe_from_scratch | Cài đặt thuật toán Byte Pair Encoding (BPE) từ đầu ===
def build_word_freqs(texts: list[str], use_nfc: bool = True) -> dict[str, int]:
    """Đếm tần suất xuất hiện của từng từ (pre-token) trong ngữ liệu."""
    counts: Counter[str] = Counter()
    for line in texts:
        for word in pre_tokenize(line, use_nfc=use_nfc):
            counts[word] += 1
    return dict(counts)


def get_pair_frequencies(splits: dict[str, list[str]], word_freqs: dict[str, int]) -> Counter[tuple[str, str]]:
    """Đếm tần suất mọi cặp token kề nhau trong toàn bộ từ vựng huấn luyện."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    for word, freq in word_freqs.items():
        symbols = splits[word]
        for idx in range(len(symbols) - 1):
            pair_counts[(symbols[idx], symbols[idx + 1])] += freq
    return pair_counts


def merge_pair_in_splits(
    splits: dict[str, list[str]],
    pair: tuple[str, str],
) -> dict[str, list[str]]:
    """Gộp mọi lần xuất hiện của cặp (a, b) thành token mới a + b."""
    first, second = pair
    merged_token = first + second
    new_splits: dict[str, list[str]] = {}
    for word, symbols in splits.items():
        new_syms: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == first and symbols[i + 1] == second:
                new_syms.append(merged_token)
                i += 2
            else:
                new_syms.append(symbols[i])
                i += 1
        new_splits[word] = new_syms
    return new_splits


def learn_bpe(
    word_freqs: dict[str, int],
    num_merges: int,
    verbose: bool = False,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Học danh sách phép gộp BPE và tập từ vựng subword từ word_freqs."""
    splits: dict[str, list[str]] = {word: list(word) + ["</w>"] for word in word_freqs}
    vocab_set: set[str] = {sym for syms in splits.values() for sym in syms}
    merges: list[tuple[str, str]] = []

    for step in range(1, num_merges + 1):
        pair_counts = get_pair_frequencies(splits, word_freqs)
        if not pair_counts:
            break
        # Chọn cặp có tần suất cao nhất; nếu hòa, ưu tiên thứ tự từ điển để tái lập 100%
        best_pair, best_freq = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        merges.append(best_pair)
        splits = merge_pair_in_splits(splits, best_pair)
        merged_tok = best_pair[0] + best_pair[1]
        vocab_set.add(merged_tok)
        if verbose:
            print(
                f"  Bước {step:2d}: gộp {best_pair} -> '{merged_tok}' "
                f"(freq={best_freq}, |V|={len(vocab_set)})"
            )

    return merges, sorted(vocab_set)


def encode_word_bpe(
    word: str,
    merges_rank: dict[tuple[str, str], int],
    known_symbols: set[str],
    unk_token: str = "[UNK]",
) -> list[str]:
    """Tách một từ bằng các quy tắc gộp BPE đã học theo thứ tự ưu tiên."""
    symbols = [ch if ch in known_symbols else unk_token for ch in word]
    symbols.append("</w>")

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

        merged_tok = best_pair[0] + best_pair[1]
        new_syms: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                new_syms.append(merged_tok)
                i += 2
            else:
                new_syms.append(symbols[i])
                i += 1
        symbols = new_syms
    return symbols


def encode_text_bpe(
    text: str,
    merges: list[tuple[str, str]],
    known_symbols: set[str],
    use_nfc: bool = True,
) -> list[str]:
    """Mã hóa cả câu văn bản thành chuỗi subword BPE."""
    merges_rank = {pair: idx for idx, pair in enumerate(merges)}
    tokens: list[str] = []
    for word in pre_tokenize(text, use_nfc=use_nfc):
        tokens.extend(encode_word_bpe(word, merges_rank, known_symbols))
    return tokens


def decode_bpe_tokens(tokens: list[str]) -> str:
    """Ghép ngược chuỗi subword BPE có dấu kết thúc '</w>' về dạng từ ban đầu."""
    words: list[str] = []
    buf: list[str] = []
    for tok in tokens:
        if tok in {"[PAD]", "[CLS]", "[SEP]", "[MASK]"}:
            continue
        if tok.endswith("</w>"):
            buf.append(tok[:-4])
            words.append("".join(buf))
            buf.clear()
        else:
            buf.append(tok)
    if buf:
        words.append("".join(buf))
    return " ".join(words)


# === SNIPPET: wordpiece_from_scratch | Tổng quan và cài đặt WordPiece (Scoring & Longest-Match-First) ===
def wordpiece_init_splits(word_freqs: dict[str, int]) -> dict[str, list[str]]:
    """Khởi tạo biểu diễn ký tự cho WordPiece với tiền tố '##' ở các ký tự nối tiếp."""
    splits: dict[str, list[str]] = {}
    for word in word_freqs:
        chars = list(word)
        splits[word] = [chars[0]] + [f"##{c}" for c in chars[1:]]
    return splits


def compute_wordpiece_pair_scores(
    splits: dict[str, list[str]],
    word_freqs: dict[str, int],
) -> dict[tuple[str, str], float]:
    """Tính điểm ghép đôi WordPiece: freq(A, B) / (freq(A) * freq(B))."""
    token_freqs: defaultdict[str, int] = defaultdict(int)
    pair_freqs: defaultdict[tuple[str, str], int] = defaultdict(int)

    for word, freq in word_freqs.items():
        syms = splits[word]
        for sym in syms:
            token_freqs[sym] += freq
        for idx in range(len(syms) - 1):
            pair_freqs[(syms[idx], syms[idx + 1])] += freq

    scores: dict[tuple[str, str], float] = {}
    for pair, p_freq in pair_freqs.items():
        denom = token_freqs[pair[0]] * token_freqs[pair[1]]
        scores[pair] = p_freq / denom if denom > 0 else 0.0
    return scores


def merge_wordpiece_pair(
    splits: dict[str, list[str]],
    pair: tuple[str, str],
) -> tuple[dict[str, list[str]], str]:
    """Gộp cặp WordPiece (a, b): bỏ '##' ở b nếu b là hậu tố nối tiếp."""
    first, second = pair
    merged_tok = first + (second[2:] if second.startswith("##") else second)
    new_splits: dict[str, list[str]] = {}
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
        new_splits[word] = new_syms
    return new_splits, merged_tok


def learn_wordpiece(
    word_freqs: dict[str, int],
    num_merges: int,
    verbose: bool = False,
) -> list[str]:
    """Học từ điển subword WordPiece theo điểm ghép đôi chuẩn hóa."""
    splits = wordpiece_init_splits(word_freqs)
    vocab_set: set[str] = {sym for syms in splits.values() for sym in syms}

    for step in range(1, num_merges + 1):
        scores = compute_wordpiece_pair_scores(splits, word_freqs)
        if not scores:
            break
        best_pair, best_score = min(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        splits, merged_tok = merge_wordpiece_pair(splits, best_pair)
        vocab_set.add(merged_tok)
        if verbose:
            print(
                f"  Bước {step:2d}: gộp {best_pair} -> '{merged_tok}' "
                f"(score={best_score:.4f}, |V|={len(vocab_set)})"
            )
    return sorted(vocab_set)


def tokenize_word_wordpiece(
    word: str,
    vocab_set: set[str],
    unk_token: str = "[UNK]",
) -> list[str]:
    """Tách từ bằng thuật toán tham lam khớp dài nhất từ trái sang phải (MaxMatch)."""
    tokens: list[str] = []
    start = 0
    n = len(word)
    while start < n:
        end = n
        matched: str | None = None
        while start < end:
            sub = word[start:end]
            if start > 0:
                sub = f"##{sub}"
            if sub in vocab_set:
                matched = sub
                break
            end -= 1
        if matched is None:
            return [unk_token]
        tokens.append(matched)
        start = end
    return tokens


def encode_text_wordpiece(
    text: str,
    vocab_set: set[str],
    use_nfc: bool = True,
) -> list[str]:
    """Mã hóa câu văn bản bằng bộ tách từ WordPiece."""
    tokens: list[str] = []
    for word in pre_tokenize(text, use_nfc=use_nfc):
        tokens.extend(tokenize_word_wordpiece(word, vocab_set))
    return tokens


# === SNIPPET: special_tokens_and_batching | Special tokens ([PAD], [UNK], [CLS], [SEP]) và thực nghiệm tiếng Việt ===
SPECIAL_TOKENS = {
    "[PAD]": 0,
    "[UNK]": 1,
    "[CLS]": 2,
    "[SEP]": 3,
    "[MASK]": 4,
}


def build_token_to_id(subword_vocab: list[str]) -> dict[str, int]:
    """Xây dựng bảng ánh xạ token sang ID với 5 special tokens đứng đầu."""
    token_to_id = dict(SPECIAL_TOKENS)
    for tok in subword_vocab:
        if tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)
    return token_to_id


def encode_sequence_pair(
    text_a: str,
    text_b: str | None,
    token_to_id: dict[str, int],
    max_len: int,
    tokenize_fn,
) -> dict[str, list[int] | list[str]]:
    """Đóng gói câu đơn hoặc cặp câu thành input_ids, attention_mask và token_type_ids."""
    toks_a = tokenize_fn(text_a)
    toks_b = tokenize_fn(text_b) if text_b is not None else []

    if text_b is None:
        if max_len < 2:
            raise ValueError("max_len phải >= 2 cho câu đơn chứa [CLS] và [SEP].")
        max_a = max_len - 2
        toks_a = toks_a[:max_a]
        full_tokens = ["[CLS]"] + toks_a + ["[SEP]"]
        seg_ids = [0] * len(full_tokens)
    else:
        if max_len < 3:
            raise ValueError("max_len phải >= 3 cho cặp câu chứa [CLS] và hai [SEP].")
        # Cắt cân đối câu dài hơn để giữ lại thông tin cả hai câu trong giới hạn max_len
        budget = max_len - 3
        while len(toks_a) + len(toks_b) > budget:
            if len(toks_a) >= len(toks_b) and toks_a:
                toks_a.pop()
            elif toks_b:
                toks_b.pop()
        full_tokens = ["[CLS]"] + toks_a + ["[SEP]"] + toks_b + ["[SEP]"]
        seg_ids = [0] * (len(toks_a) + 2) + [1] * (len(toks_b) + 1)

    pad_len = max_len - len(full_tokens)
    attn_mask = [1] * len(full_tokens) + [0] * pad_len
    padded_tokens = full_tokens + ["[PAD]"] * pad_len
    seg_ids = seg_ids + [0] * pad_len

    unk_id = token_to_id["[UNK]"]
    input_ids = [token_to_id.get(tok, unk_id) for tok in padded_tokens]
    return {
        "tokens": padded_tokens,
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "token_type_ids": seg_ids,
    }


def build_vietnamese_tech_corpus() -> tuple[list[str], list[str]]:
    """Tạo ngữ liệu tiếng Việt kết hợp thuật ngữ CNTT để kiểm chứng BPE và WordPiece."""
    train_corpus = [
        "sinh viên công nghệ thông tin học lập trình python",
        "mô hình ngôn ngữ lớn sử dụng tokenization hiện đại",
        "thuật toán bpe gộp các cặp ký tự xuất hiện thường xuyên",
        "mô hình transformer cần các token đặc biệt như cls và sep",
        "chuẩn hóa unicode nfc giúp dấu thanh tiếng việt đồng nhất",
        "xử lý ngôn ngữ tự nhiên tiếng việt gặp nhiều từ ghép đa âm tiết",
        "học máy và học sâu giúp phân loại văn bản chính xác hơn",
        "bộ từ điển cấp từ thường gặp lỗi ngoài từ điển unk",
        "wordpiece dùng điểm ghép đôi chuẩn hóa theo tần suất từng thành phần",
        "trình biên dịch python chạy nhanh bằng dữ liệu văn bản sạch",
        "tìm kiếm ngữ nghĩa dựa trên biểu diễn vector embedding của câu",
        "mặt nạ attention mask giúp bỏ qua các vị trí đệm pad",
        "sinh viên thực hành cài đặt bộ tách từ subword trên cpu",
        "dữ liệu huấn luyện càng đa dạng thì subword càng bao phủ tốt",
        "từ mới như tokenization hoặc fine-tuning vẫn được tách gọn",
    ]

    test_sentences = [
        "sinh viên lập trình tokenization bằng python hiện đại",
        "mô hình transformers dùng subwording và special tokens",
        "chuẩn hóa unicode giúp xử lý văn bản tiếng việt tốt hơn",
        "thuật toán wordpiece tách từ hiếm thành các mảnh quen thuộc",
    ]
    return train_corpus, test_sentences


def run_hand_worked_verification() -> None:
    """Kiểm chứng ví dụ tính tay BPE và WordPiece từng bước."""
    print("=== 1. Kiểm chứng ví dụ tính tay BPE (4 bước gộp) ===")
    toy_freqs = {"code": 5, "coder": 4, "coding": 2, "mode": 3}
    print("Ngữ liệu word_freqs:", toy_freqs)
    bpe_merges, bpe_vocab = learn_bpe(toy_freqs, num_merges=4, verbose=True)
    known_chars = {ch for w in toy_freqs for ch in w}
    merges_rank = {p: i for i, p in enumerate(bpe_merges)}

    for probe in ("code", "coder", "coding", "node"):
        toks = encode_word_bpe(probe, merges_rank, known_chars)
        print(f"  encode_bpe('{probe}') -> {toks} | decode -> '{decode_bpe_tokens(toks)}'")

    print("\n=== 2. Kiểm chứng WordPiece Scoring & MaxMatch trên cùng ngữ liệu ===")
    wp_vocab = learn_wordpiece(toy_freqs, num_merges=4, verbose=True)
    wp_vocab_set = set(wp_vocab)
    for probe in ("code", "coder", "coding", "node", "xyz"):
        toks = tokenize_word_wordpiece(probe, wp_vocab_set)
        print(f"  encode_wordpiece('{probe}') -> {toks}")
    print(f"  BPE vocab size = {len(bpe_vocab)}, WordPiece vocab size = {len(wp_vocab)}")


def run_vietnamese_experiments() -> None:
    """So sánh Word-level, BPE, WordPiece và ảnh hưởng của NFC so với NFD."""
    train_corpus, test_sentences = build_vietnamese_tech_corpus()
    word_freqs = build_word_freqs(train_corpus, use_nfc=True)
    known_chars = {ch for w in word_freqs for ch in w}

    word_vocab = set(word_freqs.keys())

    print("\n=== 3. So sánh Word-level vs BPE vs WordPiece trên tập test tiếng Việt ===")
    test_words = [w for sent in test_sentences for w in pre_tokenize(sent, use_nfc=True)]
    word_oov = sum(1 for w in test_words if w not in word_vocab)
    print(
        f"Word-level | |V|={len(word_vocab):3d} | total_tokens={len(test_words):3d} | "
        f"fertility={len(test_words) / len(test_words):.2f} | OOV={word_oov}/{len(test_words)} ({word_oov / len(test_words):.2%})"
    )

    for num_merges in (20, 60, 120):
        merges, bpe_vocab = learn_bpe(word_freqs, num_merges=num_merges, verbose=False)
        bpe_tokens = [tok for s in test_sentences for tok in encode_text_bpe(s, merges, known_chars)]
        bpe_unk = sum(1 for t in bpe_tokens if "[UNK]" in t)
        fertility = len(bpe_tokens) / len(test_words)
        roundtrip_ok = all(
            decode_bpe_tokens(encode_text_bpe(s, merges, known_chars)) == " ".join(pre_tokenize(s))
            for s in test_sentences
        )
        print(
            f"BPE-{num_merges:<3d}    | |V|={len(bpe_vocab):3d} | total_tokens={len(bpe_tokens):3d} | "
            f"fertility={fertility:.2f} | OOV={bpe_unk}/{len(bpe_tokens)} ({bpe_unk / len(bpe_tokens):.2%}) | "
            f"roundtrip_ok={roundtrip_ok}"
        )

    wp_vocab = learn_wordpiece(word_freqs, num_merges=120, verbose=False)
    wp_set = set(wp_vocab)
    wp_tokens = [tok for s in test_sentences for tok in encode_text_wordpiece(s, wp_set)]
    wp_unk = sum(1 for t in wp_tokens if t == "[UNK]")
    print(
        f"WP-120     | |V|={len(wp_vocab):3d} | total_tokens={len(wp_tokens):3d} | "
        f"fertility={len(wp_tokens) / len(test_words):.2f} | OOV={wp_unk}/{len(wp_tokens)} ({wp_unk / len(wp_tokens):.2%})"
    )

    # Thực nghiệm NFC vs NFD trên BPE-120 (tách thô theo khoảng trắng để cô lập hiệu ứng dấu tổ hợp)
    merges_120, bpe_vocab_120 = learn_bpe(word_freqs, num_merges=120, verbose=False)
    merges_rank_120 = {p: i for i, p in enumerate(merges_120)}
    sample_vi = "tiếng việt chuẩn hóa đồng nhất"
    sample_nfd = unicodedata.normalize("NFD", sample_vi)
    toks_nfc = [tok for w in sample_vi.split() for tok in encode_word_bpe(w, merges_rank_120, known_chars)]
    toks_nfd = [tok for w in sample_nfd.split() for tok in encode_word_bpe(w, merges_rank_120, known_chars)]
    print("\n=== 4. Ảnh hưởng của Unicode NFC so với NFD lên BPE-120 ===")
    print(f"NFC ({len(sample_vi)} code points) -> {len(toks_nfc)} tokens: {toks_nfc}")
    print(f"NFD ({len(sample_nfd)} code points) -> {len(toks_nfd)} tokens: {toks_nfd}")

    # Byte-level UTF-8 khắc phục ký tự mới ngoài tập huấn luyện (ví dụ 'ỹ', 'ẳ')
    rare_text = "kỹ năng phẳng"
    char_bpe_rare = encode_text_bpe(rare_text, merges_120, known_chars, use_nfc=True)
    raw_bytes = [bytes([b]).decode("latin-1") for b in rare_text.encode("utf-8")]
    recovered = bytes(ord(ch) for ch in raw_bytes).decode("utf-8")
    print("\n=== 5. Hạn chế của Char-level BPE so với Byte-level UTF-8 trên ký tự chưa thấy ===")
    print(f"Char-level BPE('{rare_text}') -> {char_bpe_rare} (sinh [UNK] khi thiếu 'ỹ' và 'ẳ')")
    print(f"Byte-level UTF-8: {len(raw_bytes)} byte cơ sở (trong không gian 256 byte), giải mã nguyên vẹn -> '{recovered}'")

    # Đóng gói Special Tokens cho cặp câu Transformer
    token_to_id = build_token_to_id(bpe_vocab_120)
    packed = encode_sequence_pair(
        text_a="học bpe",
        text_b="tiếng việt",
        token_to_id=token_to_id,
        max_len=12,
        tokenize_fn=lambda txt: encode_text_bpe(txt, merges_120, known_chars),
    )
    print("\n=== 6. Đóng gói cặp câu với Special Tokens (max_len=12) ===")
    print("tokens        :", packed["tokens"])
    print("input_ids     :", packed["input_ids"])
    print("attention_mask:", packed["attention_mask"])
    print("token_type_ids:", packed["token_type_ids"])


def main() -> None:
    run_hand_worked_verification()
    run_vietnamese_experiments()


if __name__ == "__main__":
    main()
