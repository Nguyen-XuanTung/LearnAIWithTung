"""NLP-09: Tokenization hiện đại - BPE, WordPiece, Special Tokens và tác động tiếng Việt."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

SEED = 42

# 40 câu nhận xét sản phẩm do bài tự viết, có dấu, chuẩn NFC; câu thử có từ mới, gõ dư chữ, không dấu.
TRAIN_REVIEWS = [
    "giao hàng nhanh đóng gói cẩn thận",
    "giao hàng chậm hộp bị móp",
    "pin trâu dùng cả ngày không hết",
    "pin tụt nhanh sạc lâu đầy",
    "sạc nhanh nhưng máy hơi nóng",
    "màn hình đẹp màu sắc tươi",
    "màn hình bị sọc sau một tuần",
    "điện thoại chạy mượt không giật",
    "điện thoại nóng khi chơi game",
    "tai nghe bass mạnh đeo êm tai",
    "tai nghe kết nối chập chờn",
    "bàn phím gõ êm phím nảy tốt",
    "bàn phím bị liệt mấy phím",
    "chất lượng tốt so với giá tiền",
    "chất lượng kém không đáng tiền",
    "nhân viên tư vấn nhiệt tình",
    "nhân viên trả lời chậm",
    "shop giao đúng hàng đúng màu",
    "shop giao nhầm màu phải đổi trả",
    "đổi trả nhanh gọn không phiền",
    "bảo hành lâu phải chờ cả tháng",
    "sản phẩm đẹp giống hình",
    "sản phẩm không giống mô tả",
    "hàng chính hãng có tem bảo hành",
    "hàng giả chất lượng kém",
    "loa nghe to rõ không rè",
    "camera chụp đẹp cả ban đêm",
    "camera mờ khi thiếu sáng",
    "máy nhẹ cầm vừa tay",
    "máy nặng cầm lâu mỏi tay",
    "giá rẻ hơn ngoài cửa hàng",
    "giá cao so với chất lượng",
    "sẽ ủng hộ shop lần sau",
    "không mua lại lần nữa",
    "đóng gói sơ sài hộp rách",
    "giao hàng nhanh hơn dự kiến",
    "pin dùng được hai ngày",
    "màn hình sáng rõ ngoài trời",
    "tai nghe pin trâu sạc nhanh",
    "bàn phím đẹp gõ sướng tay",
]
TEST_REVIEWS = [
    "giaohàng nhanhh pin trâuu",
    "chuột không dây kết nối ổn định",
    "smartphone chụp đẹp màn hình nét",
    "dong goi can than giao hang nhanh",
    "sạc dự phòng nhỏ gọn tiện lợi",
]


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


def count_pairs(splits: dict[str, list[str]], word_freqs: dict[str, int]) -> Counter[tuple[str, str]]:
    """Đếm mỗi cặp ký hiệu liền kề, nhân với tần suất của từ chứa nó."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    for word, freq in word_freqs.items():
        syms = splits[word]
        for idx in range(len(syms) - 1):
            pair_counts[(syms[idx], syms[idx + 1])] += freq
    return pair_counts


def learn_bpe(word_freqs: dict[str, int], num_merges: int) -> tuple[list[tuple[str, str]], list[str]]:
    """Học bảng quy tắc gộp BPE từ từ vựng huấn luyện (kèm biên từ </w>)."""
    splits: dict[str, list[str]] = {word: list(word) + ["</w>"] for word in word_freqs}
    vocab_set: set[str] = {sym for syms in splits.values() for sym in syms}
    merges: list[tuple[str, str]] = []

    for _ in range(num_merges):
        pair_counts = count_pairs(splits, word_freqs)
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


def encode_text(text: str, merges: list[tuple[str, str]], vocab: list[str], use_nfc: bool = True) -> list[str]:
    """Tách câu thành từ rồi áp dụng bảng gộp BPE cho từng từ."""
    ranks = {p: i for i, p in enumerate(merges)}
    known = set(vocab)
    return [sw for w in pre_tokenize(text, use_nfc=use_nfc) for sw in encode_word_bpe(w, ranks, known)]


def merge_table(word_freqs: dict[str, int], test_words: list[str], grid: tuple[int, ...]) -> list[dict[str, float]]:
    """Từ vựng, số mảnh trên mỗi từ thử và số [UNK] theo số phép gộp."""
    rows = []
    for n in grid:
        merges, vocab = learn_bpe(word_freqs, num_merges=n)
        ranks, known = {p: i for i, p in enumerate(merges)}, set(vocab)
        pieces = [sw for w in test_words for sw in encode_word_bpe(w, ranks, known)]
        rows.append({"merges": len(merges), "vocab": len(vocab), "per_word": len(pieces) / len(test_words),
                     "unk": pieces.count("[UNK]")})
    return rows


SPELLINGS = [("đúng chính tả", "pin trâu"), ("gõ dư chữ", "pin trâuu"), ("không dấu", "pin trau"),
             ("từ tiếng Anh", "smartphone")]
WP_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "sinh", "viên", "tiếng", "việt", "học", "##tập", "nhanh"]


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    print("=== 1. BPE tính tay trên code, coder, coding, mode ===")
    toy_freqs = {"code": 5, "coder": 4, "coding": 2, "mode": 3}
    print("tần suất: " + ", ".join(f"{w} {f}" for w, f in toy_freqs.items()))
    first = count_pairs({w: list(w) + ["</w>"] for w in toy_freqs}, toy_freqs)
    top = sorted(first.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    print("cặp ở bước 1: " + ", ".join(f"{a}+{b} {c}" for (a, b), c in top))
    toy_merges, toy_vocab = learn_bpe(toy_freqs, num_merges=4)
    print("4 phép gộp: " + ", ".join(f"{a}+{b}" for a, b in toy_merges))
    toy_ranks, toy_syms = {p: i for i, p in enumerate(toy_merges)}, set(toy_vocab)
    for w in ("coder", "node"):
        print(f"{w} -> " + " ".join(encode_word_bpe(w, toy_ranks, toy_syms)))

    print("\n=== 2. Học trên 40 câu nhận xét ===")
    word_freqs = build_word_freqs(TRAIN_REVIEWS)
    alphabet = {c for w in word_freqs for c in w}
    print(f"{len(TRAIN_REVIEWS)} câu, {sum(word_freqs.values())} từ, {len(word_freqs)} từ khác nhau, "
          f"{len(alphabet)} ký tự")
    test_words = [w for s in TEST_REVIEWS for w in pre_tokenize(s)]
    unseen = [w for w in test_words if w not in word_freqs]
    print(f"Câu thử: {len(test_words)} từ, {len(unseen)} từ chưa gặp")
    print(f"{'phép gộp':>8}{'từ vựng':>9}{'mảnh/từ':>9}{'[UNK]':>7}")
    for r in merge_table(word_freqs, test_words, (0, 50, 200, 1000)):
        print(f"{r['merges']:>8}{r['vocab']:>9}{r['per_word']:>9.2f}{r['unk']:>7}")
    new_chars = sorted({c for w in test_words for c in w if c not in alphabet})
    print("Ký tự chưa gặp: " + ", ".join(f"'{c}'" for c in new_chars))
    for c in new_chars:
        print(f"'{c}' trong UTF-8: " + " ".join(f"{byte:02x}" for byte in c.encode("utf-8")))

    merges, vocab = learn_bpe(word_freqs, num_merges=1000)
    print(f"\n=== 3. Cùng ý, khác cách gõ ({len(merges)} phép gộp) ===")
    for label, text in SPELLINGS:
        print(f"{text}: " + " ".join(encode_text(text, merges, vocab)))

    print("\n=== 4. NFC và NFD ===")
    text = "màn hình đẹp"
    nfd = unicodedata.normalize("NFD", text)
    toks_nfc = encode_text(text, merges, vocab)
    toks_nfd = encode_text(nfd, merges, vocab, use_nfc=False)
    print(f"NFC: {len(toks_nfc)} mảnh, {toks_nfc.count('[UNK]')} [UNK]")
    print(f"NFD: {len(toks_nfd)} mảnh, {toks_nfd.count('[UNK]')} [UNK]")

    print("\n=== 5. WordPiece và đóng gói cặp câu ===")
    for w in ("họctập", "nhanhh"):
        print(f"{w} -> " + " ".join(tokenize_word_wordpiece(w, set(WP_VOCAB))))
    t2id = {t: i for i, t in enumerate(WP_VOCAB)}
    packed = pack_transformer_pair(["sinh", "viên"], ["tiếng", "việt"], t2id, max_length=10)
    id2t = {i: t for t, i in t2id.items()}
    print("token:", " ".join(id2t[i] for i in packed["input_ids"]))
    print("input_ids:     ", packed["input_ids"])
    print("attention_mask:", packed["attention_mask"])
    print("token_type_ids:", packed["token_type_ids"])


if __name__ == "__main__":
    main()
