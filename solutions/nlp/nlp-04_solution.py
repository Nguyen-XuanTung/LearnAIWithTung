"""Lời giải bài tập NLP-04: Mô hình Bigram với làm mịn Add-k và Perplexity."""

from __future__ import annotations

import math
from collections import Counter


def bigram_add_k_evaluate(
    train_sentences: list[str],
    test_sentences: list[str],
    k: float = 1.0,
) -> tuple[float, float, int]:
    """Huấn luyện Bigram Add-k trên từ vựng đóng và tính (avg_neg_log_prob, perplexity, vocab_size).

    Quy ước:
    - Tách token bằng khoảng trắng, thêm '<s>' ở đầu câu và '</s>' ở cuối câu.
    - Tập từ vựng dự đoán V gồm tất cả token xuất hiện trong train_sentences cộng với '</s>' (không gồm '<s>').
    - Nếu k == 0.0 và gặp cặp Bigram hoặc ngữ cảnh chưa từng xuất hiện, trả về (inf, inf, |V|).
    """
    if not train_sentences:
        raise ValueError("train_sentences không được rỗng.")
    if not test_sentences:
        raise ValueError("test_sentences không được rỗng.")
    if k < 0.0:
        raise ValueError("Hệ số làm mịn k phải >= 0.0.")

    bos = "<s>"
    eos = "</s>"
    vocab: set[str] = {eos}
    bigram_counts: Counter[tuple[str, str]] = Counter()
    context_counts: Counter[str] = Counter()

    valid_train = 0
    for sent in train_sentences:
        tokens = sent.strip().split()
        if not tokens:
            continue
        valid_train += 1
        vocab.update(tokens)
        padded = [bos] + tokens + [eos]
        for i in range(1, len(padded)):
            ctx, tok = padded[i - 1], padded[i]
            bigram_counts[(ctx, tok)] += 1
            context_counts[ctx] += 1

    if valid_train == 0:
        raise ValueError("train_sentences phải chứa ít nhất một câu có token hợp lệ.")

    vocab_size = len(vocab)
    total_neg_log_prob = 0.0
    total_predicted = 0

    for sent in test_sentences:
        tokens = sent.strip().split()
        if not tokens:
            continue
        padded = [bos] + tokens + [eos]
        for i in range(1, len(padded)):
            ctx, tok = padded[i - 1], padded[i]
            if tok not in vocab:
                return math.inf, math.inf, vocab_size
            total_predicted += 1
            denom = context_counts[ctx] + k * vocab_size
            numer = bigram_counts[(ctx, tok)] + k
            if denom == 0.0 or numer == 0.0:
                return math.inf, math.inf, vocab_size
            prob = numer / denom
            total_neg_log_prob -= math.log(prob)

    if total_predicted == 0:
        raise ValueError("test_sentences phải chứa ít nhất một câu có token hợp lệ.")

    avg_nll = total_neg_log_prob / total_predicted
    perplexity = math.exp(avg_nll)
    return round(avg_nll, 6), round(perplexity, 6), vocab_size


def compare_ngram_k_and_underflow(
    train_sents: list[str],
    val_sents: list[str],
    test_sents: list[str],
    k_grid: tuple[float, ...] = (0.01, 0.1, 1.0),
) -> dict[str, float]:
    """Chọn best_k trên tập validation, đánh giá test và minh họa tràn số dưới log-space."""
    bos, eos, unk = "<s>", "</s>", "<UNK>"
    raw_toks = [s.strip().split() for s in train_sents if s.strip()]
    vocab = {tok for seq in raw_toks for tok in seq} | {eos, unk}
    bg: Counter[tuple[str, str]] = Counter()
    ctx_c: Counter[str] = Counter()
    for seq in raw_toks:
        padded = [bos] + seq + [eos]
        for i in range(1, len(padded)):
            bg[(padded[i - 1], padded[i])] += 1
            ctx_c[padded[i - 1]] += 1

    def eval_pp(sents: list[str], k: float) -> float:
        tot_lp, tot_n = 0.0, 0
        for s in sents:
            mapped = [t if t in vocab else unk for t in s.strip().split()]
            padded = [bos] + mapped + [eos]
            for i in range(1, len(padded)):
                c = padded[i - 1]
                p = (bg[(c, padded[i])] + k) / (ctx_c[c] + k * len(vocab))
                tot_lp += math.log(p)
                tot_n += 1
        return math.exp(-tot_lp / tot_n)

    val_pps = {k: eval_pp(val_sents, k) for k in k_grid}
    best_k = min(val_pps, key=lambda k: val_pps[k])
    test_pp = eval_pp(test_sents, best_k)
    direct = 1.0
    for _ in range(150):
        direct *= 0.005
    log_pp = math.exp(-(150 * math.log(0.005)) / 150)
    return {
        "best_k": float(best_k),
        "val_pp": round(val_pps[best_k], 4),
        "test_pp": round(test_pp, 4),
        "direct_underflow": direct,
        "log_space_pp": round(log_pp, 4),
    }


if __name__ == "__main__":
    train_corpus = [
        "tôi thích học_máy",
        "tôi học toán",
        "bạn thích toán",
    ]
    for k_val in (0.0, 1.0, 0.1):
        nll_seen, pp_seen, v_size = bigram_add_k_evaluate(train_corpus, ["tôi thích toán"], k=k_val)
        nll_unseen, pp_unseen, _ = bigram_add_k_evaluate(train_corpus, ["bạn học toán"], k=k_val)
        print(
            f"k={k_val}: |V|={v_size} | seen=(nll={nll_seen}, pp={pp_seen}) "
            f"| unseen=(nll={nll_unseen}, pp={pp_unseen})"
        )
