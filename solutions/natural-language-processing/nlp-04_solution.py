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
