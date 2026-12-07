"""Lời giải đầy đủ cho bài tập NLP-06: Named Entity Recognition (NER) thực hành."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TAG2ID = {"<PAD>": 0, "O": 1, "B-PER": 2, "I-PER": 3, "B-ORG": 4, "I-ORG": 5, "B-LOC": 6, "I-LOC": 7}
ID2TAG = {v: k for k, v in TAG2ID.items()}


def bio_to_spans(tags: list[str]) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    start, cur_type = None, None
    for idx, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_type is not None and start is not None:
                spans.append((start, idx - 1, cur_type))
            start, cur_type = idx, tag[2:]
        elif tag.startswith("I-"):
            tp = tag[2:]
            if cur_type != tp:
                if cur_type is not None and start is not None:
                    spans.append((start, idx - 1, cur_type))
                start, cur_type = idx, tp
        else:
            if cur_type is not None and start is not None:
                spans.append((start, idx - 1, cur_type))
            start, cur_type = None, None
    if cur_type is not None and start is not None:
        spans.append((start, len(tags) - 1, cur_type))
    return spans


def count_illegal_bio_transitions(tags: list[str]) -> int:
    errs = 0
    prev = "O"
    for cur in tags:
        if cur.startswith("I-"):
            tp = cur[2:]
            if prev == "O" or prev[2:] != tp:
                errs += 1
        prev = cur
    return errs


def compute_span_f1(gold_seqs: list[list[str]], pred_seqs: list[list[str]]) -> dict[str, float]:
    gold_set = {(i, s, e, tp) for i, seq in enumerate(gold_seqs) for s, e, tp in bio_to_spans(seq)}
    pred_set = {(i, s, e, tp) for i, seq in enumerate(pred_seqs) for s, e, tp in bio_to_spans(seq)}
    tp_cnt = len(gold_set & pred_set)
    p = tp_cnt / len(pred_set) if pred_set else 0.0
    r = tp_cnt / len(gold_set) if gold_set else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "span_f1": round(f1, 4)}


def enforce_valid_bio(tags: list[str]) -> list[str]:
    fixed: list[str] = []
    prev = "O"
    for cur in tags:
        if cur.startswith("I-"):
            tp = cur[2:]
            if prev == "O" or prev[2:] != tp:
                cur = f"B-{tp}"
        fixed.append(cur)
        prev = cur
    return fixed


class LSTMTagger(nn.Module):
    def __init__(self, vocab_size: int, num_tags: int, emb_dim: int = 24, hidden_dim: int = 32, bidirectional: bool = True) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, num_tags)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self.emb(x))
        return self.fc(out)


def main() -> None:
    sample_tags = ["B-PER", "I-PER", "B-PER", "O", "I-LOC"]
    assert bio_to_spans(sample_tags) == [(0, 1, "PER"), (2, 2, "PER"), (4, 4, "LOC")]
    assert count_illegal_bio_transitions(sample_tags) == 1
    print("Ex1 spans=", bio_to_spans(sample_tags), "illegal=", count_illegal_bio_transitions(sample_tags))

    g = [["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC"]]
    p = [["B-PER", "O", "O", "B-ORG", "B-ORG", "O", "B-LOC"]]
    tok_acc = sum(a == b for a, b in zip(g[0], p[0])) / len(g[0])
    sf1 = compute_span_f1(g, p)
    assert tok_acc > 0.7 and sf1["span_f1"] < 0.4
    print(f"Ex2 TokenAcc={tok_acc:.4f} vs SpanF1={sf1}")

    # Bài 3 & 4: Dữ liệu có nhập nhằng ngữ cảnh bên phải ('Nam', 'Bình') với Train/Val tách biệt
    torch.manual_seed(42)
    train_data = [
        (["Gặp", "Nam", "làm", "tại", "FPT"], ["O", "B-PER", "O", "O", "B-ORG"]),
        (["Gặp", "Nam", "sống", "ở", "Huế"], ["O", "B-PER", "O", "O", "B-LOC"]),
        (["Gặp", "Nam", "Định", "sáng", "nay"], ["O", "B-LOC", "I-LOC", "O", "O"]),
        (["Gặp", "Nam", "Từ_Liêm", "hôm", "qua"], ["O", "B-LOC", "I-LOC", "O", "O"]),
        (["Hẹn", "Bình", "họp", "tại", "ACB"], ["O", "B-PER", "O", "O", "B-ORG"]),
        (["Hẹn", "Bình", "công_tác", "ở", "Đà_Nẵng"], ["O", "B-PER", "O", "O", "B-LOC"]),
        (["Hẹn", "Bình", "Dương", "chiều", "nay"], ["O", "B-LOC", "I-LOC", "O", "O"]),
        (["Hẹn", "Bình", "Thạnh", "trưa", "nay"], ["O", "B-LOC", "I-LOC", "O", "O"]),
    ] * 8
    val_data = [
        (["Gặp", "Nam", "công_tác", "tại", "ACB"], ["O", "B-PER", "O", "O", "B-ORG"]),
        (["Gặp", "Nam", "Định", "hôm", "qua"], ["O", "B-LOC", "I-LOC", "O", "O"]),
        (["Hẹn", "Bình", "sống", "ở", "Đà_Nẵng"], ["O", "B-PER", "O", "O", "B-LOC"]),
        (["Hẹn", "Bình", "Dương", "hôm", "qua"], ["O", "B-LOC", "I-LOC", "O", "O"]),
    ] * 4

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for words, _ in train_data:
        for w in words:
            if w not in vocab:
                vocab[w] = len(vocab)

    def encode_ner(dataset: list[tuple[list[str], list[str]]], max_t: int = 6):
        X_m = torch.zeros((len(dataset), max_t), dtype=torch.long)
        Y_m = torch.zeros((len(dataset), max_t), dtype=torch.long)
        ls, gs = [], []
        for i, (words, tags) in enumerate(dataset):
            ls.append(len(words))
            gs.append(tags)
            for j, (w, t) in enumerate(zip(words, tags)):
                X_m[i, j] = vocab.get(w, 1)
                Y_m[i, j] = TAG2ID[t]
        return X_m, Y_m, ls, gs

    X_tr, Y_tr, _, _ = encode_ner(train_data)
    X_va, _, lens_va, golds_va = encode_ner(val_data)

    for name, bidir in (("UniLSTM", False), ("BiLSTM", True)):
        torch.manual_seed(42)
        m = LSTMTagger(len(vocab), len(TAG2ID), bidirectional=bidir)
        opt = torch.optim.Adam(m.parameters(), lr=0.02)
        for _ in range(80):
            opt.zero_grad()
            logits = m(X_tr)
            loss = F.cross_entropy(logits.view(-1, len(TAG2ID)), Y_tr.view(-1), ignore_index=0)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            pred_ids = m(X_va).argmax(dim=-1).tolist()
        pred_seqs = [[ID2TAG[tid] for tid in pred_ids[i][: lens_va[i]]] for i in range(len(val_data))]
        metrics = compute_span_f1(golds_va, pred_seqs)
        ill = sum(count_illegal_bio_transitions(s) for s in pred_seqs)
        print(f"Ex3&4 {name:7s}: Val SpanF1={metrics['span_f1']:.4f} | IllegalBIO={ill}")

    repaired = enforce_valid_bio(["O", "I-ORG", "B-PER", "I-LOC"])
    assert repaired == ["O", "B-ORG", "B-PER", "B-LOC"] and count_illegal_bio_transitions(repaired) == 0
    print("Ex5 repaired=", repaired)


if __name__ == "__main__":
    main()
