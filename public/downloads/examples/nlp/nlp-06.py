"""NLP-06: Named Entity Recognition (NER) thực hành với BIO Tagging, Span F1 và PyTorch BiLSTM."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: bio_span_metrics | Chuyển đổi BIO tagging, phát hiện chuyển nhãn lỗi và chấm Span F1 ===
def spans_to_bio(seq_len: int, spans: list[tuple[int, int, str]]) -> list[str]:
    tags = ["O"] * seq_len
    for start, end, ent_type in spans:
        if start < 0 or end >= seq_len or start > end:
            raise ValueError(f"Span không hợp lệ ({start}, {end}) với seq_len={seq_len}.")
        tags[start] = f"B-{ent_type}"
        for pos in range(start + 1, end + 1):
            tags[pos] = f"I-{ent_type}"
    return tags


def bio_to_spans(tags: list[str]) -> set[tuple[int, int, str]]:
    spans: set[tuple[int, int, str]] = set()
    active_start: int | None = None
    active_type: str | None = None
    for idx, tag in enumerate(tags):
        if tag == "O":
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
                active_start, active_type = None, None
        elif tag.startswith("B-"):
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
            active_start, active_type = idx, tag[2:]
        elif tag.startswith("I-"):
            cur_type = tag[2:]
            if active_start is not None and active_type == cur_type:
                continue
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
            active_start, active_type = idx, cur_type
    if active_start is not None and active_type is not None:
        spans.add((active_start, len(tags) - 1, active_type))
    return spans


def count_illegal_bio_transitions(tags: list[str]) -> int:
    illegal = 0
    prev_type: str | None = None
    for tag in tags:
        if tag == "O":
            prev_type = None
        elif tag.startswith("B-"):
            prev_type = tag[2:]
        elif tag.startswith("I-"):
            cur = tag[2:]
            if prev_type != cur:
                illegal += 1
            prev_type = cur
    return illegal


def compute_span_f1(gold_sequences: list[list[str]], pred_sequences: list[list[str]]) -> dict[str, float]:
    gold_set: set[tuple[int, int, int, str]] = set()
    pred_set: set[tuple[int, int, int, str]] = set()
    for i, (g_seq, p_seq) in enumerate(zip(gold_sequences, pred_sequences)):
        for s, e, t in bio_to_spans(g_seq):
            gold_set.add((i, s, e, t))
        for s, e, t in bio_to_spans(p_seq):
            pred_set.add((i, s, e, t))
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "span_f1": round(f1, 4)}


def compute_token_accuracy(gold_sequences: list[list[str]], pred_sequences: list[list[str]]) -> float:
    correct = sum(g == p for gs, ps in zip(gold_sequences, pred_sequences) for g, p in zip(gs, ps))
    total = sum(len(gs) for gs in gold_sequences)
    return round(correct / max(1, total), 4)


# === SNIPPET: ner_dataset | Tập dữ liệu NER tiếng Việt có nhập nhằng ngữ cảnh phải ===
def build_ner_bio_dataset() -> tuple[list[list[str]], list[list[str]]]:
    sentences: list[list[str]] = []
    tags: list[list[str]] = []
    subjects = ["Minh", "Lan", "Hùng", "Trang", "Dũng", "Khoa", "Thảo", "Ngọc"]
    verbs = ["nhắc", "nói", "viết", "kể"]

    for s in subjects:
        for v in verbs:
            for tl in ["trong_lớp", "hôm_qua", "rất_vui", "ở_nhà"]:
                toks = [s, v, "đến", "Nam", tl]
                sentences.append(toks)
                tags.append(spans_to_bio(len(toks), [(0, 0, "PER"), (3, 3, "PER")]))
            for tl in ["trên_bản_đồ", "mùa_nắng", "rất_rộng", "gần_biển"]:
                toks = [s, v, "đến", "Nam", "Bộ", tl]
                sentences.append(toks)
                tags.append(spans_to_bio(len(toks), [(0, 0, "PER"), (3, 4, "LOC")]))
            for tl in ["tuyển_dụng", "mở_chi_nhánh", "tài_trợ", "đầu_tư"]:
                toks = [s, v, "đến", "Nam", "Á", "Bank", tl]
                sentences.append(toks)
                tags.append(spans_to_bio(len(toks), [(0, 0, "PER"), (3, 5, "ORG")]))
        for tl in ["ăn_tối", "làm_bài"]:
            toks_p = [s, "ghé", "qua", "nhà", "Hà", tl]
            sentences.append(toks_p)
            tags.append(spans_to_bio(len(toks_p), [(0, 0, "PER"), (4, 4, "PER")]))
            toks_l = [s, "ghé", "qua", "tỉnh", "Hà", "Nam", tl]
            sentences.append(toks_l)
            tags.append(spans_to_bio(len(toks_l), [(0, 0, "PER"), (4, 5, "LOC")]))
            toks_o = [s, "ghé", "qua", "FPT", "Software", tl]
            sentences.append(toks_o)
            tags.append(spans_to_bio(len(toks_o), [(0, 0, "PER"), (3, 4, "ORG")]))
    return sentences, tags


# === SNIPPET: bilstm_vs_sklearn | So sánh Sklearn Feature Baseline, UniLSTM và BiLSTM ===
class BiLSTMTagger(nn.Module):
    """Mô hình gắn nhãn chuỗi NER dùng nn.LSTM hai chiều và pack_padded_sequence."""

    def __init__(self, vocab_size: int, num_tags: int, emb_dim: int = 24, hidden_dim: int = 32, bidirectional: bool = True) -> None:
        super().__init__()
        self.pad_id = 0
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.classifier = nn.Linear(out_dim, num_tags)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids)
        lengths = (input_ids != self.pad_id).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        feats, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=input_ids.size(1))
        return self.classifier(feats)


def token_features(sent: list[str], idx: int) -> dict[str, object]:
    """Trích xuất đặc trưng cửa sổ +-1 cho baseline LogisticRegression."""
    tok = sent[idx]
    return {
        "word": tok.lower(),
        "is_title": tok[0].isupper(),
        "prev_word": sent[idx - 1].lower() if idx > 0 else "<BOS>",
        "next_word": sent[idx + 1].lower() if idx + 1 < len(sent) else "<EOS>",
    }


def main() -> None:
    set_seed(SEED)
    print("=== 1. Kiểm chứng Token Accuracy vs Span F1 ===")
    gold = [["B-PER", "O", "O", "B-ORG", "I-ORG", "O", "B-LOC"]]
    pred_bad = [["B-PER", "O", "O", "B-ORG", "O", "O", "B-ORG"]]
    print(f"Token Accuracy={compute_token_accuracy(gold, pred_bad)} (cao giả tạo!) vs Span F1={compute_span_f1(gold, pred_bad)}")

    sents, tag_seqs = build_ner_bio_dataset()
    tr_s, va_s, tr_t, va_t = train_test_split(sents, tag_seqs, test_size=0.25, random_state=SEED, shuffle=True)

    # Nhánh 1: Baseline scikit-learn DictVectorizer + LogisticRegression
    dv = DictVectorizer(sparse=True)
    X_sk_tr = dv.fit_transform([token_features(s, i) for s in tr_s for i in range(len(s))])
    y_sk_tr = [t for seq in tr_t for t in seq]
    clf = LogisticRegression(max_iter=500, random_state=SEED).fit(X_sk_tr, y_sk_tr)
    sk_preds = [list(clf.predict(dv.transform([token_features(s, i) for i in range(len(s))]))) for s in va_s]
    sk_m = compute_span_f1(va_t, sk_preds)
    sk_ill = sum(count_illegal_bio_transitions(p) for p in sk_preds)

    # Nhánh 2 & 3: PyTorch UniLSTM vs BiLSTM
    word2id = {"[PAD]": 0, "[UNK]": 1}
    for s in tr_s:
        for w in s:
            if w not in word2id:
                word2id[w] = len(word2id)
    tags_sorted = sorted({t for seq in tr_t for t in seq})
    tag2id = {t: i for i, t in enumerate(tags_sorted)}
    id2tag = {i: t for t, i in tag2id.items()}
    max_len = max(len(s) for s in sents)

    def encode(ss: list[list[str]], ts: list[list[str]]) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.zeros((len(ss), max_len), dtype=np.int64)
        y = np.full((len(ss), max_len), -100, dtype=np.int64)
        for r, (toks, tgs) in enumerate(zip(ss, ts)):
            for c, (w, tg) in enumerate(zip(toks, tgs)):
                x[r, c] = word2id.get(w, 1)
                y[r, c] = tag2id[tg]
        return torch.from_numpy(x), torch.from_numpy(y)

    x_tr, y_tr = encode(tr_s, tr_t)
    x_va, _ = encode(va_s, va_t)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    results = [
        {"model": "Sklearn LogReg (+-1)", "token_acc": compute_token_accuracy(va_t, sk_preds), **sk_m, "illegal_bio": sk_ill}
    ]
    for name, bidir in [("PyTorch UniLSTM", False), ("PyTorch BiLSTM", True)]:
        set_seed(SEED)
        model = BiLSTMTagger(len(word2id), len(tag2id), bidirectional=bidir)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(40):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = criterion(model(xb).view(-1, len(tag2id)), yb.view(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        model.eval()
        with torch.no_grad():
            pred_ids = model(x_va).argmax(dim=-1).numpy()
        preds = [[id2tag[int(pred_ids[i, t])] for t in range(len(va_s[i]))] for i in range(len(va_s))]
        m = compute_span_f1(va_t, preds)
        ill = sum(count_illegal_bio_transitions(p) for p in preds)
        results.append({"model": name, "token_acc": compute_token_accuracy(va_t, preds), **m, "illegal_bio": ill})

    print(f"\n=== 2. So sánh trên tập Validation ({len(va_s)} câu) ===")
    for r in results:
        print(f"  {r['model']:22s} | TokenAcc={r['token_acc']:.4f} | SpanF1={r['span_f1']:.4f} | IllegalBIO={r['illegal_bio']}")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar([r["model"] for r in results], [r["span_f1"] for r in results], color=["#64748b", "#d97706", "#16a34a"])
    ax.set_ylim(0.0, 1.1)
    ax.set_ylabel("Span-level F1")
    ax.set_title("Độ chính xác thực thể NER theo kiến trúc")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
