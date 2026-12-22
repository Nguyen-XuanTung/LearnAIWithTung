"""NLP-06: Named Entity Recognition (NER) thực hành với BIO Tagging, Span F1 và PyTorch BiLSTM."""

from __future__ import annotations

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


def span_counts(gold_sequences: list[list[str]], pred_sequences: list[list[str]]) -> tuple[int, int, int]:
    """Số thực thể trùng khớp, số thực thể đoán và số thực thể thật trên cả tập câu."""
    gold_set: set[tuple[int, int, int, str]] = set()
    pred_set: set[tuple[int, int, int, str]] = set()
    for i, (g_seq, p_seq) in enumerate(zip(gold_sequences, pred_sequences)):
        for s, e, t in bio_to_spans(g_seq):
            gold_set.add((i, s, e, t))
        for s, e, t in bio_to_spans(p_seq):
            pred_set.add((i, s, e, t))
    return len(gold_set & pred_set), len(pred_set), len(gold_set)


def compute_span_f1(gold_sequences: list[list[str]], pred_sequences: list[list[str]]) -> dict[str, float]:
    tp, n_pred, n_gold = span_counts(gold_sequences, pred_sequences)
    p = tp / n_pred if n_pred > 0 else 0.0
    r = tp / n_gold if n_gold > 0 else 0.0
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


def train_and_predict() -> dict[str, object]:
    """Chia dữ liệu, học ba mô hình và trả về nhãn dự đoán trên tập xác thực."""
    set_seed(SEED)
    sents, tag_seqs = build_ner_bio_dataset()
    tr_s, va_s, tr_t, va_t = train_test_split(sents, tag_seqs, test_size=0.25, random_state=SEED, shuffle=True)

    # Nhánh 1: DictVectorizer + LogisticRegression với cửa sổ một từ hai bên
    dv = DictVectorizer(sparse=True)
    X_sk_tr = dv.fit_transform([token_features(s, i) for s in tr_s for i in range(len(s))])
    y_sk_tr = [t for seq in tr_t for t in seq]
    clf = LogisticRegression(max_iter=500, random_state=SEED).fit(X_sk_tr, y_sk_tr)
    preds = {"LogReg cửa sổ ±1": [list(clf.predict(dv.transform([token_features(s, i) for i in range(len(s))])))
                                   for s in va_s]}

    # Nhánh 2 và 3: LSTM một chiều và hai chiều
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
    for name, bidir in [("LSTM một chiều", False), ("LSTM hai chiều", True)]:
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
        preds[name] = [[id2tag[int(pred_ids[i, t])] for t in range(len(va_s[i]))] for i in range(len(va_s))]
    return {"n_sentences": len(sents), "va_s": va_s, "va_t": va_t, "preds": preds}


def nam_confusion(va_s: list[list[str]], va_t: list[list[str]], pred: list[list[str]]) -> dict[str, dict[str, int]]:
    """Nhãn dự đoán cho từ "Nam" đứng sau "đến", tách theo loại thực thể đúng."""
    table: dict[str, dict[str, int]] = {}
    for toks, gold, p in zip(va_s, va_t, pred):
        if len(toks) > 3 and toks[2] == "đến" and toks[3] == "Nam":
            row = table.setdefault(gold[3][2:], {})
            row[p[3]] = row.get(p[3], 0) + 1
    return table


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def fmt_spans(tags: list[str]) -> str:
    return " ".join(f"({s}, {e}, {t})" for s, e, t in sorted(bio_to_spans(tags)))


def main() -> None:
    print("=== 1. Từ khoảng thực thể sang nhãn BIO ===")
    toks = ["Minh", "nhắc", "đến", "Nam", "Á", "Bank", "tuyển_dụng"]
    tags = spans_to_bio(len(toks), [(0, 0, "PER"), (3, 5, "ORG")])
    for tok, tag in zip(toks, tags):
        print(f"  {tok:<11}{tag}")
    print("Đọc ngược:", fmt_spans(tags))
    print("Chuyển nhãn sai trong O I-ORG:", count_illegal_bio_transitions(["O", "I-ORG"]))

    print("\n=== 2. Chấm theo token và theo thực thể ===")
    words = ["Lan", "làm", "ở", "FPT", "Software", "tại", "Huế"]
    gold = [["B-PER", "O", "O", "B-ORG", "I-ORG", "O", "B-LOC"]]
    pred_bad = [["B-PER", "O", "O", "B-ORG", "O", "O", "B-ORG"]]
    print(f"  {'từ':<10}{'đúng':<7}đoán")
    for w, g, p in zip(words, gold[0], pred_bad[0]):
        print(f"  {w:<10}{g:<7}{p}")
    print("Đúng:", fmt_spans(gold[0]))
    print("Đoán:", fmt_spans(pred_bad[0]))
    m = compute_span_f1(gold, pred_bad)
    print(f"Token đúng: {compute_token_accuracy(gold, pred_bad):.4f}")
    print(f"Thực thể: P {m['precision']:.4f}, R {m['recall']:.4f}, F1 {m['span_f1']:.4f}")

    r = train_and_predict()
    va_s, va_t = r["va_s"], r["va_t"]
    print(f"\n=== 3. {r['n_sentences']} câu tự sinh, {len(va_s)} câu xác thực ===")
    print(f"{'mô hình':<18}{'token':>7}{'F1':>7}{'sai BIO':>8}")
    all_o = [["O"] * len(t) for t in va_t]
    for name, pred in [("đoán toàn O", all_o), *r["preds"].items()]:
        f1 = compute_span_f1(va_t, pred)["span_f1"]
        ill = sum(count_illegal_bio_transitions(p) for p in pred)
        print(f"{name:<18}{compute_token_accuracy(va_t, pred):>7.4f}{f1:>7.4f}{ill:>8}")

    for name in ("LSTM một chiều", "LSTM hai chiều"):
        tp, n_pred, n_gold = span_counts(va_t, r["preds"][name])
        print(f"{name[5:].capitalize()}: trùng {tp}, đoán {n_pred}, thật {n_gold}")

    print("\n=== 4. Từ Nam sau đến: nhãn đúng -> nhãn đoán ===")
    for name in ("LSTM một chiều", "LSTM hai chiều"):
        print(f"{name}:")
        for ent, row in sorted(nam_confusion(va_s, va_t, r["preds"][name]).items()):
            print(f"  {ent}: " + ", ".join(f"{tag} {n}" for tag, n in sorted(row.items())))


if __name__ == "__main__":
    main()
