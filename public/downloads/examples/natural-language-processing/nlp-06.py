"""NLP-06: Gán nhãn chuỗi (POS Tagging, NER với lược đồ BIO và Span-level F1)."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: bio_encoding_and_spans | Mã hóa BIO, giải mã thực thể và tính Span-level F1 ===
def spans_to_bio(seq_len: int, spans: list[tuple[int, int, str]]) -> list[str]:
    """Chuyển danh sách thực thể (start, end, entity_type) sang chuỗi nhãn BIO.

    Quy ước: start và end tính theo chỉ số bao gồm cả hai đầu (inclusive).
    """
    if seq_len <= 0:
        raise ValueError("seq_len phải là số nguyên dương.")
    tags = ["O"] * seq_len
    for start, end, ent_type in spans:
        if start < 0 or end >= seq_len or start > end:
            raise ValueError(f"Span không hợp lệ ({start}, {end}) cho độ dài {seq_len}.")
        if not ent_type:
            raise ValueError("ent_type không được rỗng.")
        for pos in range(start, end + 1):
            if tags[pos] != "O":
                raise ValueError(f"Các span bị chồng lấn tại vị trí {pos}.")
        tags[start] = f"B-{ent_type}"
        for pos in range(start + 1, end + 1):
            tags[pos] = f"I-{ent_type}"
    return tags


def count_illegal_bio_transitions(tags: list[str]) -> int:
    """Đếm số lần chuyển nhãn BIO bất hợp lệ (ví dụ O -> I-ORG hoặc B-PER -> I-LOC)."""
    illegal = 0
    prev_type: str | None = None
    for tag in tags:
        if tag == "O":
            prev_type = None
        elif tag.startswith("B-"):
            prev_type = tag[2:]
        elif tag.startswith("I-"):
            cur_type = tag[2:]
            if prev_type != cur_type:
                illegal += 1
            prev_type = cur_type
        else:
            raise ValueError(f"Nhãn BIO không hợp lệ: '{tag}'")
    return illegal


def bio_to_spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Giải mã chuỗi nhãn BIO thành tập các thực thể (start, end, entity_type).

    Theo quy ước CoNLL/seqeval: nếu I-X xuất hiện sau O hoặc sau nhãn khác loại Y,
    nó bắt đầu một thực thể mới loại X tại vị trí đó.
    """
    spans: set[tuple[int, int, str]] = set()
    active_start: int | None = None
    active_type: str | None = None

    for idx, tag in enumerate(tags):
        if tag == "O":
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
                active_start, active_type = None, None
        elif tag.startswith("B-") and len(tag) > 2:
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
            active_start = idx
            active_type = tag[2:]
        elif tag.startswith("I-") and len(tag) > 2:
            cur_type = tag[2:]
            if active_start is not None and active_type == cur_type:
                continue
            if active_start is not None and active_type is not None:
                spans.add((active_start, idx - 1, active_type))
            active_start = idx
            active_type = cur_type
        else:
            raise ValueError(f"Nhãn BIO không hợp lệ: '{tag}'")

    if active_start is not None and active_type is not None:
        spans.add((active_start, len(tags) - 1, active_type))
    return spans


def compute_span_f1(
    gold_sequences: list[list[str]],
    pred_sequences: list[list[str]],
) -> dict[str, float | int]:
    """Tính Precision, Recall và F1 ở mức toàn thực thể (exact span match)."""
    if len(gold_sequences) != len(pred_sequences):
        raise ValueError("Số lượng câu giữa gold và pred phải bằng nhau.")

    gold_set: set[tuple[int, int, int, str]] = set()
    pred_set: set[tuple[int, int, int, str]] = set()
    for sent_idx, (g_seq, p_seq) in enumerate(zip(gold_sequences, pred_sequences)):
        if len(g_seq) != len(p_seq):
            raise ValueError(f"Câu {sent_idx} bị lệch độ dài: {len(g_seq)} != {len(p_seq)}.")
        for s, e, t in bio_to_spans(g_seq):
            gold_set.add((sent_idx, s, e, t))
        for s, e, t in bio_to_spans(p_seq):
            pred_set.add((sent_idx, s, e, t))

    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_token_accuracy(
    gold_sequences: list[list[str]],
    pred_sequences: list[list[str]],
) -> float:
    """Tính độ chính xác từng token trên toàn bộ các câu."""
    total = 0
    correct = 0
    for g_seq, p_seq in zip(gold_sequences, pred_sequences):
        for g, p in zip(g_seq, p_seq):
            total += 1
            if g == p:
                correct += 1
    return correct / total if total > 0 else 0.0


def verify_hand_example() -> None:
    """Kiểm chứng ví dụ tính tay BIO, Span F1 và Masked Cross-Entropy."""
    print("=== 1. Kiểm chứng ví dụ tính tay (BIO & Span-level F1) ===")
    tokens = ["Minh", "làm_việc", "tại", "FPT", "Software", "ở", "Hà_Nội"]
    gold_spans = [(0, 0, "PER"), (3, 4, "ORG"), (6, 6, "LOC")]
    gold_tags = spans_to_bio(len(tokens), gold_spans)
    pred_tags = ["B-PER", "O", "O", "B-ORG", "O", "O", "B-ORG"]

    tok_acc = compute_token_accuracy([gold_tags], [pred_tags])
    metrics = compute_span_f1([gold_tags], [pred_tags])
    print("Tokens   :", tokens)
    print("Gold BIO :", gold_tags)
    print("Pred BIO :", pred_tags)
    print(f"Token accuracy: {tok_acc:.4f} (5/7)")
    print(
        f"Span metrics  : TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}, "
        f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}"
    )

    # Kiểm chứng Masked Cross-Entropy với ignore_index=-100 trên 1 token thật + 1 token [PAD]
    logits = torch.tensor([[[0.0, 2.0, 0.0], [5.0, 0.0, 0.0]]], dtype=torch.float64)
    targets = torch.tensor([[1, -100]], dtype=torch.long)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    loss_val = float(loss_fn(logits.view(-1, 3), targets.view(-1)).item())
    print(f"Masked Cross-Entropy (1 token thật, 1 [PAD]): {loss_val:.4f}")


# === SNIPPET: vietnamese_sequence_dataset | Tạo dữ liệu POS và NER có ngữ cảnh phải để kiểm chứng BiRNN ===
def build_pos_disambiguation_dataset() -> tuple[list[list[str]], list[list[str]]]:
    """Tạo dữ liệu POS Tagging có tiền tố trái GIỐNG HỆT NHAU trước từ đa nghĩa.

    Nhờ tiền tố trái giống nhau ('Minh cần bàn ...', 'Lan thích đá ...'),
    mô hình một chiều trái-sang-phải không đủ thông tin tại vị trí từ đa nghĩa,
    buộc phải có ngữ cảnh bên phải từ BiRNN.
    """
    sentences: list[list[str]] = []
    tags: list[list[str]] = []

    subjects = ["Minh", "Lan", "Hùng", "Trang", "Nam", "Dũng", "Linh", "Khoa"]
    table_nouns_r = ["gỗ", "nhựa", "kính", "tròn", "mới", "vuông"]
    topics_r = ["kế_hoạch", "bài_tập", "dự_án", "giải_pháp", "lịch_học", "ngân_sách"]
    stone_adj_r = ["cứng", "nặng", "nhỏ", "trắng", "xám", "cuội"]
    sports_r = ["bóng", "cầu", "bóng_bàn", "cầu_mây", "bi", "gôn"]
    fish_r = ["cá", "tôm", "mực", "cua"]
    phrase_r = ["hỏi", "chuyện", "thơ", "văn"]
    time_r = ["nay", "sớm", "mai", "qua"]
    light_r = ["đèn", "trăng", "nắng", "điện"]

    for s in subjects:
        # Cặp 1: 'bàn' (N vs V) với tiền tố giống hệt '[s, "cần", "bàn", ...]'
        for adj in table_nouns_r:
            sentences.append([s, "cần", "bàn", adj, "cho", "phòng", "học"])
            tags.append(["Np", "V", "N", "A", "E", "N", "V"])
        for tp in topics_r:
            sentences.append([s, "cần", "bàn", tp, "với", "nhóm", "ngay"])
            tags.append(["Np", "V", "V", "N", "E", "N", "R"])

        # Cặp 2: 'đá' (N vs V) với tiền tố giống hệt '[s, "thích", "đá", ...]'
        for st in stone_adj_r:
            sentences.append([s, "thích", "đá", st, "trên", "bãi", "biển"])
            tags.append(["Np", "V", "N", "A", "E", "N", "N"])
        for sp in sports_r:
            sentences.append([s, "thích", "đá", sp, "sau", "giờ", "học"])
            tags.append(["Np", "V", "V", "N", "E", "N", "V"])

        # Cặp 3: 'câu' (N vs V) với tiền tố giống hệt '[s, "muốn", "câu", ...]'
        for f_item in fish_r:
            sentences.append([s, "muốn", "câu", f_item, "ngoài", "hồ", "lớn"])
            tags.append(["Np", "V", "V", "N", "E", "N", "A"])
        for ph in phrase_r:
            sentences.append([s, "muốn", "câu", ph, "ngắn", "dễ", "nhớ"])
            tags.append(["Np", "V", "N", "N", "A", "A", "V"])

        # Cặp 4: 'sáng' (N vs A) với tiền tố giống hệt '["phòng", "học", "sáng", ...]'
        for tm in time_r:
            sentences.append(["phòng", "học", "sáng", tm, "có", s, "trực"])
            tags.append(["N", "V", "N", "P", "V", "Np", "V"])
        for lt in light_r:
            sentences.append(["phòng", "học", "sáng", lt, "nhờ", s, "mở_cửa"])
            tags.append(["N", "V", "A", "N", "E", "Np", "V"])

    return sentences, tags


def build_ner_bio_dataset() -> tuple[list[list[str]], list[list[str]]]:
    """Tạo tập dữ liệu NER BIO tiếng Việt có ranh giới và loại thực thể phụ thuộc ngữ cảnh phải."""
    sentences: list[list[str]] = []
    tags: list[list[str]] = []

    subjects = ["Minh", "Lan", "Hùng", "Trang", "Dũng", "Khoa", "Thảo", "Ngọc"]
    verbs = ["nhắc", "nói", "viết", "kể"]
    tails_per = ["trong_lớp", "hôm_qua", "rất_vui", "ở_nhà"]
    tails_loc = ["trên_bản_đồ", "mùa_nắng", "rất_rộng", "gần_biển"]
    tails_org = ["tuyển_dụng", "mở_chi_nhánh", "tài_trợ", "đầu_tư"]

    # Nhóm 1: Tiền tố GIỐNG HỆT '[s, v, "đến", "Nam", ...]' nhưng Nam là B-PER, B-LOC (Nam Bộ), hoặc B-ORG (Nam Á Bank)
    for s in subjects:
        for v in verbs:
            for tl in tails_per:
                toks = [s, v, "đến", "Nam", tl]
                sentences.append(toks)
                tags.append(spans_to_bio(len(toks), [(0, 0, "PER"), (3, 3, "PER")]))

            for tl in tails_loc:
                toks = [s, v, "đến", "Nam", "Bộ", tl]
                sentences.append(toks)
                tags.append(spans_to_bio(len(toks), [(0, 0, "PER"), (3, 4, "LOC")]))

            for tl in tails_org:
                toks = [s, v, "đến", "Nam", "Á", "Bank", tl]
                sentences.append(toks)
                tags.append(spans_to_bio(len(toks), [(0, 0, "PER"), (3, 5, "ORG")]))

    # Nhóm 2: Tiền tố GIỐNG HỆT '[s, "tìm_hiểu", "về", "Bách_khoa", ...]' (O vs B-ORG)
    for s in subjects:
        for tail in ["toàn_thư", "lịch_sử", "khoa_học"]:
            toks = [s, "tìm_hiểu", "về", "từ_điển", "Bách_khoa", tail]
            sentences.append(toks)
            tags.append(spans_to_bio(len(toks), [(0, 0, "PER")]))

        for loc_suffix in ["Hà_Nội", "Đà_Nẵng", "Sài_Gòn"]:
            toks = [s, "tìm_hiểu", "về", "Đại_học", "Bách_khoa", loc_suffix]
            sentences.append(toks)
            tags.append(spans_to_bio(len(toks), [(0, 0, "PER"), (3, 5, "ORG")]))

    # Nhóm 3: Tiền tố GIỐNG HỆT '[s, "ghé", "qua", "Hà", ...]' (PER vs LOC vs ORG)
    for s in subjects:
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


# === SNIPPET: birnn_sequence_labeler | Huấn luyện và so sánh TokenLinear, UniRNN và BiRNN cho POS & NER ===
class SequenceLabeler(nn.Module):
    """Mô hình gán nhãn chuỗi hỗ trợ 3 chế độ: token_only, uni_rnn, bi_rnn."""

    def __init__(
        self,
        vocab_size: int,
        num_tags: int,
        emb_dim: int = 24,
        hidden_dim: int = 32,
        mode: str = "bi_rnn",
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        if mode == "token_only":
            self.rnn = None
            feat_dim = emb_dim
        elif mode == "uni_rnn":
            self.rnn = nn.RNN(emb_dim, hidden_dim, batch_first=True, bidirectional=False)
            feat_dim = hidden_dim
        elif mode == "bi_rnn":
            self.rnn = nn.RNN(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
            feat_dim = 2 * hidden_dim
        else:
            raise ValueError(f"Chế độ không hỗ trợ: {mode}")
        self.classifier = nn.Linear(feat_dim, num_tags)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (N, T) -> emb: (N, T, emb_dim)
        emb = self.embedding(input_ids)
        if self.rnn is None:
            feats = emb
        else:
            lengths = (input_ids != self.pad_id).sum(dim=1).clamp(min=1).cpu()
            packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
            packed_out, _ = self.rnn(packed)
            feats, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=input_ids.size(1))
        return self.classifier(feats)  # logits: (N, T, num_tags)


def encode_and_pad(
    sentences: list[list[str]],
    tag_seqs: list[list[str]],
    word2id: dict[str, int],
    tag2id: dict[str, int],
    max_len: int,
    pad_id: int = 0,
    unk_id: int = 1,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Mã hóa chuỗi từ và nhãn thành tensor (N, T) có đệm padding và ignore_index."""
    n = len(sentences)
    x_arr = np.full((n, max_len), pad_id, dtype=np.int64)
    y_arr = np.full((n, max_len), ignore_index, dtype=np.int64)
    lengths: list[int] = []
    for i, (toks, tgs) in enumerate(zip(sentences, tag_seqs)):
        seq_l = min(len(toks), max_len)
        lengths.append(seq_l)
        for t in range(seq_l):
            x_arr[i, t] = word2id.get(toks[t], unk_id)
            y_arr[i, t] = tag2id[tgs[t]]
    return torch.from_numpy(x_arr), torch.from_numpy(y_arr), lengths


def run_sequence_labeling_experiment(
    sentences: list[list[str]],
    tag_seqs: list[list[str]],
    task_name: str,
    is_bio: bool,
    epochs: int = 45,
) -> dict[str, dict[str, float]]:
    """Chia train/val, huấn luyện 3 kiến trúc và đánh giá kết quả."""
    idx_all = np.arange(len(sentences))
    tr_idx, va_idx = train_test_split(idx_all, test_size=0.25, random_state=SEED, shuffle=True)

    tr_sents = [sentences[i] for i in tr_idx]
    tr_tags = [tag_seqs[i] for i in tr_idx]
    va_sents = [sentences[i] for i in va_idx]
    va_tags = [tag_seqs[i] for i in va_idx]

    word2id = {"[PAD]": 0, "[UNK]": 1}
    for s in tr_sents:
        for w in s:
            if w not in word2id:
                word2id[w] = len(word2id)

    unique_tags = sorted({tg for seq in tr_tags for tg in seq})
    tag2id = {tg: idx for idx, tg in enumerate(unique_tags)}
    id2tag = {idx: tg for tg, idx in tag2id.items()}
    max_len = max(len(s) for s in sentences)

    x_tr, y_tr, _ = encode_and_pad(tr_sents, tr_tags, word2id, tag2id, max_len)
    x_va, y_va, va_lengths = encode_and_pad(va_sents, va_tags, word2id, tag2id, max_len)
    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    summary: dict[str, dict[str, float]] = {}

    print(f"\n=== {task_name} (train={len(tr_sents)}, val={len(va_sents)}, vocab={len(word2id)}, tags={len(tag2id)}) ===")
    for mode in ("token_only", "uni_rnn", "bi_rnn"):
        torch.manual_seed(SEED)
        model = SequenceLabeler(
            vocab_size=len(word2id),
            num_tags=len(tag2id),
            emb_dim=24,
            hidden_dim=32,
            mode=mode,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=8e-3)
        for _ in range(epochs):
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits.view(-1, len(tag2id)), yb.view(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_va)
            val_loss = float(criterion(val_logits.view(-1, len(tag2id)), y_va.view(-1)).item())
            pred_ids = val_logits.argmax(dim=-1).numpy()

        pred_seqs: list[list[str]] = []
        for i, seq_l in enumerate(va_lengths):
            pred_seqs.append([id2tag[int(pred_ids[i, t])] for t in range(seq_l)])

        tok_acc = compute_token_accuracy(va_tags, pred_seqs)
        row: dict[str, float] = {"val_loss": val_loss, "token_acc": tok_acc}

        if is_bio:
            span_m = compute_span_f1(va_tags, pred_seqs)
            illegal_cnt = sum(count_illegal_bio_transitions(p) for p in pred_seqs)
            row["span_p"] = float(span_m["precision"])
            row["span_r"] = float(span_m["recall"])
            row["span_f1"] = float(span_m["f1"])
            row["illegal_bio"] = float(illegal_cnt)
            print(
                f"{mode:10s} | val_loss={val_loss:.4f} | token_acc={tok_acc:.4f} | "
                f"span_P={row['span_p']:.4f}, span_R={row['span_r']:.4f}, span_F1={row['span_f1']:.4f} | "
                f"illegal_BIO={illegal_cnt}"
            )
            if mode == "bi_rnn":
                print("  Ví dụ suy luận BiRNN NER trên 2 câu validation:")
                for idx_ex in (0, min(5, len(va_sents) - 1)):
                    print("   ", list(zip(va_sents[idx_ex], va_tags[idx_ex], pred_seqs[idx_ex])))
        else:
            ambig_words = {"bàn", "đá", "câu", "sáng"}
            amb_total, amb_ok = 0, 0
            for sent, g_seq, p_seq in zip(va_sents, va_tags, pred_seqs):
                for tok, g, p in zip(sent, g_seq, p_seq):
                    if tok in ambig_words:
                        amb_total += 1
                        if g == p:
                            amb_ok += 1
            amb_acc = amb_ok / amb_total if amb_total > 0 else 0.0
            row["ambig_acc"] = amb_acc
            print(
                f"{mode:10s} | val_loss={val_loss:.4f} | token_acc={tok_acc:.4f} | "
                f"ambig_words_acc={amb_acc:.4f} ({amb_ok}/{amb_total})"
            )

        summary[mode] = row
    return summary


def main() -> None:
    set_seed(SEED)
    verify_hand_example()

    pos_sents, pos_tags = build_pos_disambiguation_dataset()
    run_sequence_labeling_experiment(pos_sents, pos_tags, task_name="2. POS Tagging (khử nhập nhằng ngữ cảnh)", is_bio=False, epochs=40)

    ner_sents, ner_tags = build_ner_bio_dataset()
    run_sequence_labeling_experiment(ner_sents, ner_tags, task_name="3. NER tiếng Việt với BIO & Span-level F1", is_bio=True, epochs=45)


if __name__ == "__main__":
    main()
