"""NLP-10: Mô hình ngôn ngữ Transformer (BERT Encoder/MLM và GPT Decoder/CLM)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: masks_and_mlm_clm_hand | Khởi tạo mặt nạ BERT/GPT, che token 80/10/10 và kiểm chứng ví dụ tính tay ===
def build_attention_mask(
    seq_len: int,
    is_causal: bool,
    pad_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tạo mặt nạ chú ý cộng (additive mask) kích thước (N, 1, T, T).

    Giá trị 0.0 là vị trí hợp lệ, -inf là vị trí bị che (tương lai hoặc [PAD]).
    """
    batch_size = pad_mask.shape[0] if pad_mask is not None else 1
    device = pad_mask.device if pad_mask is not None else torch.device("cpu")

    mask = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=torch.float32, device=device)
    if is_causal:
        # Tam giác trên (diagonal=1) che các vị trí tương lai j > i
        future = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
        mask = mask.masked_fill(future.unsqueeze(0).unsqueeze(0), float("-inf"))
    if pad_mask is not None:
        # pad_mask dạng (N, T) với True tại [PAD] -> che cột khóa j bị đệm
        mask = mask.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
    return mask


def apply_bert_masking(
    input_ids: torch.Tensor,
    mask_token_id: int,
    vocab_size: int,
    special_token_ids: set[int],
    rng: np.random.Generator,
    mask_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Áp dụng quy tắc che token 80/10/10 của BERT MLM.

    - Chỉ chọn token không thuộc special_token_ids với xác suất mask_prob.
    - Trong các vị trí được chọn: 80% thay bằng [MASK], 10% đổi sang token ngẫu nhiên, 10% giữ nguyên.
    - Nhãn mlm_labels đặt bằng -100 ở các vị trí không được chọn để CrossEntropyLoss bỏ qua.
    """
    masked_ids = input_ids.clone()
    mlm_labels = torch.full_like(input_ids, -100)
    non_special_pool = [i for i in range(vocab_size) if i not in special_token_ids]

    bsz, seq_len = input_ids.shape
    for b in range(bsz):
        candidates = [t for t in range(seq_len) if int(input_ids[b, t].item()) not in special_token_ids]
        if not candidates:
            continue
        selected = [t for t in candidates if rng.random() < mask_prob]
        if not selected:
            selected = [int(rng.choice(candidates))]

        for t in selected:
            orig_id = int(input_ids[b, t].item())
            mlm_labels[b, t] = orig_id
            p = rng.random()
            if p < 0.80:
                masked_ids[b, t] = mask_token_id
            elif p < 0.90:
                masked_ids[b, t] = int(rng.choice(non_special_pool))
            else:
                masked_ids[b, t] = orig_id

    return masked_ids, mlm_labels


def verify_hand_example() -> None:
    """Kiểm chứng ví dụ tính tay về mặt nạ BERT vs GPT và mất mát MLM vs CLM."""
    # Phần A: So sánh trọng số Attention trên chuỗi 4 token ["[CLS]", "trời", "mưa", "[PAD]"] với d_k = 4
    qkv = torch.tensor(
        [[
            [2.0, 0.0, 0.0, 0.0],  # t=0: [CLS]
            [0.0, 2.0, 0.0, 0.0],  # t=1: trời
            [0.0, 2.0, 2.0, 0.0],  # t=2: mưa
            [5.0, 5.0, 5.0, 5.0],  # t=3: [PAD] (nhiễu lớn để kiểm tra mặt nạ)
        ]],
        dtype=torch.float32,
    )
    pad_mask = torch.tensor([[False, False, False, True]])
    d_k = qkv.shape[-1]
    raw_scores = torch.matmul(qkv, qkv.transpose(-2, -1)) / math.sqrt(d_k)

    bert_mask = build_attention_mask(seq_len=4, is_causal=False, pad_mask=pad_mask).squeeze(1)
    gpt_mask = build_attention_mask(seq_len=4, is_causal=True, pad_mask=pad_mask).squeeze(1)

    bert_weights = torch.softmax(raw_scores + bert_mask, dim=-1)
    gpt_weights = torch.softmax(raw_scores + gpt_mask, dim=-1)
    bert_out = torch.matmul(bert_weights, qkv)
    gpt_out = torch.matmul(gpt_weights, qkv)

    print("=== 1. Kiểm chứng ví dụ tính tay ===")
    print("Row t=1 ('trời') raw scores / sqrt(4):", np.round(raw_scores[0, 1].numpy(), 4))
    print("BERT (2 chiều) weights[t=1] :", np.round(bert_weights[0, 1].numpy(), 4))
    print("BERT output[t=1]            :", np.round(bert_out[0, 1].numpy(), 4))
    print("GPT (causal) weights[t=1]   :", np.round(gpt_weights[0, 1].numpy(), 4))
    print("GPT output[t=1]             :", np.round(gpt_out[0, 1].numpy(), 4))

    # Phần B: Kiểm chứng MLM Loss vs CLM Loss và Perplexity trên từ vựng 4 token
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    mlm_logits = torch.tensor([[0.0, 1.0, 2.0, 0.0]], dtype=torch.float32)
    mlm_target = torch.tensor([2], dtype=torch.long)
    mlm_loss = float(criterion(mlm_logits, mlm_target).item())

    clm_logits = torch.tensor(
        [
            [0.0, 1.5, 0.5, 0.0],
            [0.0, 1.0, 2.0, 0.0],
        ],
        dtype=torch.float32,
    )
    clm_targets = torch.tensor([1, 2], dtype=torch.long)
    clm_loss = float(criterion(clm_logits, clm_targets).item())
    clm_ppl = math.exp(clm_loss)
    print(f"MLM Loss (1 vị trí che): {mlm_loss:.4f}")
    print(f"CLM Loss (2 vị trí kế tiếp): {clm_loss:.4f} | Perplexity: {clm_ppl:.4f}")


# === SNIPPET: bert_gpt_architectures | Kiến trúc Mini-BERT (Encoder) và Mini-GPT (Decoder) bằng PyTorch ===
class TransformerBlock(nn.Module):
    """Khối Transformer Pre-LN dùng chung cho cả Encoder (2 chiều) và Decoder (causal)."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model phải chia hết cho num_heads.")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q = self.w_q(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + attn_mask
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(self.attn_drop(weights), v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

        x = x + self.w_o(context)
        x = x + self.ffn(self.norm2(x))
        return x, weights


class MiniTransformerLM(nn.Module):
    """Mô hình ngôn ngữ Transformer hỗ trợ hai chế độ: BERT ('mlm') và GPT ('clm')."""

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_model: int = 48,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 96,
        pad_id: int = 0,
        mode: str = "mlm",
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if mode not in {"mlm", "clm"}:
            raise ValueError("mode phải là 'mlm' (BERT) hoặc 'clm' (GPT).")
        self.mode = mode
        self.pad_id = pad_id
        self.max_len = max_len

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        # Segment embedding đặc trưng cho BERT (0 cho câu A, 1 cho câu B)
        self.seg_emb = nn.Embedding(2, d_model) if mode == "mlm" else None
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying: padding_idx=0 giữ hàng 0 của token_emb bằng 0, nên logit [PAD] giữ 0 và ignore_index=-100 bỏ qua [PAD] khi tính loss
        self.lm_head.weight = self.token_emb.weight

    def encode(
        self,
        input_ids: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(pos_ids)
        if self.seg_emb is not None:
            if segment_ids is None:
                segment_ids = torch.zeros_like(input_ids)
            x = x + self.seg_emb(segment_ids)
        x = self.emb_drop(x)

        pad_mask = input_ids == self.pad_id
        attn_mask = build_attention_mask(
            seq_len=seq_len,
            is_causal=(self.mode == "clm"),
            pad_mask=pad_mask,
        )

        attn_maps: list[torch.Tensor] = []
        for block in self.blocks:
            x, weights = block(x, attn_mask)
            attn_maps.append(weights)
        x = self.final_norm(x)
        return x, attn_maps

    def forward(
        self,
        input_ids: torch.Tensor,
        segment_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, _ = self.encode(input_ids, segment_ids=segment_ids)
        logits = self.lm_head(hidden)
        return logits, hidden

    @torch.no_grad()
    def mean_pool_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Rút trích vector câu bằng Mean Pooling trên các token không phải [PAD] và chuẩn hóa L2."""
        self.eval()
        hidden, _ = self.encode(input_ids)
        valid_mask = (input_ids != self.pad_id).unsqueeze(-1).float()
        summed = (hidden * valid_mask).sum(dim=1)
        counts = valid_mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        return F.normalize(pooled, p=2, dim=-1)

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Sinh chuỗi tự hồi quy cho Mini-GPT bằng chọn tham lam (greedy decoding)."""
        if self.mode != "clm":
            raise ValueError("generate_greedy chỉ áp dụng cho mô hình causal (clm).")
        self.eval()
        cur = prompt_ids.clone()
        for _ in range(max_new_tokens):
            logits, _ = self.forward(cur[:, -self.max_len :])
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, next_id], dim=1)
        return cur


# === SNIPPET: train_mlm_vs_clm | Tạo ngữ liệu và tiền huấn luyện Mini-BERT (MLM) vs Mini-GPT (CLM) ===
def build_vietnamese_pretraining_corpus() -> tuple[
    list[tuple[str, str]],
    list[tuple[list[str], int, str]],
    list[tuple[str, str]],
]:
    """Tạo kho văn bản tiếng Việt 4 chủ đề, bộ Cloze giữ lại ngoài tập train và bộ truy xuất."""
    topic_templates: dict[str, list[tuple[str, str, str]]] = {
        "the_thao": [
            ("vợt", "sân", "cầu lông"),
            ("bóng", "sân", "đá bóng"),
            ("giày", "đường", "chạy bộ"),
            ("kính", "hồ", "bơi lội"),
        ],
        "am_thuc": [
            ("nồi", "bếp", "nấu canh"),
            ("chảo", "bếp", "chiên trứng"),
            ("dao", "bếp", "thái rau"),
            ("ấm", "quán", "pha trà"),
        ],
        "cong_nghe": [
            ("máy", "phòng", "lập trình"),
            ("chuột", "lab", "viết mã"),
            ("màn", "phòng", "gỡ lỗi"),
            ("phím", "lab", "luyện gõ"),
        ],
        "giao_duc": [
            ("sách", "bàn", "ôn thi"),
            ("vở", "lớp", "ghi chép"),
            ("bút", "bàn", "làm bài"),
            ("thẻ", "lớp", "học từ"),
        ],
    }
    subjects = ["minh", "lan", "hùng", "an", "vy", "nam"]
    times = ["hôm nay", "sáng nay", "chiều nay"]

    # Loại bỏ các tổ hợp ("hôm nay" + "minh") và ("chiều nay" + "nam") khỏi corpus
    # để đảm bảo toàn bộ 16 câu Cloze và câu truy vấn đều là dữ liệu chưa từng thấy.
    corpus: list[tuple[str, str]] = []
    for topic, items in topic_templates.items():
        for obj, place, action in items:
            for subj in subjects:
                for tm in times:
                    if (tm == "hôm nay" and subj == "minh") or (tm == "chiều nay" and subj == "nam"):
                        continue
                    sent = f"{tm} {subj} mang {obj} ra {place} {action}"
                    corpus.append((sent, topic))

    # 16 mẫu điền từ hoàn toàn ngoài tập train/val: phần tiền tố giống nhau ở mọi chủ đề,
    # buộc mô hình nhìn ngữ cảnh phải ("ra sân cầu lông", "ra bếp nấu canh", ...) mới đoán đúng <obj>.
    cloze_probes: list[tuple[list[str], int, str]] = []
    retrieval_docs: list[tuple[str, str]] = []
    for topic, items in topic_templates.items():
        for obj, place, action in items:
            tokens = ["hôm", "nay", "minh", "mang", obj, "ra", place] + action.split()
            cloze_probes.append((tokens, 4, topic))
            retrieval_docs.append((f"{obj} {place} {action}", topic))

    return corpus, cloze_probes, retrieval_docs


def encode_bert_batch(
    sentences: list[list[str]],
    word2id: dict[str, int],
    max_len: int,
) -> torch.Tensor:
    """Mã hóa câu cho BERT: [CLS] + tokens + [SEP] rồi đệm [PAD]."""
    pad_id = word2id["[PAD]"]
    cls_id = word2id["[CLS]"]
    sep_id = word2id["[SEP]"]
    unk_id = word2id["[UNK]"]

    rows = []
    for toks in sentences:
        ids = [cls_id] + [word2id.get(t, unk_id) for t in toks[: max_len - 2]] + [sep_id]
        ids += [pad_id] * (max_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


def encode_gpt_batch(
    sentences: list[list[str]],
    word2id: dict[str, int],
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mã hóa câu cho GPT: tạo cặp (x_in, y_target) dịch phải 1 bước và gán -100 tại [PAD]."""
    pad_id = word2id["[PAD]"]
    bos_id = word2id["[BOS]"]
    eos_id = word2id["[EOS]"]
    unk_id = word2id["[UNK]"]

    x_rows, y_rows = [], []
    for toks in sentences:
        seq = [bos_id] + [word2id.get(t, unk_id) for t in toks[: max_len - 1]] + [eos_id]
        x = seq[:-1]
        y = seq[1:]
        pad_needed = max_len - len(x)
        x_rows.append(x + [pad_id] * pad_needed)
        y_rows.append(y + [-100] * pad_needed)
    return torch.tensor(x_rows, dtype=torch.long), torch.tensor(y_rows, dtype=torch.long)


def eval_retrieval_metrics(
    model: MiniTransformerLM,
    doc_ids: torch.Tensor,
    doc_topics: list[str],
    center: bool = True,
) -> tuple[float, float, float]:
    """Đánh giá Cosine Similarity cùng/khác chủ đề và Top-1 trên tập mô tả ngắn."""
    embs = model.mean_pool_embeddings(doc_ids).numpy()
    if center:
        embs = embs - embs.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-12)
    same_sims, diff_sims = [], []
    top1_hits = 0
    for i in range(len(embs)):
        sims_i = embs @ embs[i]
        sims_i[i] = -2.0
        best_j = int(np.argmax(sims_i))
        if doc_topics[best_j] == doc_topics[i]:
            top1_hits += 1
        for j in range(i + 1, len(embs)):
            sim = float(np.dot(embs[i], embs[j]))
            if doc_topics[i] == doc_topics[j]:
                same_sims.append(sim)
            else:
                diff_sims.append(sim)
    return float(np.mean(same_sims)), float(np.mean(diff_sims)), top1_hits / len(embs)


def train_mlm_and_clm() -> dict[str, object]:
    """Tiền huấn luyện Mini-BERT (MLM) rồi Mini-GPT (CLM) trên ngữ liệu tiếng Việt."""
    rng = set_seed(SEED)
    corpus, cloze_probes, retrieval_docs = build_vietnamese_pretraining_corpus()
    all_tokens = [sent.split() for sent, _ in corpus]
    all_topics = [topic for _, topic in corpus]

    indices = rng.permutation(len(all_tokens))
    split_idx = int(0.8 * len(indices))
    tr_idx, va_idx = indices[:split_idx], indices[split_idx:]
    tr_sents = [all_tokens[i] for i in tr_idx]
    va_sents = [all_tokens[i] for i in va_idx]
    va_topics = [all_topics[i] for i in va_idx]

    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[BOS]", "[EOS]"]
    vocab = list(special_tokens) + sorted({tok for toks in tr_sents for tok in toks})
    word2id = {w: i for i, w in enumerate(vocab)}
    id2word = {i: w for w, i in word2id.items()}
    special_ids = {word2id[t] for t in special_tokens}

    max_len = 12
    pad_id = word2id["[PAD]"]
    mask_id = word2id["[MASK]"]
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    bert = MiniTransformerLM(
        vocab_size=len(vocab),
        max_len=max_len,
        d_model=48,
        num_heads=4,
        num_layers=2,
        d_ff=96,
        pad_id=pad_id,
        mode="mlm",
        dropout=0.05,
    )
    opt_bert = torch.optim.AdamW(bert.parameters(), lr=8e-3, weight_decay=1e-2)
    x_tr_bert = encode_bert_batch(tr_sents, word2id, max_len)
    x_va_bert = encode_bert_batch(va_sents, word2id, max_len)

    doc_tokens = [doc.split() for doc, _ in retrieval_docs]
    doc_topics = [topic for _, topic in retrieval_docs]
    doc_ids = encode_bert_batch(doc_tokens, word2id, max_len)
    raw_before = eval_retrieval_metrics(bert, doc_ids, doc_topics, center=False)
    ctr_before = eval_retrieval_metrics(bert, doc_ids, doc_topics, center=True)

    batch_size = 64
    n_train = x_tr_bert.shape[0]
    for _ in range(20):
        bert.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            xb = x_tr_bert[perm[start : start + batch_size]]
            masked_xb, mlm_yb = apply_bert_masking(
                xb, mask_id, len(vocab), special_ids, rng, mask_prob=0.20
            )
            opt_bert.zero_grad(set_to_none=True)
            logits, _ = bert(masked_xb)
            loss = criterion(logits.view(-1, len(vocab)), mlm_yb.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(bert.parameters(), 1.0)
            opt_bert.step()

    bert.eval()
    with torch.no_grad():
        va_masked, va_mlm_y = apply_bert_masking(
            x_va_bert, mask_id, len(vocab), special_ids, rng, mask_prob=0.20
        )
        va_logits, _ = bert(va_masked)
        bert_val_loss = float(criterion(va_logits.view(-1, len(vocab)), va_mlm_y.view(-1)).item())

    raw_after = eval_retrieval_metrics(bert, doc_ids, doc_topics, center=False)
    ctr_after = eval_retrieval_metrics(bert, doc_ids, doc_topics, center=True)

    gpt = MiniTransformerLM(
        vocab_size=len(vocab),
        max_len=max_len,
        d_model=48,
        num_heads=4,
        num_layers=2,
        d_ff=96,
        pad_id=pad_id,
        mode="clm",
        dropout=0.05,
    )
    opt_gpt = torch.optim.AdamW(gpt.parameters(), lr=8e-3, weight_decay=1e-2)
    x_tr_gpt, y_tr_gpt = encode_gpt_batch(tr_sents, word2id, max_len)
    x_va_gpt, y_va_gpt = encode_gpt_batch(va_sents, word2id, max_len)

    for _ in range(20):
        gpt.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx_b = perm[start : start + batch_size]
            xb, yb = x_tr_gpt[idx_b], y_tr_gpt[idx_b]
            opt_gpt.zero_grad(set_to_none=True)
            logits, _ = gpt(xb)
            loss = criterion(logits.view(-1, len(vocab)), yb.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
            opt_gpt.step()

    gpt.eval()
    with torch.no_grad():
        va_gpt_logits, _ = gpt(x_va_gpt)
        gpt_val_loss = float(criterion(va_gpt_logits.view(-1, len(vocab)), y_va_gpt.view(-1)).item())
        gpt_val_ppl = math.exp(gpt_val_loss)

    return {
        "corpus_size": len(corpus),
        "tr_sents": tr_sents,
        "va_sents": va_sents,
        "va_topics": va_topics,
        "word2id": word2id,
        "id2word": id2word,
        "max_len": max_len,
        "bert": bert,
        "gpt": gpt,
        "x_va_bert": x_va_bert,
        "cloze_probes": cloze_probes,
        "bert_val_loss": bert_val_loss,
        "gpt_val_loss": gpt_val_loss,
        "gpt_val_ppl": gpt_val_ppl,
        "raw_before": raw_before,
        "ctr_before": ctr_before,
        "raw_after": raw_after,
        "ctr_after": ctr_after,
    }


# === SNIPPET: probes_and_generation | Đánh giá Cloze hai chiều, sinh văn bản và Mean-Pooling Cosine ===
def run_bert_vs_gpt_experiment() -> None:
    """Chạy tiền huấn luyện và đánh giá Cloze probe, sinh văn bản, truy xuất ngữ nghĩa trên dữ liệu chưa thấy."""
    res = train_mlm_and_clm()
    tr_sents: list[list[str]] = res["tr_sents"]  # type: ignore[assignment]
    va_sents: list[list[str]] = res["va_sents"]  # type: ignore[assignment]
    va_topics: list[str] = res["va_topics"]  # type: ignore[assignment]
    word2id: dict[str, int] = res["word2id"]  # type: ignore[assignment]
    id2word: dict[int, str] = res["id2word"]  # type: ignore[assignment]
    max_len: int = res["max_len"]  # type: ignore[assignment]
    bert: MiniTransformerLM = res["bert"]  # type: ignore[assignment]
    gpt: MiniTransformerLM = res["gpt"]  # type: ignore[assignment]
    x_va_bert: torch.Tensor = res["x_va_bert"]  # type: ignore[assignment]
    cloze_probes: list[tuple[list[str], int, str]] = res["cloze_probes"]  # type: ignore[assignment]

    query_toks = ["chiều", "nay", "nam", "mang", "chuột", "ra", "lab", "viết", "mã"]
    tr_text_set = {" ".join(s) for s in tr_sents}
    va_text_set = {" ".join(s) for s in va_sents}
    assert all(" ".join(toks) not in tr_text_set and " ".join(toks) not in va_text_set for toks, _, _ in cloze_probes)
    assert " ".join(query_toks) not in tr_text_set and " ".join(query_toks) not in va_text_set

    # 3. Đánh giá điền từ giữa câu (Cloze Probe) trên 16 mẫu ngoài tập train/val phụ thuộc ngữ cảnh phải
    bert_cloze_ok = 0
    gpt_cloze_ok = 0
    sample_rows = []
    with torch.no_grad():
        for idx, (toks, target_pos, topic) in enumerate(cloze_probes):
            gold_word = toks[target_pos]
            bert_toks = list(toks)
            bert_toks[target_pos] = "[MASK]"
            b_in = encode_bert_batch([bert_toks], word2id, max_len)
            b_logits, _ = bert(b_in)
            b_pred = id2word[int(b_logits[0, target_pos + 1].argmax().item())]
            if b_pred == gold_word:
                bert_cloze_ok += 1

            gpt_prefix = [word2id["[BOS]"]] + [word2id[t] for t in toks[:target_pos]]
            g_in = torch.tensor([gpt_prefix], dtype=torch.long)
            g_logits, _ = gpt(g_in)
            g_pred = id2word[int(g_logits[0, -1].argmax().item())]
            if g_pred == gold_word:
                gpt_cloze_ok += 1

            if idx in (0, 4, 8, 12):
                sample_rows.append((topic, " ".join(bert_toks), gold_word, b_pred, g_pred))

    print("\n=== 2. Tiền huấn luyện Mini-BERT (MLM) vs Mini-GPT (CLM) ===")
    print(f"Dataset: {res['corpus_size']} câu (train={len(tr_sents)}, val={len(va_sents)}, vocab={len(word2id)})")
    print(f"Mini-BERT Val MLM Loss : {res['bert_val_loss']:.4f}")
    print(f"Mini-GPT  Val CLM Loss : {res['gpt_val_loss']:.4f} | Val Perplexity: {res['gpt_val_ppl']:.4f}")
    print(
        f"Điền từ giữa câu phụ thuộc ngữ cảnh phải (16 mẫu unseen): "
        f"BERT = {bert_cloze_ok}/16 ({bert_cloze_ok / 16:.4f}) | "
        f"GPT = {gpt_cloze_ok}/16 ({gpt_cloze_ok / 16:.4f})"
    )
    for topic, masked_txt, gold_w, b_w, g_w in sample_rows:
        print(f"  [{topic:9s}] '{masked_txt}' -> gold='{gold_w}', BERT='{b_w}', GPT='{g_w}'")

    # 4. Sinh văn bản tự hồi quy bằng Mini-GPT trên tiền tố chưa thấy
    prompts = [
        ["hôm", "nay", "minh", "mang", "máy"],
        ["chiều", "nay", "nam", "mang", "nồi"],
    ]
    print("\n=== 3. Sinh văn bản tự hồi quy bằng Mini-GPT ===")
    for p_toks in prompts:
        p_ids = torch.tensor([[word2id["[BOS]"]] + [word2id[t] for t in p_toks]], dtype=torch.long)
        out_ids = gpt.generate_greedy(p_ids, max_new_tokens=5)[0].tolist()
        out_words = [id2word[i] for i in out_ids[1:] if id2word[i] != "[EOS]"]
        print(f"  Prompt: '{' '.join(p_toks)}' -> Sinh: '{' '.join(out_words)}'")

    # 5. Tìm kiếm ngữ nghĩa bằng Mean-Pooling Cosine Similarity từ Mini-BERT
    raw_before = res["raw_before"]  # type: ignore[assignment]
    ctr_before = res["ctr_before"]  # type: ignore[assignment]
    raw_after = res["raw_after"]  # type: ignore[assignment]
    ctr_after = res["ctr_after"]  # type: ignore[assignment]
    print("\n=== 4. Truy xuất ngữ nghĩa bằng BERT Mean-Pooling Cosine Similarity ===")
    print(
        f"Trước MLM (raw)     : cùng={raw_before[0]:.4f}, khác={raw_before[1]:.4f} | "
        f"Top-1 chủ đề={raw_before[2]:.4f}"
    )
    print(
        f"Trước MLM (centered): cùng={ctr_before[0]:.4f}, khác={ctr_before[1]:.4f} | "
        f"Top-1 chủ đề={ctr_before[2]:.4f}"
    )
    print(
        f"Sau MLM   (raw)     : cùng={raw_after[0]:.4f}, khác={raw_after[1]:.4f} | "
        f"Top-1 chủ đề={raw_after[2]:.4f}"
    )
    print(
        f"Sau MLM   (centered): cùng={ctr_after[0]:.4f}, khác={ctr_after[1]:.4f} | "
        f"Top-1 chủ đề={ctr_after[2]:.4f}"
    )

    q_vec = bert.mean_pool_embeddings(encode_bert_batch([query_toks], word2id, max_len))[0]
    va_vecs = bert.mean_pool_embeddings(x_va_bert)
    raw_sims = torch.matmul(va_vecs, q_vec).numpy()
    mu = va_vecs.mean(dim=0, keepdim=True)
    va_centered = F.normalize(va_vecs - mu, p=2, dim=-1)
    q_centered = F.normalize(q_vec.unsqueeze(0) - mu, p=2, dim=-1).squeeze(0)
    ctr_sims = torch.matmul(va_centered, q_centered).numpy()
    raw_top3 = np.argsort(-raw_sims)[:3]
    ctr_top3 = np.argsort(-ctr_sims)[:3]
    print(f"Truy vấn unseen: '{' '.join(query_toks)}'")
    print("  [Raw cosine Top-3]")
    for rank, idx_v in enumerate(raw_top3, start=1):
        print(f"    Top {rank} (cos={raw_sims[idx_v]:.4f}, topic={va_topics[idx_v]}): '{' '.join(va_sents[idx_v])}'")
    print("  [Mean-centered cosine Top-3]")
    for rank, idx_v in enumerate(ctr_top3, start=1):
        print(f"    Top {rank} (cos={ctr_sims[idx_v]:.4f}, topic={va_topics[idx_v]}): '{' '.join(va_sents[idx_v])}'")


def main() -> None:
    set_seed(SEED)
    verify_hand_example()
    run_bert_vs_gpt_experiment()


if __name__ == "__main__":
    main()
