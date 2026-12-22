"""NLP-07: Mô hình Sequence-to-Sequence (Encoder-Decoder GRU, Teacher Forcing, Exposure Bias và Padding Mask)."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SEED = 42
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    return rng


# === SNIPPET: seq2seq_padding_and_masks | Token đặc biệt, Padding Mask và kiểm chứng tính tay ===
def build_vocab(sequences: list[list[str]]) -> tuple[dict[str, int], dict[int, str]]:
    """Xây từ điển ánh xạ token <-> id với 4 token đặc biệt cố định ở đầu."""
    stoi: dict[str, int] = {
        PAD_TOKEN: PAD_ID,
        BOS_TOKEN: BOS_ID,
        EOS_TOKEN: EOS_ID,
        UNK_TOKEN: UNK_ID,
    }
    tokens = sorted({tok for seq in sequences for tok in seq})
    for tok in tokens:
        if tok not in stoi:
            stoi[tok] = len(stoi)
    itos = {idx: tok for tok, idx in stoi.items()}
    return stoi, itos


def encode_seq2seq_batch(
    src_seqs: list[list[str]],
    tgt_seqs: list[list[str]],
    src_stoi: dict[str, int],
    tgt_stoi: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mã hóa và đệm batch chuỗi nguồn/đích kèm độ dài thực và padding mask.

    Trả về:
        src_ids: (N, T_x)
        src_lens: (N,)
        tgt_in: (N, T_y) bắt đầu bằng <bos>
        tgt_out: (N, T_y) kết thúc bằng <eos>
        tgt_mask: (N, T_y) bool, True ở token thật và False ở <pad>
    """
    n = len(src_seqs)
    max_src = max(len(s) for s in src_seqs)
    max_tgt = max(len(t) for t in tgt_seqs) + 1  # +1 cho <bos> ở tgt_in và <eos> ở tgt_out

    src_ids = torch.full((n, max_src), PAD_ID, dtype=torch.long)
    src_lens = torch.zeros(n, dtype=torch.long)
    tgt_in = torch.full((n, max_tgt), PAD_ID, dtype=torch.long)
    tgt_out = torch.full((n, max_tgt), PAD_ID, dtype=torch.long)

    for i, (src, tgt) in enumerate(zip(src_seqs, tgt_seqs)):
        s_ids = [src_stoi.get(tok, UNK_ID) for tok in src]
        t_ids = [tgt_stoi.get(tok, UNK_ID) for tok in tgt]
        src_ids[i, : len(s_ids)] = torch.tensor(s_ids, dtype=torch.long)
        src_lens[i] = len(s_ids)

        in_seq = [BOS_ID] + t_ids
        out_seq = t_ids + [EOS_ID]
        tgt_in[i, : len(in_seq)] = torch.tensor(in_seq, dtype=torch.long)
        tgt_out[i, : len(out_seq)] = torch.tensor(out_seq, dtype=torch.long)

    tgt_mask = tgt_out != PAD_ID
    return src_ids, src_lens, tgt_in, tgt_out, tgt_mask


def masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, pad_id: int = PAD_ID) -> torch.Tensor:
    """Tính Cross-Entropy trung bình chỉ trên các vị trí khác pad_id."""
    n, t_y, vocab_size = logits.shape
    return F.cross_entropy(logits.reshape(n * t_y, vocab_size), targets.reshape(n * t_y), ignore_index=pad_id)


def verify_hand_example() -> None:
    """Kiểm chứng ví dụ tính tay Masked Cross-Entropy và ảnh hưởng của Encoder Padding Mask."""
    print("=== 1. Cross-entropy bỏ qua <pad> ===")
    targets = torch.tensor([[3, 2, 0], [3, 3, 2]], dtype=torch.long)
    logits = torch.tensor(
        [
            [[0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.5, 0.0], [4.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 2.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    loss_torch = masked_cross_entropy(logits, targets, pad_id=PAD_ID)

    mask = (targets != PAD_ID).float()
    probs = torch.softmax(logits, dim=-1)
    nll = -torch.log(probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1))
    loss_manual = (nll * mask).sum() / mask.sum()

    loss_unmasked = F.cross_entropy(logits.reshape(-1, 4), targets.reshape(-1))
    for i in range(targets.size(0)):
        cells = [f"{nll[i, t].item():.3f}" if mask[i, t] else f"(pad {nll[i, t].item():.3f})" for t in range(targets.size(1))]
        print(f"câu {i + 1}: " + " ".join(cells))
    print(f"Có mask, tính tay: {loss_manual.item():.4f}")
    print(f"Có mask, PyTorch:  {loss_torch.item():.4f}")
    print(f"Không mask:        {loss_unmasked.item():.4f}")

    torch.manual_seed(SEED)
    emb = nn.Embedding(10, 4, padding_idx=PAD_ID)
    gru = nn.GRU(4, 6, batch_first=True)
    x_clean = torch.tensor([[4, 5]], dtype=torch.long)
    x_padded = torch.tensor([[4, 5, PAD_ID, PAD_ID, PAD_ID]], dtype=torch.long)
    lens = torch.tensor([2], dtype=torch.long)

    with torch.no_grad():
        _, h_clean = gru(emb(x_clean))
        _, h_naive_pad = gru(emb(x_padded))
        packed = pack_padded_sequence(emb(x_padded), lens.cpu(), batch_first=True, enforce_sorted=False)
        _, h_packed = gru(packed)

    diff_naive = (h_clean - h_naive_pad).abs().max().item()
    diff_packed = (h_clean - h_packed).abs().max().item()
    print(f"Encoder đọc cả <pad>: h lệch {diff_naive:.4f}")
    print(f"Dùng pack_padded:     h lệch {diff_packed:.4f}")


# === SNIPPET: encoder_decoder_gru | Kiến trúc Encoder-Decoder GRU, Teacher Forcing và Beam Search ===
class EncoderGRU(nn.Module):
    """Encoder dùng GRU đọc chuỗi nguồn có độ dài thay đổi (bỏ qua <pad>)."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)

    def forward(self, src_ids: torch.Tensor, src_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(src_ids))
        packed = pack_padded_sequence(embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, hidden = self.gru(packed)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src_ids.size(1))
        return enc_out, hidden  # enc_out: (N, T_x, d_h), hidden: (1, N, d_h)


class DecoderGRU(nn.Module):
    """Decoder dùng GRU nhận [embedding(y_{t-1}); c] ở mỗi bước giải mã."""

    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim + hidden_dim, hidden_dim, batch_first=True)
        self.proj = nn.Linear(hidden_dim, vocab_size)

    def forward_step(
        self, token_ids: torch.Tensor, hidden: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chạy 1 bước giải mã với token_ids (N,), hidden (1, N, d_h), context (N, d_h)."""
        embedded = self.dropout(self.embedding(token_ids))  # (N, d_e)
        gru_in = torch.cat([embedded, context], dim=-1).unsqueeze(1)  # (N, 1, d_e + d_h)
        out, next_hidden = self.gru(gru_in, hidden)  # out: (N, 1, d_h)
        logits = self.proj(out.squeeze(1))  # (N, V_tgt)
        return logits, next_hidden


class Seq2SeqGRU(nn.Module):
    """Mô hình Encoder-Decoder GRU hỗ trợ Teacher Forcing, Scheduled Sampling và Beam Search."""

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, emb_dim: int = 48, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = EncoderGRU(src_vocab_size, emb_dim, hidden_dim)
        self.decoder = DecoderGRU(tgt_vocab_size, emb_dim, hidden_dim)
        self.tgt_vocab_size = tgt_vocab_size

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_in: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> torch.Tensor:
        _, hidden = self.encoder(src_ids, src_lens)
        context = hidden[-1]  # (N, d_h) nút thắt vector ngữ cảnh cố định
        n, t_y = tgt_in.shape

        if teacher_forcing_ratio >= 1.0:
            emb = self.decoder.dropout(self.decoder.embedding(tgt_in))  # (N, T_y, d_e)
            ctx_rep = context.unsqueeze(1).expand(n, t_y, -1)  # (N, T_y, d_h)
            dec_out, _ = self.decoder.gru(torch.cat([emb, ctx_rep], dim=-1), hidden)
            return self.decoder.proj(dec_out)

        logits_list: list[torch.Tensor] = []
        dec_input = tgt_in[:, 0]
        for t in range(t_y):
            step_logits, hidden = self.decoder.forward_step(dec_input, hidden, context)
            logits_list.append(step_logits)
            if t + 1 < t_y:
                use_tf = False
                if teacher_forcing_ratio > 0.0:
                    rand_val = float(rng.random()) if rng is not None else float(torch.rand(1).item())
                    use_tf = rand_val < teacher_forcing_ratio
                dec_input = tgt_in[:, t + 1] if use_tf else step_logits.argmax(dim=-1)
        return torch.stack(logits_list, dim=1)

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        max_len: int = 22,
        force_first_token: int | None = None,
    ) -> list[list[int]]:
        """Giải mã tham lam (Greedy) từng bước không nhìn đáp án chuẩn."""
        self.eval()
        _, hidden = self.encoder(src_ids, src_lens)
        context = hidden[-1]
        n = src_ids.size(0)
        dec_input = torch.full((n,), BOS_ID, dtype=torch.long, device=src_ids.device)
        outputs: list[list[int]] = [[] for _ in range(n)]
        finished = [False] * n

        for step in range(max_len):
            logits, hidden = self.decoder.forward_step(dec_input, hidden, context)
            if step == 0 and force_first_token is not None:
                next_tokens = torch.full((n,), force_first_token, dtype=torch.long, device=src_ids.device)
            else:
                next_tokens = logits.argmax(dim=-1)
            for i in range(n):
                if not finished[i]:
                    tok = int(next_tokens[i].item())
                    if tok == EOS_ID:
                        finished[i] = True
                    else:
                        outputs[i].append(tok)
            if all(finished):
                break
            dec_input = next_tokens
        return outputs

    @torch.no_grad()
    def beam_search_decode(
        self,
        src_id: torch.Tensor,
        src_len: torch.Tensor,
        max_len: int = 22,
        beam_width: int = 3,
        length_penalty: float = 0.6,
    ) -> list[int]:
        """Giải mã Beam Search cho một câu nguồn (batch=1) với chuẩn hóa độ dài."""
        self.eval()
        _, init_hidden = self.encoder(src_id, src_len)
        context = init_hidden[-1]
        beams: list[tuple[float, list[int], torch.Tensor, bool]] = [(0.0, [], init_hidden, False)]

        for _ in range(max_len):
            candidates: list[tuple[float, list[int], torch.Tensor, bool]] = []
            all_ended = True
            for score, seq, h, ended in beams:
                if ended:
                    candidates.append((score, seq, h, True))
                    continue
                all_ended = False
                last_tok = seq[-1] if seq else BOS_ID
                dec_in = torch.tensor([last_tok], dtype=torch.long, device=src_id.device)
                logits, next_h = self.decoder.forward_step(dec_in, h, context)
                masked_logits = logits[0].clone()
                masked_logits[PAD_ID] = float("-inf")
                log_probs = F.log_softmax(masked_logits, dim=-1)
                top_vals, top_ids = torch.topk(log_probs, k=beam_width)
                for val, idx in zip(top_vals.tolist(), top_ids.tolist()):
                    if idx == EOS_ID:
                        candidates.append((score + val, seq, next_h, True))
                    else:
                        candidates.append((score + val, seq + [idx], next_h, False))
            if all_ended or not candidates:
                break
            candidates.sort(key=lambda item: item[0] / (max(1, len(item[1])) ** length_penalty), reverse=True)
            beams = candidates[:beam_width]
            if all(b[3] for b in beams):
                break

        best = max(beams, key=lambda item: item[0] / (max(1, len(item[1])) ** length_penalty))
        return best[1]


# === SNIPPET: dataset_and_bleu | Dữ liệu dịch cụm từ Việt-Anh và thước đo BLEU-4 ===
def build_vi_en_dataset(rng: np.random.Generator) -> tuple[
    list[tuple[list[str], list[str], str]],
    list[tuple[list[str], list[str], str]],
    list[tuple[list[str], list[str], str]],
]:
    """Tạo bộ dữ liệu dịch cụm câu Việt -> Anh có đảo trật tự tính từ và độ dài biến thiên."""
    subjects = [
        ("sinh_viên", "the student"),
        ("cô_giáo", "the teacher"),
        ("lập_trình_viên", "the programmer"),
        ("con_mèo", "the cat"),
    ]
    subj_adjs = [
        ("giỏi", "smart"),
        ("trẻ", "young"),
        ("chăm_chỉ", "diligent"),
        ("nhỏ", "small"),
    ]
    verbs = [
        ("đọc", "reads"),
        ("viết", "writes"),
        ("xem", "watches"),
        ("mua", "buys"),
    ]
    objects = [
        ("sách", "book"),
        ("bài_báo", "article"),
        ("máy_tính", "computer"),
        ("từ_điển", "dictionary"),
    ]
    obj_adjs = [
        ("mới", "new"),
        ("hay", "good"),
        ("lớn", "large"),
        ("xanh", "blue"),
    ]
    places = [
        ("ở thư_viện", "at library"),
        ("ở lớp_học", "in class"),
        ("tại nhà", "at home"),
    ]

    def make_short(with_place: bool) -> tuple[list[str], list[str]]:
        s_vi, s_en = subjects[int(rng.integers(len(subjects)))]
        sa_vi, sa_en = subj_adjs[int(rng.integers(len(subj_adjs)))]
        v_vi, v_en = verbs[int(rng.integers(len(verbs)))]
        o_vi, o_en = objects[int(rng.integers(len(objects)))]
        oa_vi, oa_en = obj_adjs[int(rng.integers(len(obj_adjs)))]
        s_en_words = s_en.split()
        vi = [s_vi, sa_vi, v_vi, o_vi, oa_vi]
        en = [s_en_words[0], sa_en, s_en_words[1], v_en, "a", oa_en, o_en]
        if with_place:
            p_vi, p_en = places[int(rng.integers(len(places)))]
            vi.extend(p_vi.split())
            en.extend(p_en.split())
        return vi, en

    def make_long() -> tuple[list[str], list[str]]:
        vi1, en1 = make_short(with_place=False)
        vi2, en2 = make_short(with_place=True)
        vi = vi1 + ["và"] + vi2
        en = en1 + ["and"] + en2
        return vi, en

    short_pairs: dict[tuple[str, ...], tuple[list[str], list[str], str]] = {}
    long_pairs: dict[tuple[str, ...], tuple[list[str], list[str], str]] = {}

    while len(short_pairs) < 280:
        vi, en = make_short(with_place=bool(rng.integers(2)))
        short_pairs[tuple(vi)] = (vi, en, "short")

    while len(long_pairs) < 280:
        vi, en = make_long()
        long_pairs[tuple(vi)] = (vi, en, "long")

    short_list = list(short_pairs.values())
    long_list = list(long_pairs.values())
    rng.shuffle(short_list)
    rng.shuffle(long_list)

    train_data = short_list[:200] + long_list[:200]
    val_data = short_list[200:240] + long_list[200:240]
    test_data = short_list[240:280] + long_list[240:280]
    rng.shuffle(train_data)
    return train_data, val_data, test_data


def compute_bleu4(refs: list[list[str]], hyps: list[list[str]]) -> float:
    """Tính Corpus BLEU-4 chuẩn với brevity penalty."""
    clipped_counts = [0] * 4
    total_counts = [0] * 4
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(refs, hyps):
        ref_len += len(ref)
        hyp_len += len(hyp)
        for n in range(1, 5):
            if len(hyp) < n:
                continue
            hyp_ngrams = Counter(tuple(hyp[i : i + n]) for i in range(len(hyp) - n + 1))
            ref_ngrams = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
            for ng, cnt in hyp_ngrams.items():
                clipped_counts[n - 1] += min(cnt, ref_ngrams.get(ng, 0))
            total_counts[n - 1] += sum(hyp_ngrams.values())

    if hyp_len == 0 or any(c == 0 for c in clipped_counts):
        return 0.0
    log_prec = sum(math.log(clipped_counts[i] / total_counts[i]) for i in range(4)) / 4.0
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / hyp_len)
    return bp * math.exp(log_prec)


# === SNIPPET: teacher_forcing_and_exposure_bias | Huấn luyện Teacher Forcing và đánh giá Exposure Bias ===
def train_seq2seq(
    train_data: list[tuple[list[str], list[str], str]],
    val_data: list[tuple[list[str], list[str], str]],
    src_stoi: dict[str, int],
    tgt_stoi: dict[str, int],
    mode: str,
    hidden_dim: int = 64,
    epochs: int = 45,
    seed: int = SEED,
) -> tuple[Seq2SeqGRU, dict[str, float]]:
    """Huấn luyện Seq2SeqGRU theo chế độ pure_tf hoặc scheduled_sampling."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    src_seqs = [x[0] for x in train_data]
    tgt_seqs = [x[1] for x in train_data]
    src_ids, src_lens, tgt_in, tgt_out, _ = encode_seq2seq_batch(src_seqs, tgt_seqs, src_stoi, tgt_stoi)
    n_train = src_ids.size(0)

    v_src_ids, v_src_lens, v_tgt_in, v_tgt_out, _ = encode_seq2seq_batch(
        [x[0] for x in val_data], [x[1] for x in val_data], src_stoi, tgt_stoi
    )

    model = Seq2SeqGRU(len(src_stoi), len(tgt_stoi), emb_dim=48, hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    final_loss = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        if mode == "pure_tf":
            tf_ratio = 1.0
        elif mode == "scheduled_sampling":
            # 38 epoch đầu dùng TF vector hóa nhanh, 7 epoch cuối giảm dần xuống 0.45
            if ep <= 38:
                tf_ratio = 1.0
            else:
                tf_ratio = max(0.45, 1.0 - 0.55 * (ep - 38) / max(1, epochs - 38))
        else:
            raise ValueError(f"Chế độ không hợp lệ: {mode}")

        batch_size = 100
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            b_src, b_lens, b_tin, b_tout = src_ids[idx], src_lens[idx], tgt_in[idx], tgt_out[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(b_src, b_lens, b_tin, teacher_forcing_ratio=tf_ratio, rng=rng)
            loss = masked_cross_entropy(logits, b_tout, pad_id=PAD_ID)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ep_loss += loss.item() * b_src.size(0)
        final_loss = ep_loss / n_train

    model.eval()
    with torch.no_grad():
        val_logits = model(v_src_ids, v_src_lens, v_tgt_in, teacher_forcing_ratio=1.0)
        val_tf_loss = masked_cross_entropy(val_logits, v_tgt_out, pad_id=PAD_ID).item()
        val_mask = v_tgt_out != PAD_ID
        val_tf_acc = ((val_logits.argmax(dim=-1) == v_tgt_out) & val_mask).sum().item() / val_mask.sum().item()

    return model, {"train_loss": final_loss, "val_tf_loss": val_tf_loss, "val_tf_acc": val_tf_acc}


def evaluate_decoding(
    model: Seq2SeqGRU,
    data: list[tuple[list[str], list[str], str]],
    src_stoi: dict[str, int],
    tgt_stoi: dict[str, int],
    tgt_itos: dict[int, str],
    use_beam: bool = False,
    force_wrong_first: bool = False,
) -> dict[str, float]:
    """Đánh giá song song Teacher-Forcing Token Accuracy và suy luận tự hồi quy."""
    src_ids, src_lens, tgt_in, tgt_out, _ = encode_seq2seq_batch(
        [x[0] for x in data], [x[1] for x in data], src_stoi, tgt_stoi
    )
    model.eval()
    with torch.no_grad():
        tf_logits = model(src_ids, src_lens, tgt_in, teacher_forcing_ratio=1.0)
        tf_mask = tgt_out != PAD_ID
        tf_token_acc = ((tf_logits.argmax(dim=-1) == tgt_out) & tf_mask).sum().item() / tf_mask.sum().item()

    wrong_tok = tgt_stoi["a"]
    if use_beam:
        pred_id_seqs = [
            model.beam_search_decode(src_ids[i : i + 1], src_lens[i : i + 1], max_len=22, beam_width=3)
            for i in range(len(data))
        ]
    else:
        pred_id_seqs = model.greedy_decode(
            src_ids, src_lens, max_len=22, force_first_token=(wrong_tok if force_wrong_first else None)
        )

    refs = [x[1] for x in data]
    hyps = [[tgt_itos[idx] for idx in seq] for seq in pred_id_seqs]

    exact = sum(1 for r, h in zip(refs, hyps) if r == h)
    matched_toks = 0
    total_toks = 0
    for r, h in zip(refs, hyps):
        total_toks += max(len(r), len(h))
        for k in range(min(len(r), len(h))):
            if r[k] == h[k]:
                matched_toks += 1

    bleu = compute_bleu4(refs, hyps)
    return {
        "tf_token_acc": tf_token_acc,
        "free_token_acc": matched_toks / max(1, total_toks),
        "exact_match": exact / len(data),
        "bleu4": bleu,
    }


# === SNIPPET: bottleneck_and_beam_eval | Thực nghiệm nút thắt: câu ngắn, câu dài đã học, câu dài mới ===
def split_clauses(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Tách câu dài ở chữ "and" đầu tiên thành hai vế."""
    if "and" not in tokens:
        return tokens, []
    k = tokens.index("and")
    return tokens[:k], tokens[k + 1 :]


def run_seq2seq_experiments() -> dict[str, object]:
    """Teacher forcing, nút thắt theo cỡ vector ngữ cảnh, beam search và câu dài mới."""
    rng = set_seed(SEED)
    train_data, val_data, test_data = build_vi_en_dataset(rng)
    src_stoi, _ = build_vocab([x[0] for x in train_data])
    tgt_stoi, tgt_itos = build_vocab([x[1] for x in train_data])
    short_test = [x for x in test_data if x[2] == "short"]
    long_test = [x for x in test_data if x[2] == "long"]
    long_train = [x for x in train_data if x[2] == "long"]
    short_src = sorted({len(x[0]) for x in short_test})
    short_tgt = sorted({len(x[1]) for x in short_test})

    print("\n=== 2. Dữ liệu dịch Việt -> Anh ===")
    print(f"Học {len(train_data)} câu, val {len(val_data)}, test {len(test_data)}")
    print(f"Ngắn: nguồn {short_src[0]}-{short_src[-1]} từ, đích {short_tgt[0]}-{short_tgt[-1]} từ")
    print(f"Dài: nguồn {len(long_test[0][0])} từ, đích {len(long_test[0][1])} từ")
    print(f"Từ vựng: nguồn {len(src_stoi)}, đích {len(tgt_stoi)}")

    models: dict[str, Seq2SeqGRU] = {}
    for mode in ("pure_tf", "scheduled_sampling"):
        models[mode], _ = train_seq2seq(train_data, val_data, src_stoi, tgt_stoi, mode=mode, hidden_dim=64, epochs=45)
    for h_dim in (16, 256):
        models[f"h{h_dim}"], _ = train_seq2seq(train_data, val_data, src_stoi, tgt_stoi, mode="pure_tf",
                                               hidden_dim=h_dim, epochs=45)
    models["h64"] = models["pure_tf"]

    print("\n=== 3. Dịch đúng cả câu ===")
    print(f"{'h':>4}{'ngắn mới':>10}{'dài đã học':>12}{'dài mới':>9}")
    exact: dict[int, tuple[int, int, int]] = {}
    bleu_long: dict[int, float] = {}
    for h_dim in (16, 64, 256):
        m = models[f"h{h_dim}"]
        counts = []
        for data in (short_test, long_train, long_test):
            res = evaluate_decoding(m, data, src_stoi, tgt_stoi, tgt_itos)
            counts.append(round(res["exact_match"] * len(data)))
        bleu_long[h_dim] = res["bleu4"]
        exact[h_dim] = tuple(counts)
        print(f"{h_dim:>4}{f'{counts[0]}/{len(short_test)}':>10}{f'{counts[1]}/{len(long_train)}':>12}"
              f"{f'{counts[2]}/{len(long_test)}':>9}")
    print("BLEU câu dài mới: " + ", ".join(f"h={h} {b:.2f}" for h, b in bleu_long.items()))

    print("\n=== 4. Beam search, h = 64, câu dài mới ===")
    beam = evaluate_decoding(models["h64"], long_test, src_stoi, tgt_stoi, tgt_itos, use_beam=True)
    n_long = len(long_test)
    print(f"tham lam: đúng {exact[64][2]}/{n_long}, BLEU {bleu_long[64]:.2f}")
    print(f"beam 3:   đúng {round(beam['exact_match'] * n_long)}/{n_long}, BLEU {beam['bleu4']:.2f}")

    print("\n=== 5. Teacher forcing và tự sinh, h = 64 ===")
    print(f"{'cách học':<11}{'có đáp án':>10}{'tự sinh':>9}{'đầu sai':>9}")
    tf_rows: dict[str, tuple[float, float, float]] = {}
    for mode, label in (("pure_tf", "chỉ TF"), ("scheduled_sampling", "scheduled")):
        res = evaluate_decoding(models[mode], test_data, src_stoi, tgt_stoi, tgt_itos)
        pert = evaluate_decoding(models[mode], test_data, src_stoi, tgt_stoi, tgt_itos, force_wrong_first=True)
        tf_rows[label] = (res["tf_token_acc"], res["free_token_acc"], pert["free_token_acc"])
        print(f"{label:<11}{res['tf_token_acc']:>10.2f}{res['free_token_acc']:>9.2f}{pert['free_token_acc']:>9.2f}")

    print("\n=== 6. Một câu dài mới, h = 64 ===")
    vi, en, _ = long_test[0]
    ids, lens, _, _, _ = encode_seq2seq_batch([vi], [en], src_stoi, tgt_stoi)
    pred = [tgt_itos[t] for t in models["h64"].greedy_decode(ids, lens, max_len=22)[0]]
    for k, (ref_c, hyp_c) in enumerate(zip(split_clauses(en), split_clauses(pred)), start=1):
        print(f"vế {k}, đúng: {' '.join(ref_c)}")
        print(f"vế {k}, đoán: {' '.join(hyp_c)}")
    return {"exact": exact, "sizes": (len(short_test), len(long_train), len(long_test)), "bleu_long": bleu_long,
            "tf_rows": tf_rows, "sample": (vi, en, pred)}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    verify_hand_example()
    run_seq2seq_experiments()


if __name__ == "__main__":
    main()
