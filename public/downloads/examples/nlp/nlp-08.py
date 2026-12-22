"""NLP-08: Cơ chế Attention trong bài toán NLP (Alignment Matrix, Padding Mask và Seq2Seq+Attention)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: alignment_and_padding_mask | Tính điểm Alignment và kiểm chứng Padding Mask trước Softmax ===
def masked_softmax_1d(scores: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Tính Softmax an toàn trên 1D với mặt nạ vị trí hợp lệ (True = giữ, False = <pad>)."""
    if scores.ndim != 1 or valid_mask.shape != scores.shape:
        raise ValueError("scores và valid_mask phải là mảng 1D cùng kích thước.")
    if not np.any(valid_mask):
        return np.zeros_like(scores, dtype=np.float64)
    masked_scores = np.where(valid_mask, scores.astype(np.float64), -np.inf)
    max_val = np.max(masked_scores[valid_mask])
    exp_vals = np.where(valid_mask, np.exp(masked_scores - max_val), 0.0)
    return exp_vals / np.sum(exp_vals)


def bahdanau_score_matrix(
    dec_states: np.ndarray,
    enc_states: np.ndarray,
    w_s: np.ndarray,
    w_h: np.ndarray,
    v_a: np.ndarray,
) -> np.ndarray:
    """Tính ma trận điểm Bahdanau (Additive) kích thước (T_y, T_x)."""
    # dec_states: (T_y, d_dec), enc_states: (T_x, d_enc)
    proj_dec = dec_states @ w_s  # (T_y, d_attn)
    proj_enc = enc_states @ w_h  # (T_x, d_attn)
    energy = np.tanh(proj_dec[:, None, :] + proj_enc[None, :, :])  # (T_y, T_x, d_attn)
    return energy @ v_a  # (T_y, T_x)


def verify_hand_example() -> None:
    """Đối chiếu phép tính bằng tay: so sánh không mask, che sau Softmax và che trước Softmax."""
    src_tokens = ["mèo", "đen", "nhỏ", "<pad>"]
    valid_mask = np.array([True, True, True, False])
    scores = np.array([1.0, 3.0, 0.5, 4.0], dtype=np.float64)
    enc_values = np.array(
        [
            [1.0, 0.0],
            [0.0, 2.0],
            [2.0, 1.0],
            [10.0, 10.0],
        ],
        dtype=np.float64,
    )

    # 1. Không dùng Padding Mask
    w_no_mask = masked_softmax_1d(scores, np.ones_like(valid_mask, dtype=bool))
    c_no_mask = w_no_mask @ enc_values

    # 2. Che sai cách: gán 0 sau Softmax mà không chuẩn hóa lại
    w_after_bad = np.where(valid_mask, w_no_mask, 0.0)
    c_after_bad = w_after_bad @ enc_values

    # 3. Che đúng chuẩn: gán -inf vào vị trí <pad> trước Softmax
    w_masked = masked_softmax_1d(scores, valid_mask)
    c_masked = w_masked @ enc_values

    # Kiểm chứng đối chiếu với PyTorch
    t_scores = torch.tensor(scores, dtype=torch.float64)
    t_masked = t_scores.masked_fill(~torch.tensor(valid_mask), float("-inf"))
    w_torch = torch.softmax(t_masked, dim=-1).numpy()
    max_diff = float(np.max(np.abs(w_masked - w_torch)))

    def row(w: np.ndarray) -> str:
        return " ".join(f"{x:.3f}" for x in w)

    print("=== 1. Softmax có mask, tính tay ===")
    print("điểm: " + ", ".join(f"{t} {x:g}" for t, x in zip(src_tokens, scores)))
    print(f"không mask: {row(w_no_mask)}")
    print(f"che sau:    {row(w_after_bad)}")
    print(f"che trước:  {row(w_masked)}")
    print(f"tổng che sau: {w_after_bad.sum():.3f}")
    print(f"c không mask: {row(c_no_mask)}")
    print(f"c che trước:  {row(c_masked)}")
    print(f"khớp PyTorch: {max_diff < 1e-12}")

    # Đối chiếu bahdanau_score_matrix (NumPy) trên ma trận nhỏ (T_y=2, T_x=3)
    dec_s = np.array([[0.5, -0.2], [0.1, 0.8]], dtype=np.float64)
    enc_s = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, 0.5], [0.2, -0.4, 1.0]], dtype=np.float64)
    w_s = np.array([[0.3, -0.1], [0.2, 0.4]], dtype=np.float64)
    w_h = np.array([[0.1, 0.2], [-0.3, 0.5], [0.4, -0.2]], dtype=np.float64)
    v_a = np.array([0.7, -0.5], dtype=np.float64)
    b_scores = bahdanau_score_matrix(dec_s, enc_s, w_s, w_h, v_a)
    print("điểm Bahdanau, bước 1: " + row(b_scores[0]))


# === SNIPPET: attention_decoder_model | Dữ liệu đảo trật tự Việt-Anh và mô hình AttnSeq2Seq ===
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


def build_vi_en_reordering_dataset(
    rng: np.random.Generator,
) -> tuple[list[tuple[list[str], list[str]]], list[tuple[list[str], list[str]]]]:
    """Tạo bộ câu song ngữ Việt-Anh có đảo trật tự tính từ/bổ ngữ và độ dài biến thiên (5..8 token)."""
    nouns = [
        ("mèo", "cat"),
        ("chó", "dog"),
        ("chim", "bird"),
        ("cáo", "fox"),
        ("thỏ", "rabbit"),
        ("ngựa", "horse"),
    ]
    colors = [
        ("đen", "black"),
        ("trắng", "white"),
        ("nâu", "brown"),
        ("xám", "gray"),
        ("vàng", "yellow"),
    ]
    sizes = [
        ("nhỏ", "small"),
        ("lớn", "big"),
    ]
    actions = [
        ("ngủ", "sleeps"),
        ("chạy", "runs"),
        ("nhảy", "jumps"),
        ("ngồi", "sits"),
        ("đứng", "stands"),
    ]
    locations = [
        (["trên", "ghế"], ["on", "chair"]),
        (["dưới", "cây"], ["under", "tree"]),
        (["trong", "nhà"], ["in", "house"]),
        (["ngoài", "sân"], ["outside", "yard"]),
        (["gần", "bàn"], ["near", "table"]),
    ]
    adverbs = [
        (["rất", "nhanh"], ["very", "fast"]),
        (["rất", "chậm"], ["very", "slowly"]),
    ]

    pairs: list[tuple[list[str], list[str]]] = []
    # Sinh các câu ngắn/vừa (5-6 token) và câu dài có hai tính từ + trạng ngữ (8 token)
    for n_vi, n_en in nouns:
        for c_vi, c_en in colors:
            for v_vi, v_en in actions:
                for loc_vi, loc_en in locations:
                    # Mẫu 1: [danh_từ, màu] + động_từ + vị_trí (5 token)
                    src_short = [n_vi, c_vi, v_vi] + loc_vi
                    tgt_short = [c_en, n_en, v_en] + loc_en
                    pairs.append((src_short, tgt_short))

                    # Mẫu 2: [danh_từ, màu, kích_cỡ] + động_từ + vị_trí (6 token, đảo 3 từ đầu)
                    for s_vi, s_en in sizes:
                        src_mid = [n_vi, c_vi, s_vi, v_vi] + loc_vi
                        tgt_mid = [s_en, c_en, n_en, v_en] + loc_en
                        pairs.append((src_mid, tgt_mid))

                        # Mẫu 3: [danh_từ, màu, kích_cỡ] + động_từ + trạng_ngữ + vị_trí (8 token)
                        for adv_vi, adv_en in adverbs:
                            src_long = [n_vi, c_vi, s_vi, v_vi] + adv_vi + loc_vi
                            tgt_long = [s_en, c_en, n_en, v_en] + adv_en + loc_en
                            pairs.append((src_long, tgt_long))

    indices = rng.permutation(len(pairs))
    selected = [pairs[i] for i in indices[:320]]
    train_pairs = selected[:240]
    val_pairs = selected[240:]
    return train_pairs, val_pairs


def build_vocab(sequences: list[list[str]]) -> tuple[dict[str, int], dict[int, str]]:
    """Lập từ điển ánh xạ token <-> id với 4 token đặc biệt cố định."""
    stoi = {PAD_TOKEN: PAD_ID, BOS_TOKEN: BOS_ID, EOS_TOKEN: EOS_ID, UNK_TOKEN: UNK_ID}
    for seq in sequences:
        for tok in seq:
            if tok not in stoi:
                stoi[tok] = len(stoi)
    itos = {idx: tok for tok, idx in stoi.items()}
    return stoi, itos


def encode_and_pad(
    pairs: list[tuple[list[str], list[str]]],
    src_stoi: dict[str, int],
    tgt_stoi: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mã hóa và đệm batch thành (src_ids, src_lens, dec_in_ids, dec_tgt_ids)."""
    max_src = max(len(s) for s, _ in pairs)
    max_tgt = max(len(t) for _, t in pairs) + 1  # cộng thêm <bos> hoặc <eos>

    n = len(pairs)
    src_ids = torch.full((n, max_src), PAD_ID, dtype=torch.long)
    src_lens = torch.zeros(n, dtype=torch.long)
    dec_in = torch.full((n, max_tgt), PAD_ID, dtype=torch.long)
    dec_tgt = torch.full((n, max_tgt), PAD_ID, dtype=torch.long)

    for i, (s_toks, t_toks) in enumerate(pairs):
        src_lens[i] = len(s_toks)
        for j, tok in enumerate(s_toks):
            src_ids[i, j] = src_stoi.get(tok, UNK_ID)
        in_seq = [BOS_ID] + [tgt_stoi.get(tok, UNK_ID) for tok in t_toks]
        out_seq = [tgt_stoi.get(tok, UNK_ID) for tok in t_toks] + [EOS_ID]
        for j, val in enumerate(in_seq):
            dec_in[i, j] = val
        for j, val in enumerate(out_seq):
            dec_tgt[i, j] = val

    return src_ids, src_lens, dec_in, dec_tgt


class PlainSeq2Seq(nn.Module):
    """Mô hình Seq2Seq cơ bản (không Attention): nén toàn câu nguồn vào một vector duy nhất."""

    def __init__(self, src_vocab: int, tgt_vocab: int, emb_dim: int = 24, hidden_dim: int = 32) -> None:
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, emb_dim, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb_dim, padding_idx=PAD_ID)
        self.encoder = nn.GRU(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hidden_dim, hidden_dim)
        self.decoder = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, tgt_vocab)

    def encode(self, src_ids: torch.Tensor, src_lens: torch.Tensor) -> torch.Tensor:
        emb = self.src_emb(src_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.encoder(packed)  # (2, N, hidden_dim)
        h_cat = torch.cat([h_n[0], h_n[1]], dim=-1)  # (N, 2 * hidden_dim)
        return torch.tanh(self.bridge(h_cat))  # (N, hidden_dim)

    def forward(
        self, src_ids: torch.Tensor, src_lens: torch.Tensor, dec_in: torch.Tensor
    ) -> torch.Tensor:
        h_0 = self.encode(src_ids, src_lens).unsqueeze(0)  # (1, N, hidden_dim)
        dec_emb = self.tgt_emb(dec_in)
        dec_out, _ = self.decoder(dec_emb, h_0)
        return self.out_proj(dec_out)

    @torch.no_grad()
    def greedy_decode(
        self, src_ids: torch.Tensor, src_lens: torch.Tensor, max_steps: int
    ) -> torch.Tensor:
        batch_size = src_ids.size(0)
        h = self.encode(src_ids, src_lens).unsqueeze(0)
        cur_tok = torch.full((batch_size, 1), BOS_ID, dtype=torch.long)
        preds: list[torch.Tensor] = []
        for _ in range(max_steps):
            emb = self.tgt_emb(cur_tok)
            out, h = self.decoder(emb, h)
            next_tok = self.out_proj(out.squeeze(1)).argmax(dim=-1)
            preds.append(next_tok)
            cur_tok = next_tok.unsqueeze(1)
        return torch.stack(preds, dim=1)


class BahdanauAttention(nn.Module):
    """Bahdanau Cross-Attention có hỗ trợ Padding Mask cho khóa nguồn."""

    def __init__(self, dec_dim: int, enc_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.w_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.w_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        dec_state: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_valid_mask: torch.Tensor,
        enc_proj_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # dec_state: (N, dec_dim), enc_outputs: (N, T_x, enc_dim), src_valid_mask: (N, T_x)
        q_proj = self.w_s(dec_state).unsqueeze(1)  # (N, 1, attn_dim)
        k_proj = enc_proj_cache if enc_proj_cache is not None else self.w_h(enc_outputs)
        scores = self.v_a(torch.tanh(q_proj + k_proj)).squeeze(-1)  # (N, T_x)
        scores = scores.masked_fill(~src_valid_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)  # (N, T_x)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)  # (N, enc_dim)
        return context, attn_weights


class AttnSeq2Seq(nn.Module):
    """BiGRU Encoder + GRU Decoder tích hợp Bahdanau Cross-Attention và Padding Mask."""

    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        emb_dim: int = 24,
        hidden_dim: int = 32,
        attn_dim: int = 32,
    ) -> None:
        super().__init__()
        enc_dim = 2 * hidden_dim
        self.src_emb = nn.Embedding(src_vocab, emb_dim, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb_dim, padding_idx=PAD_ID)
        self.encoder = nn.GRU(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(enc_dim, hidden_dim)
        self.attention = BahdanauAttention(hidden_dim, enc_dim, attn_dim)
        self.decoder = nn.GRUCell(emb_dim + enc_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim + enc_dim + emb_dim, tgt_vocab)

    def encode(
        self, src_ids: torch.Tensor, src_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.src_emb(src_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, h_n = self.encoder(packed)
        enc_outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=src_ids.size(1)
        )
        h_init = torch.tanh(self.bridge(torch.cat([h_n[0], h_n[1]], dim=-1)))
        valid_mask = src_ids != PAD_ID
        return enc_outputs, h_init, valid_mask

    def step(
        self,
        tok_ids: torch.Tensor,
        h: torch.Tensor,
        enc_outputs: torch.Tensor,
        valid_mask: torch.Tensor,
        enc_proj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chạy một bước Attention Decoder chung cho Teacher Forcing, Greedy và kiểm chứng mask."""
        emb_t = self.tgt_emb(tok_ids)
        ctx_t, alpha_t = self.attention(h, enc_outputs, valid_mask, enc_proj)
        h_next = self.decoder(torch.cat([emb_t, ctx_t], dim=-1), h)
        logit_t = self.out_proj(torch.cat([h_next, ctx_t, emb_t], dim=-1))
        return logit_t, h_next, alpha_t

    def decode_teacher_forced(
        self,
        enc_outputs: torch.Tensor,
        h_init: torch.Tensor,
        valid_mask: torch.Tensor,
        dec_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Giải mã theo chuỗi dec_in khi đã có đầu ra Encoder và mặt nạ nguồn."""
        enc_proj = self.attention.w_h(enc_outputs)
        h = h_init
        logits_steps: list[torch.Tensor] = []
        attn_steps: list[torch.Tensor] = []
        for t in range(dec_in.size(1)):
            logit_t, h, alpha_t = self.step(dec_in[:, t], h, enc_outputs, valid_mask, enc_proj)
            logits_steps.append(logit_t)
            attn_steps.append(alpha_t)
        return torch.stack(logits_steps, dim=1), torch.stack(attn_steps, dim=1)

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        dec_in: torch.Tensor,
        use_padding_mask: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enc_outputs, h, valid_mask = self.encode(src_ids, src_lens)
        if not use_padding_mask:
            valid_mask = torch.ones_like(valid_mask, dtype=torch.bool)
        return self.decode_teacher_forced(enc_outputs, h, valid_mask, dec_in)

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        max_steps: int,
        use_padding_mask: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_outputs, h, valid_mask = self.encode(src_ids, src_lens)
        if not use_padding_mask:
            valid_mask = torch.ones_like(valid_mask, dtype=torch.bool)
        enc_proj = self.attention.w_h(enc_outputs)

        batch_size = src_ids.size(0)
        cur_tok = torch.full((batch_size,), BOS_ID, dtype=torch.long)
        preds: list[torch.Tensor] = []
        logits_steps: list[torch.Tensor] = []
        attn_steps: list[torch.Tensor] = []

        for _ in range(max_steps):
            logit_t, h, alpha_t = self.step(cur_tok, h, enc_outputs, valid_mask, enc_proj)
            next_tok = logit_t.argmax(dim=-1)
            preds.append(next_tok)
            logits_steps.append(logit_t)
            attn_steps.append(alpha_t)
            cur_tok = next_tok

        return (
            torch.stack(preds, dim=1),
            torch.stack(attn_steps, dim=1),
            torch.stack(logits_steps, dim=1),
        )


# === SNIPPET: reordering_experiment | Huấn luyện đối chiếu PlainSeq2Seq vs AttnSeq2Seq và Alignment ===
@dataclass
class ReorderingEvalResult:
    """Kết quả huấn luyện và tensor validation để kiểm chứng Padding Mask."""

    attn_model: AttnSeq2Seq
    plain_model: PlainSeq2Seq
    va_src: torch.Tensor
    va_slens: torch.Tensor
    va_din: torch.Tensor
    sample_src: list[str]
    sample_tgt: list[str]
    sample_weights: np.ndarray
    exact: dict[str, tuple[int, int, int, int]]


def compute_seq_metrics(
    preds: torch.Tensor, targets: torch.Tensor, src_lens: torch.Tensor
) -> dict[str, float]:
    """Tính độ chính xác từng token, khớp toàn câu và khớp trên câu dài (src_len >= 7)."""
    valid = targets != PAD_ID
    tok_acc = float((preds[valid] == targets[valid]).float().mean().item())

    exact_hits = []
    long_hits = []
    for i in range(targets.size(0)):
        mask_i = valid[i]
        hit = bool(torch.equal(preds[i][mask_i], targets[i][mask_i]))
        exact_hits.append(hit)
        if int(src_lens[i].item()) >= 7:
            long_hits.append(hit)

    seq_acc = float(np.mean(exact_hits))
    long_seq_acc = float(np.mean(long_hits)) if long_hits else 0.0
    return {"tok_acc": tok_acc, "seq_acc": seq_acc, "long_seq_acc": long_seq_acc}


def train_and_evaluate() -> ReorderingEvalResult:
    """Huấn luyện và đối chiếu PlainSeq2Seq với AttnSeq2Seq trên tập dữ liệu Việt-Anh."""
    rng = set_seed(SEED)
    train_pairs, val_pairs = build_vi_en_reordering_dataset(rng)
    src_stoi, src_itos = build_vocab([s for s, _ in train_pairs])
    tgt_stoi, tgt_itos = build_vocab([t for _, t in train_pairs])

    tr_src, tr_slens, tr_din, tr_dtgt = encode_and_pad(train_pairs, src_stoi, tgt_stoi)
    va_src, va_slens, va_din, va_dtgt = encode_and_pad(val_pairs, src_stoi, tgt_stoi)

    train_loader = DataLoader(
        TensorDataset(tr_src, tr_slens, tr_din, tr_dtgt), batch_size=48, shuffle=True
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    plain_model = PlainSeq2Seq(len(src_stoi), len(tgt_stoi), emb_dim=24, hidden_dim=32)
    attn_model = AttnSeq2Seq(len(src_stoi), len(tgt_stoi), emb_dim=24, hidden_dim=32, attn_dim=32)

    for name, model in [("PlainSeq2Seq", plain_model), ("AttnSeq2Seq", attn_model)]:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.018)
        model.train()
        for _ in range(20):
            for b_src, b_slen, b_din, b_dtgt in train_loader:
                optimizer.zero_grad()
                if isinstance(model, AttnSeq2Seq):
                    logits, _ = model(b_src, b_slen, b_din)
                else:
                    logits = model(b_src, b_slen, b_din)
                loss = criterion(logits.reshape(-1, logits.size(-1)), b_dtgt.reshape(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

    plain_model.eval()
    attn_model.eval()
    max_tgt_steps = va_dtgt.size(1)

    with torch.no_grad():
        tf_plain_preds = plain_model(va_src, va_slens, va_din).argmax(dim=-1)
        ar_plain_preds = plain_model.greedy_decode(va_src, va_slens, max_tgt_steps)

        tf_attn_logits, _ = attn_model(va_src, va_slens, va_din)
        tf_attn_preds = tf_attn_logits.argmax(dim=-1)
        ar_attn_preds, _, _ = attn_model.greedy_decode(va_src, va_slens, max_tgt_steps)

    n_long = int((va_slens >= 7).sum().item())
    print(f"\n=== 2. Học {len(train_pairs)} câu, val {len(val_pairs)} câu, {n_long} câu 8 từ ===")
    print(f"{'mô hình':<12}{'token':>6}{'cả câu':>8}{'câu 8 từ':>10}")
    exact: dict[str, tuple[int, int, int, int]] = {}
    for label, preds in [("không attn", ar_plain_preds), ("attention", ar_attn_preds)]:
        m = compute_seq_metrics(preds, va_dtgt, va_slens)
        n_ok, n_long_ok = round(m["seq_acc"] * len(val_pairs)), round(m["long_seq_acc"] * n_long)
        exact[label] = (n_ok, len(val_pairs), n_long_ok, n_long)
        print(f"{label:<12}{m['tok_acc']:>6.2f}{f'{n_ok}/{len(val_pairs)}':>8}{f'{n_long_ok}/{n_long}':>10}")

    # Chọn một câu có đệm <pad> (độ dài 6) mà PlainSeq2Seq dịch sai nhưng AttnSeq2Seq dịch đúng
    def decode_until_eos(ids: torch.Tensor) -> list[str]:
        out = []
        for idx in ids.tolist():
            if idx == EOS_ID:
                break
            out.append(tgt_itos[idx])
        return out

    pick_idx = 0
    for i, (s_toks_i, t_toks_i) in enumerate(val_pairs):
        if len(s_toks_i) == 6 and decode_until_eos(ar_attn_preds[i]) == t_toks_i and decode_until_eos(ar_plain_preds[i]) != t_toks_i:
            pick_idx = i
            break

    s_toks, t_toks = val_pairs[pick_idx]
    sample_src = va_src[pick_idx : pick_idx + 1]
    sample_slen = va_slens[pick_idx : pick_idx + 1]

    with torch.no_grad():
        p_pred = plain_model.greedy_decode(sample_src, sample_slen, max_tgt_steps)[0]
        a_pred, a_weights, _ = attn_model.greedy_decode(sample_src, sample_slen, max_tgt_steps)

    a_pred_toks = decode_until_eos(a_pred[0])
    p_pred_toks = decode_until_eos(p_pred)
    print("\n=== 3. Một câu val 6 từ ===")
    print("nguồn:      " + " ".join(s_toks))
    print("đúng:       " + " ".join(t_toks))
    print("không attn: " + " ".join(p_pred_toks))
    print("attention:  " + " ".join(a_pred_toks))

    # Trọng số chú ý: hàng là từ đích tới <eos>, cột là từ nguồn kể cả <pad>
    padded_src_labels = [src_itos[int(x)] for x in sample_src[0].tolist()]
    tgt_step_labels = a_pred_toks + [EOS_TOKEN]
    mat = a_weights[0, : len(tgt_step_labels), :].numpy()
    print("\n=== 4. Hai từ nguồn được chú ý nhiều nhất ===")
    for r_idx, t_lbl in enumerate(tgt_step_labels):
        top = np.argsort(-mat[r_idx], kind="stable")[:2]
        print(f"{t_lbl}: " + ", ".join(f"{padded_src_labels[c]} {mat[r_idx, c]:.2f}" for c in top))

    return ReorderingEvalResult(
        attn_model=attn_model,
        plain_model=plain_model,
        va_src=va_src,
        va_slens=va_slens,
        va_din=va_din,
        sample_src=padded_src_labels,
        sample_tgt=tgt_step_labels,
        sample_weights=mat,
        exact=exact,
    )


# === SNIPPET: attention_mask_leakage_test | Kiểm chứng tính bất biến với nhiễu tại <pad> ===
@torch.no_grad()
def verify_padding_mask_invariance(eval_res: ReorderingEvalResult) -> None:
    """Kiểm chứng đầu ra không đổi khi nhiễu cực lớn xuất hiện tại các vị trí <pad>."""
    attn_model = eval_res.attn_model
    short_idx = int(torch.argmin(eval_res.va_slens).item())
    s_ids = eval_res.va_src[short_idx : short_idx + 1]
    s_len = eval_res.va_slens[short_idx : short_idx + 1]
    t_din = eval_res.va_din[short_idx : short_idx + 1]

    enc_clean, h_init, valid_mask = attn_model.encode(s_ids, s_len)
    enc_corrupt = enc_clean.clone()
    enc_corrupt[~valid_mask] = 50.0  # Gây nhiễu cực lớn vào vị trí <pad>
    all_ones_mask = torch.ones_like(valid_mask, dtype=torch.bool)

    logits_clean_masked, attn_clean_masked = attn_model.decode_teacher_forced(
        enc_clean, h_init, valid_mask, t_din
    )
    logits_corrupt_masked, attn_corrupt_masked = attn_model.decode_teacher_forced(
        enc_corrupt, h_init, valid_mask, t_din
    )

    logits_clean_unmasked, _ = attn_model.decode_teacher_forced(
        enc_clean, h_init, all_ones_mask, t_din
    )
    logits_corrupt_unmasked, attn_corrupt_unmasked = attn_model.decode_teacher_forced(
        enc_corrupt, h_init, all_ones_mask, t_din
    )

    diff_masked_logits = float((logits_clean_masked - logits_corrupt_masked).abs().max().item())
    diff_masked_attn = float((attn_clean_masked - attn_corrupt_masked).abs().max().item())
    pad_weight_masked = float(attn_corrupt_masked[:, :, ~valid_mask[0]].sum().item())

    diff_unmasked_logits = float(
        (logits_clean_unmasked - logits_corrupt_unmasked).abs().max().item()
    )
    pad_weight_unmasked = float(attn_corrupt_unmasked[0, 0, ~valid_mask[0]].sum().item())

    print("\n=== 5. Đặt +50 vào trạng thái encoder ở <pad> ===")
    print(f"Câu thật {int(s_len.item())} từ, đệm tới {s_ids.size(1)}")
    print(f"Có mask: logits giữ nguyên {diff_masked_logits == 0.0 and diff_masked_attn == 0.0}")
    print(f"Có mask: trọng số trên <pad> {pad_weight_masked:.2f}")
    print(f"Không mask: logits lệch tới {diff_unmasked_logits:.0f}")
    print(f"Không mask: <pad> nhận {pad_weight_unmasked:.2f} ở bước 1")

# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    verify_hand_example()
    eval_result = train_and_evaluate()
    verify_padding_mask_invariance(eval_result)


if __name__ == "__main__":
    main()
