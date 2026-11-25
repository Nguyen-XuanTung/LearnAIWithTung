"""NLP-05: Word Embeddings và Word2Vec (CBOW, Skip-gram, Negative Sampling)."""

from __future__ import annotations

import time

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


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Tính hàm Sigmoid ổn định số học bằng phân nhánh có mặt nạ."""
    x_arr = np.asarray(x, dtype=np.float64)
    orig_shape = x_arr.shape
    flat = np.atleast_1d(x_arr).ravel()
    out = np.empty_like(flat, dtype=np.float64)
    pos = flat >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-flat[pos]))
    exp_neg = np.exp(flat[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out.reshape(orig_shape)


# === SNIPPET: hand_skipgram_sgns | Tính tay Skip-gram Softmax và Negative Sampling ===
def hand_worked_skipgram_demo() -> None:
    """Đối chiếu ví dụ tính bằng tay với |V|=5, d=2 và 1 bước cập nhật SGD."""
    print("=== 1. Ví dụ tính bằng tay: Skip-gram Softmax và Negative Sampling ===")
    # Ma trận W (center embeddings, |V| x d) và W' (context embeddings, |V| x d)
    W = np.array(
        [
            [0.6, 0.2],   # 0: mèo (center w_c)
            [0.1, 0.4],   # 1: cá
            [-0.2, 0.5],  # 2: ngủ
            [0.3, -0.4],  # 3: bàn
            [-0.5, -0.1], # 4: mây
        ],
        dtype=np.float64,
    )
    W_ctx = np.array(
        [
            [0.2, 0.1],   # 0: mèo
            [0.5, 0.5],   # 1: cá (positive context w_o)
            [0.1, 0.3],   # 2: ngủ
            [0.4, -0.5],  # 3: bàn (negative sample 1)
            [-0.6, 0.2],  # 4: mây (negative sample 2)
        ],
        dtype=np.float64,
    )

    c_idx, o_idx = 0, 1
    neg_indices = [3, 4]
    v_c = W[c_idx].copy()
    u_o = W_ctx[o_idx].copy()
    U_neg = W_ctx[neg_indices].copy()

    # A. Full Softmax trên toàn bộ |V|=5 từ
    all_logits = W_ctx @ v_c
    m = np.max(all_logits)
    exp_logits = np.exp(all_logits - m)
    probs = exp_logits / np.sum(exp_logits)
    loss_softmax = float(-np.log(probs[o_idx]))

    print("Logits toàn từ điển (W' @ v_c):", np.round(all_logits, 6).tolist())
    print("Xác suất Softmax:", np.round(probs, 6).tolist())
    print(f"P(cá | mèo) = {probs[o_idx]:.6f} | Full Softmax Loss = {loss_softmax:.6f}")

    # B. Skip-gram Negative Sampling (SGNS) với k = 2 từ nhiễu: bàn (3), mây (4)
    s_pos = float(np.dot(u_o, v_c))
    s_neg = U_neg @ v_c
    sig_pos = float(sigmoid(s_pos))
    sig_neg = sigmoid(s_neg)

    # Dùng logaddexp(0, .) tương đương -log(sigmoid(.)) để ổn định số học
    loss_pos = float(np.logaddexp(0.0, -s_pos))
    loss_neg = float(np.sum(np.logaddexp(0.0, s_neg)))
    loss_sgns = loss_pos + loss_neg

    # Gradient giải tích của SGNS
    grad_vc = (sig_pos - 1.0) * u_o + np.sum(sig_neg[:, None] * U_neg, axis=0)
    grad_uo = (sig_pos - 1.0) * v_c
    grad_uneg = sig_neg[:, None] * v_c[None, :]

    print(f"s_pos = {s_pos:.4f}, sigma(s_pos) = {sig_pos:.6f}")
    print(f"s_neg = {np.round(s_neg, 4).tolist()}, sigma(s_neg) = {np.round(sig_neg, 6).tolist()}")
    print(f"SGNS Loss = {loss_pos:.6f} + {loss_neg:.6f} = {loss_sgns:.6f}")
    print("grad_v_c:", np.round(grad_vc, 6).tolist())
    print("grad_u_o:", np.round(grad_uo, 6).tolist())
    print("grad_U_neg:", np.round(grad_uneg, 6).tolist())

    # 1 bước cập nhật SGD với learning rate lr = 0.5
    lr = 0.5
    v_c_new = v_c - lr * grad_vc
    u_o_new = u_o - lr * grad_uo
    U_neg_new = U_neg - lr * grad_uneg
    s_pos_new = float(np.dot(u_o_new, v_c_new))
    s_neg_new = U_neg_new @ v_c_new
    loss_sgns_new = float(np.logaddexp(0.0, -s_pos_new) + np.sum(np.logaddexp(0.0, s_neg_new)))
    print(f"Sau 1 bước SGD (lr=0.5): s_pos tăng {s_pos:.4f} -> {s_pos_new:.4f}")
    print(f"Sau 1 bước SGD (lr=0.5): s_neg đổi {np.round(s_neg, 4).tolist()} -> {np.round(s_neg_new, 4).tolist()}")
    print(f"SGNS Loss giảm: {loss_sgns:.6f} -> {loss_sgns_new:.6f}")


# === SNIPPET: cbow_vs_skipgram_pytorch | Huấn luyện CBOW và Skip-gram Negative Sampling trên PyTorch ===
CORPUS_SENTENCES = [
    # Cụm 1: Công nghệ và học máy (từ vựng cô đọng để thấy rõ đồng xuất hiện)
    "python học_máy dữ_liệu mô_hình",
    "mô_hình học_máy tối_ưu hàm mất_mát",
    "python lập_trình thuật_toán dữ_liệu",
    "thuật_toán học_máy huấn_luyện mô_hình",
    "dữ_liệu huấn_luyện mạng nơ_ron python",
    "mạng nơ_ron tối_ưu hàm mất_mát",
    "lập_trình python thuật_toán tối_ưu",
    "học_máy dữ_liệu mạng nơ_ron",
    "python mô_hình thuật_toán học_máy",
    "lập_trình dữ_liệu mô_hình python",
    # Cụm 2: Đồ uống (từ "đá" mang nghĩa nước đá)
    "cà_phê sữa đá lạnh ngọt",
    "trà chanh đá đường mát",
    "cà_phê đen đá uống sáng",
    "trà sữa đá trân_châu ngọt",
    "nước chanh đá đường mát",
    "uống cà_phê sữa đá mát",
    "uống trà chanh đá lạnh",
    "ly cà_phê sữa đường ngọt",
    "ly trà chanh đường mát",
    "nước trà đá lạnh uống",
    # Cụm 3: Thể thao bóng đá (từ "đá" mang nghĩa hành động đá bóng)
    "cầu_thủ đá bóng sân cỏ",
    "tiền_đạo sút bóng vào gôn",
    "cầu_thủ chuyền bóng nhanh sân",
    "đội bóng đá trận chiều",
    "thủ_môn bắt bóng trước gôn",
    "tiền_đạo đá bóng vào lưới",
    "đội tuyển đá bóng sân cỏ",
    "cầu_thủ sút bóng trận chiều",
    "trọng_tài thổi trận bóng đá",
    "đội cầu_thủ chuyền bóng gôn",
]


def build_vocab_and_corpus(sentences: list[str]) -> tuple[list[list[int]], dict[str, int], list[str], np.ndarray]:
    """Xây dựng từ điển và bảng tần suất từ kho văn bản tiếng Việt đã tách từ."""
    tokenized = [s.strip().split() for s in sentences if s.strip()]
    counts: dict[str, int] = {}
    for sent in tokenized:
        for tok in sent:
            counts[tok] = counts.get(tok, 0) + 1

    id_to_word = sorted(counts.keys())
    word_to_id = {w: idx for idx, w in enumerate(id_to_word)}
    corpus_ids = [[word_to_id[tok] for tok in sent] for sent in tokenized]
    freqs = np.array([counts[w] for w in id_to_word], dtype=np.float64)
    return corpus_ids, word_to_id, id_to_word, freqs


def generate_skipgram_pairs(corpus_ids: list[list[int]], window_size: int = 2) -> list[tuple[int, int]]:
    """Sinh các cặp (center, context) cho Skip-gram."""
    pairs: list[tuple[int, int]] = []
    for sent in corpus_ids:
        n_tok = len(sent)
        for idx, center in enumerate(sent):
            left = max(0, idx - window_size)
            right = min(n_tok, idx + window_size + 1)
            for j in range(left, right):
                if j != idx:
                    pairs.append((center, sent[j]))
    return pairs


def generate_cbow_samples(corpus_ids: list[list[int]], window_size: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Sinh các mẫu (context_ids, center_id) cho CBOW với padding ở biên câu."""
    vocab_size = max(max(s) for s in corpus_ids) + 1
    contexts: list[list[int]] = []
    centers: list[int] = []
    for sent in corpus_ids:
        n_tok = len(sent)
        for idx, center in enumerate(sent):
            ctx: list[int] = []
            for offset in range(-window_size, window_size + 1):
                if offset == 0:
                    continue
                pos = idx + offset
                ctx.append(sent[pos] if 0 <= pos < n_tok else vocab_size)
            contexts.append(ctx)
            centers.append(center)
    return torch.tensor(contexts, dtype=torch.long), torch.tensor(centers, dtype=torch.long)


class SkipGramNS(nn.Module):
    """Mô hình Skip-gram với Negative Sampling (hai bảng embedding W và W')."""

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.uniform_(self.in_embed.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, center: torch.Tensor, pos_ctx: torch.Tensor, neg_ctx: torch.Tensor) -> torch.Tensor:
        """Tính hàm mất mát SGNS trung bình trên batch thông qua BCEWithLogits."""
        v_c = self.in_embed(center)        # (B, d)
        u_o = self.out_embed(pos_ctx)      # (B, d)
        u_neg = self.out_embed(neg_ctx)    # (B, k, d)

        pos_logits = torch.sum(v_c * u_o, dim=1)                      # (B,)
        neg_logits = torch.bmm(u_neg, v_c.unsqueeze(2)).squeeze(2)    # (B, k)

        pos_loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        neg_loss = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits)) * neg_logits.shape[1]
        return pos_loss + neg_loss


class CBOWModel(nn.Module):
    """Mô hình CBOW dự đoán từ trung tâm từ trung bình vector các từ ngữ cảnh."""

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=vocab_size)
        self.out_proj = nn.Linear(embed_dim, vocab_size, bias=False)
        self.pad_idx = vocab_size
        nn.init.uniform_(self.in_embed.weight[:-1], -0.5 / embed_dim, 0.5 / embed_dim)

    def forward(self, context_ids: torch.Tensor) -> torch.Tensor:
        """Trả về raw logits (B, |V|) cho từ trung tâm."""
        emb = self.in_embed(context_ids)  # (B, 2m, d)
        mask = (context_ids != self.pad_idx).unsqueeze(-1).float()
        ctx_mean = emb.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.out_proj(ctx_mean)


def train_models() -> tuple[np.ndarray, np.ndarray, dict[str, int], list[str]]:
    """Huấn luyện Skip-gram NS và CBOW trên tập câu tiếng Việt tổng hợp."""
    print("\n=== 2. Huấn luyện Skip-gram (SGNS) và CBOW bằng PyTorch ===")
    rng = set_seed(SEED)
    corpus_ids, word_to_id, id_to_word, freqs = build_vocab_and_corpus(CORPUS_SENTENCES)
    vocab_size = len(id_to_word)
    embed_dim = 12
    window_size = 2
    num_neg = 5

    # Phân phối nhiễu P_n(w) tỷ lệ với f(w)^(3/4)
    noise_weights = np.power(freqs, 0.75)
    noise_probs = noise_weights / np.sum(noise_weights)

    pairs = generate_skipgram_pairs(corpus_ids, window_size=window_size)
    centers_t = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    pos_ctx_t = torch.tensor([p[1] for p in pairs], dtype=torch.long)

    sgns = SkipGramNS(vocab_size, embed_dim)
    opt_sgns = torch.optim.Adam(sgns.parameters(), lr=0.04)

    n_pairs = len(pairs)
    for epoch in range(1, 151):
        perm = torch.from_numpy(rng.permutation(n_pairs))
        c_shuf = centers_t[perm]
        o_shuf = pos_ctx_t[perm]
        neg_np = rng.choice(vocab_size, size=(n_pairs, num_neg), p=noise_probs)
        neg_t = torch.from_numpy(neg_np).long()

        opt_sgns.zero_grad()
        loss = sgns(c_shuf, o_shuf, neg_t)
        loss.backward()
        opt_sgns.step()
        if epoch in (1, 75, 150):
            print(f"[SGNS] Epoch {epoch:3d}/150 | loss = {loss.item():.4f}")

    # Huấn luyện CBOW trên cùng ngữ liệu
    cbow_ctx, cbow_tgt = generate_cbow_samples(corpus_ids, window_size=window_size)
    cbow = CBOWModel(vocab_size, embed_dim)
    opt_cbow = torch.optim.Adam(cbow.parameters(), lr=0.04)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 151):
        opt_cbow.zero_grad()
        logits = cbow(cbow_ctx)
        loss = criterion(logits, cbow_tgt)
        loss.backward()
        opt_cbow.step()
        if epoch in (1, 75, 150):
            print(f"[CBOW] Epoch {epoch:3d}/150 | loss = {loss.item():.4f}")

    with torch.no_grad():
        emb_sgns = sgns.in_embed.weight.detach().cpu().numpy().copy()
        emb_cbow = cbow.in_embed.weight[:-1].detach().cpu().numpy().copy()

    print(f"Từ điển: {vocab_size} từ | Số cặp Skip-gram: {n_pairs} | Số mẫu CBOW: {len(cbow_tgt)}")
    return emb_sgns, emb_cbow, word_to_id, id_to_word


# === SNIPPET: analogy_and_eval | Cosine Similarity, Word Analogy và giới hạn đa nghĩa ===
def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Chuẩn hóa L2 theo từng hàng với ngưỡng bảo vệ chia cho 0."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def most_similar(
    query: str,
    embeddings: np.ndarray,
    word_to_id: dict[str, int],
    id_to_word: list[str],
    top_k: int = 4,
) -> list[tuple[str, float]]:
    """Tìm top_k từ gần nhất theo Cosine Similarity."""
    normed = l2_normalize(embeddings)
    q_vec = normed[word_to_id[query]]
    sims = normed @ q_vec
    sims[word_to_id[query]] = -np.inf
    top_ids = np.argsort(-sims)[:top_k]
    return [(id_to_word[i], round(float(sims[i]), 4)) for i in top_ids]


def solve_analogy(
    a: str,
    b: str,
    c: str,
    embeddings: np.ndarray,
    word_to_id: dict[str, int],
    id_to_word: list[str],
    exclude_inputs: bool = True,
) -> tuple[str, float]:
    """Giải bài toán tương tự a : b :: c : ? bằng vector v_b - v_a + v_c."""
    normed = l2_normalize(embeddings)
    target = normed[word_to_id[b]] - normed[word_to_id[a]] + normed[word_to_id[c]]
    target = target / max(float(np.linalg.norm(target)), 1e-12)
    sims = normed @ target
    if exclude_inputs:
        for w in (a, b, c):
            sims[word_to_id[w]] = -np.inf
    best_id = int(np.argmax(sims))
    return id_to_word[best_id], round(float(sims[best_id]), 4)


def evaluate_embeddings(
    emb_sgns: np.ndarray,
    emb_cbow: np.ndarray,
    word_to_id: dict[str, int],
    id_to_word: list[str],
) -> None:
    """Kiểm tra láng giềng gần nhất, hiện tượng đa nghĩa và phép suy luận tương tự."""
    print("\n=== 3. Đánh giá láng giềng ngữ nghĩa, đa nghĩa và Word Analogy ===")
    for word in ["python", "cà_phê", "bóng", "đá"]:
        neighbors_sg = most_similar(word, emb_sgns, word_to_id, id_to_word, top_k=4)
        neighbors_cb = most_similar(word, emb_cbow, word_to_id, id_to_word, top_k=4)
        print(f"SGNS nearest('{word}'): {neighbors_sg}")
        print(f"CBOW nearest('{word}'): {neighbors_cb}")

    # Kiểm tra trực tiếp giới hạn đa nghĩa (polysemy) của từ "đá"
    normed = l2_normalize(emb_sgns)
    cos_da_tra = float(normed[word_to_id["đá"]] @ normed[word_to_id["trà"]])
    cos_da_cauthu = float(normed[word_to_id["đá"]] @ normed[word_to_id["cầu_thủ"]])
    cos_tra_cauthu = float(normed[word_to_id["trà"]] @ normed[word_to_id["cầu_thủ"]])
    print(
        f"Đa nghĩa 'đá': cos(đá, trà)={cos_da_tra:.4f} | cos(đá, cầu_thủ)={cos_da_cauthu:.4f} | "
        f"cos(trà, cầu_thủ)={cos_tra_cauthu:.4f}"
    )

    # Minh họa Word Analogy trên không gian embedding cấu trúc (bù trừ quan hệ)
    ana_words = ["vua", "hoàng_hậu", "đàn_ông", "phụ_nữ", "hà_nội", "việt_nam", "tokyo", "nhật_bản"]
    ana_w2id = {w: i for i, w in enumerate(ana_words)}
    ana_emb = np.array(
        [
            [0.90, 0.40, 0.10],   # vua: quyền lực + nam
            [0.90, -0.40, 0.10],  # hoàng_hậu: quyền lực + nữ
            [0.10, 0.40, 0.10],   # đàn_ông: thường dân + nam
            [0.10, -0.40, 0.10],  # phụ_nữ: thường dân + nữ
            [-0.80, 0.00, 0.70],  # hà_nội: thủ đô + đông nam á
            [-0.55, 0.00, 0.70],  # việt_nam: quốc gia + đông nam á
            [-0.80, 0.00, -0.70], # tokyo: thủ đô + đông á
            [-0.55, 0.00, -0.70], # nhật_bản: quốc gia + đông á
        ],
        dtype=np.float64,
    )
    ans_clean = solve_analogy("đàn_ông", "vua", "phụ_nữ", ana_emb, ana_w2id, ana_words, exclude_inputs=True)
    ans_buggy = solve_analogy("hà_nội", "việt_nam", "tokyo", ana_emb, ana_w2id, ana_words, exclude_inputs=False)
    ans_geo = solve_analogy("hà_nội", "việt_nam", "tokyo", ana_emb, ana_w2id, ana_words, exclude_inputs=True)
    print(f"Analogy giới tính: đàn_ông : vua :: phụ_nữ : {ans_clean}")
    print(f"Analogy địa lý (loại input): hà_nội : việt_nam :: tokyo : {ans_geo}")
    print(f"Analogy địa lý (lỗi quên loại input): hà_nội : việt_nam :: tokyo : {ans_buggy}")


def main() -> None:
    t0 = time.perf_counter()
    hand_worked_skipgram_demo()
    emb_sgns, emb_cbow, word_to_id, id_to_word = train_models()
    evaluate_embeddings(emb_sgns, emb_cbow, word_to_id, id_to_word)
    print(f"\nTổng thời gian chạy: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
