"""NLP-05: Embeddings và Semantic Similarity (PyTorch nn.Embedding vs TF-IDF)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: sgns_embedding | Huấn luyện PyTorch nn.Embedding bằng Skip-gram Negative Sampling ===
CORPUS_SENTENCES = [
    "pin tụt nhanh hết điện sạc chậm yếu",
    "thời_lượng pin kém mau hết điện sụt nguồn",
    "giao hàng chậm trễ hẹn bưu_tá tới muộn",
    "vận_chuyển lề_mề giao trễ hàng hóa chậm",
    "đóng_gói cẩn_thận chống sốc an_toàn hộp nguyên",
    "bọc hàng kỹ_lưỡng chống va_đập hộp chắc_chắn",
    "nhân_viên tư_vấn nhiệt_tình hỗ_trợ nhanh nhẹ_nhàng",
    "chăm_sóc khách_hàng chu_đáo giải_đáp tận_tâm nhanh",
    "vải mềm mịn mặc thoáng mát dễ_chịu vừa_vặn",
    "chất_liệu cotton mát_mẻ mặc êm áo đẹp",
]


def build_vocab(sentences: list[str]) -> tuple[list[list[int]], dict[str, int], list[str], np.ndarray]:
    tokenized = [s.strip().split() for s in sentences if s.strip()]
    counts: dict[str, int] = {}
    for sent in tokenized:
        for tok in sent:
            counts[tok] = counts.get(tok, 0) + 1
    id_to_word = ["[PAD]", "[UNK]"] + sorted(counts.keys())
    word_to_id = {w: idx for idx, w in enumerate(id_to_word)}
    corpus_ids = [[word_to_id[tok] for tok in sent] for sent in tokenized]
    freqs = np.array([0.0, 0.0] + [counts[w] for w in id_to_word[2:]], dtype=np.float64)
    return corpus_ids, word_to_id, id_to_word, freqs


class SkipGramNS(nn.Module):
    """Mô hình học biểu diễn từ dày bằng PyTorch nn.Embedding + Negative Sampling."""

    def __init__(self, vocab_size: int, embed_dim: int = 16) -> None:
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.out_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        nn.init.uniform_(self.in_embed.weight[1:], -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, center: torch.Tensor, pos_ctx: torch.Tensor, neg_ctx: torch.Tensor) -> torch.Tensor:
        v_c = self.in_embed(center)
        u_o = self.out_embed(pos_ctx)
        u_neg = self.out_embed(neg_ctx)
        pos_logits = torch.sum(v_c * u_o, dim=1)
        neg_logits = torch.bmm(u_neg, v_c.unsqueeze(2)).squeeze(2)
        pos_loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        neg_loss = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits)) * neg_logits.shape[1]
        return pos_loss + neg_loss


def train_word_embeddings(embed_dim: int = 16, epochs: int = 200) -> tuple[nn.Embedding, dict[str, int], list[str], list[float]]:
    rng = set_seed(SEED)
    corpus_ids, word_to_id, id_to_word, freqs = build_vocab(CORPUS_SENTENCES)
    vocab_size = len(id_to_word)
    pairs: list[tuple[int, int]] = []
    for sent in corpus_ids:
        for i, c in enumerate(sent):
            for j in range(max(0, i - 2), min(len(sent), i + 3)):
                if i != j:
                    pairs.append((c, sent[j]))

    valid_freqs = np.maximum(freqs[2:], 1.0)
    noise_p = np.power(valid_freqs, 0.75)
    noise_p = noise_p / np.sum(noise_p)

    model = SkipGramNS(vocab_size, embed_dim=embed_dim)
    opt = torch.optim.Adam(model.parameters(), lr=0.04)
    c_t = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    o_t = torch.tensor([p[1] for p in pairs], dtype=torch.long)

    losses: list[float] = []
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(pairs)))
        neg_np = rng.choice(np.arange(2, vocab_size), size=(len(pairs), 4), p=noise_p)
        neg_t = torch.from_numpy(neg_np).long()
        opt.zero_grad()
        loss = model(c_t[perm], o_t[perm], neg_t)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    frozen_emb = nn.Embedding.from_pretrained(model.in_embed.weight.detach().clone(), freeze=True, padding_idx=0)
    return frozen_emb, word_to_id, id_to_word, losses


# === SNIPPET: semantic_vs_tfidf | So sánh Dense Embedding Mean-Pooling vs TF-IDF Lexical Match ===
def encode_sentence_dense(text: str, emb_layer: nn.Embedding, word_to_id: dict[str, int]) -> np.ndarray:
    """Mã hóa câu thành vector dày chuẩn hóa L2 bằng nn.Embedding + Masked Mean Pooling."""
    ids = [word_to_id[t] for t in text.lower().split() if t in word_to_id]
    if not ids:
        return np.zeros(emb_layer.embedding_dim, dtype=np.float64)
    with torch.no_grad():
        vecs = emb_layer(torch.tensor(ids, dtype=torch.long)).numpy().astype(np.float64)
    mean_v = vecs.mean(axis=0)
    norm = float(np.linalg.norm(mean_v))
    return mean_v / norm if norm > 1e-12 else mean_v


KB_DOCS = [
    "thời_lượng pin kém mau hết điện sụt nguồn",
    "vận_chuyển lề_mề giao trễ hàng hóa chậm",
    "bọc hàng kỹ_lưỡng chống va_đập hộp chắc_chắn",
    "chăm_sóc khách_hàng chu_đáo giải_đáp tận_tâm nhanh",
    "chất_liệu cotton mát_mẻ mặc êm áo đẹp",
]
# Truy vấn gần nghĩa với câu đích nhưng ít hoặc không trùng chữ.
SYNONYM_QUERIES = [("tụt yếu chậm sạc", 0), ("tới muộn trễ hẹn", 1), ("an_toàn nguyên chống sốc", 2)]


def similarity_tables(emb_layer: nn.Embedding, word_to_id: dict[str, int]) -> dict[str, np.ndarray]:
    """Cosine giữa 3 truy vấn và 5 câu, theo TF-IDF và theo trung bình embedding."""
    tv = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    kb_tfidf = tv.fit_transform(KB_DOCS)
    kb_dense = np.vstack([encode_sentence_dense(d, emb_layer, word_to_id) for d in KB_DOCS])
    queries = [q for q, _ in SYNONYM_QUERIES]
    q_dense = np.vstack([encode_sentence_dense(q, emb_layer, word_to_id) for q in queries])
    return {"tfidf": cosine_similarity(tv.transform(queries), kb_tfidf), "dense": cosine_similarity(q_dense, kb_dense)}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    emb_layer, word_to_id, id_to_word, losses = train_word_embeddings(embed_dim=16, epochs=200)
    print("=== 1. Học embedding (skip-gram, 16 chiều) ===")
    print(f"{len(id_to_word)} từ trong từ điển, 10 câu học")
    print(f"loss: lượt 1 {losses[0]:.2f}, lượt 200 {losses[-1]:.2f}")

    emb_mat = emb_layer.weight.numpy()
    sim_mat = cosine_similarity(emb_mat)
    print("Từ gần nhất (cosine):")
    for probe in ["pin", "giao", "đóng_gói", "nhân_viên"]:
        pid = word_to_id[probe]
        row = sim_mat[pid].copy()
        row[0] = row[1] = row[pid] = -1.0
        top = ", ".join(f"{id_to_word[i]} {row[i]:.2f}" for i in np.argsort(-row)[:2])
        print(f"  {probe}: {top}")

    print("\n=== 2. Ba truy vấn, năm câu ===")
    tables = similarity_tables(emb_layer, word_to_id)
    hits = {"tfidf": 0, "dense": 0}
    for qi, (q_text, gold) in enumerate(SYNONYM_QUERIES):
        print(f"'{q_text}', câu đúng {gold}")
        for key, label in (("tfidf", "TF-IDF"), ("dense", "embedding")):
            row = tables[key][qi]
            top = int(np.argmax(row))
            hits[key] += int(top == gold and row[top] > 0.0)
            print(f"  {label}: chọn câu {top}, cosine {row[top]:.2f}")
        print(f"  TF-IDF với câu đúng: {tables['tfidf'][qi, gold]:.2f}")
    print(f"Đúng: TF-IDF {hits['tfidf']}/3, embedding {hits['dense']}/3")

    unknown = encode_sentence_dense("xyz abc", emb_layer, word_to_id)
    kb_dense = np.vstack([encode_sentence_dense(d, emb_layer, word_to_id) for d in KB_DOCS])
    print(f"Truy vấn toàn từ lạ: độ dài vector {np.linalg.norm(unknown):.1f}")
    print(f"  cosine lớn nhất {cosine_similarity(unknown.reshape(1, -1), kb_dense).max():.2f}")


if __name__ == "__main__":
    main()
