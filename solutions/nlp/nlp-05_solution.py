"""Lời giải đầy đủ cho bài tập NLP-05: Word Embeddings và Semantic Similarity."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer


CORPUS = [
    ["pin", "yếu", "nhanh", "hết", "thời_lượng", "kém", "tụt", "nhanh"],
    ["sạc", "chậm", "pin", "tụt", "nhanh", "hết", "điện", "kém"],
    ["giao", "hàng", "lề_mề", "vận_chuyển", "trễ", "hẹn", "đợi", "lâu"],
    ["vận_chuyển", "nhanh", "giao", "hàng", "đúng", "hẹn", "rất", "tốt"],
    ["đóng_gói", "cẩn_thận", "chống", "sốc", "nguyên", "vẹn", "an_toàn"],
    ["hộp", "đóng_gói", "chắc_chắn", "chống", "va_đập", "an_toàn"],
]


def build_skipgram_pairs(sentences: list[list[str]], word2id: dict[str, int], window_size: int = 2) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for sent in sentences:
        ids = [word2id[w] for w in sent if w in word2id]
        for i, center in enumerate(ids):
            left = max(0, i - window_size)
            right = min(len(ids), i + window_size + 1)
            for j in range(left, right):
                if j != i:
                    pairs.append((center, ids[j]))
    return pairs


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 24) -> None:
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.out_embed = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        nn.init.uniform_(self.in_embed.weight, -0.5 / emb_dim, 0.5 / emb_dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, center: torch.Tensor, pos_ctx: torch.Tensor, neg_ctx: torch.Tensor) -> torch.Tensor:
        u = self.in_embed(center)
        v_pos = self.out_embed(pos_ctx)
        v_neg = self.out_embed(neg_ctx)
        pos_score = F.logsigmoid((u * v_pos).sum(dim=-1))
        neg_dot = torch.bmm(v_neg, u.unsqueeze(-1)).squeeze(-1)
        neg_score = F.logsigmoid(-neg_dot).sum(dim=-1)
        return -(pos_score + neg_score).mean()


def safe_mean_pool(sentence: str, word2id: dict[str, int], emb_normed: np.ndarray, idf_weights: dict[str, float] | None = None) -> np.ndarray:
    vecs = []
    weights = []
    for w in sentence.lower().split():
        if w in word2id and word2id[w] != 0:
            vecs.append(emb_normed[word2id[w]])
            weights.append(idf_weights.get(w, 1.0) if idf_weights else 1.0)
    if not vecs:
        return np.zeros(emb_normed.shape[1], dtype=np.float32)
    weighted = np.average(np.stack(vecs, axis=0), axis=0, weights=weights)
    norm = float(np.linalg.norm(weighted))
    return (weighted / max(norm, 1e-12)).astype(np.float32)


def main() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    word2id = {"<PAD>": 0}
    for s in CORPUS:
        for w in s:
            if w not in word2id:
                word2id[w] = len(word2id)
    id2word = {v: k for k, v in word2id.items()}

    pairs = build_skipgram_pairs(CORPUS, word2id, window_size=2)
    print(f"Ex1 pairs={len(pairs)} | vocab={len(word2id)}")

    model = SkipGramNS(len(word2id), emb_dim=24)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    c_t = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    p_t = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    for epoch in range(1, 181):
        neg = torch.randint(1, len(word2id), (len(pairs), 5))
        opt.zero_grad()
        loss = model(c_t, p_t, neg)
        loss.backward()
        opt.step()
    print(f"Ex2 SGNS final loss={float(loss.item()):.4f}")

    emb_raw = model.in_embed.weight.detach().numpy()
    norms = np.linalg.norm(emb_raw, axis=1, keepdims=True)
    emb_norm = emb_raw / np.clip(norms, 1e-12, None)

    oov_vec = safe_mean_pool("tu_hoan_toan_la_oov", word2id, emb_norm)
    assert not np.isnan(oov_vec).any() and float(np.linalg.norm(oov_vec)) == 0.0
    print("Ex3 safe_mean_pool OOV returned zero vector without NaN")

    # Bài 4: Neighbors và đối chiếu TF-IDF
    pin_id = word2id["pin"]
    sims = emb_norm @ emb_norm[pin_id]
    top_n = [(id2word[int(i)], round(float(sims[i]), 3)) for i in np.argsort(-sims) if i not in (0, pin_id)][:3]
    print("Ex4 neighbors('pin'):", top_n)

    docs = ["pin yếu nhanh hết thời_lượng kém", "giao hàng lề_mề vận_chuyển trễ hẹn", "đóng_gói cẩn_thận chống sốc nguyên vẹn"]
    tfv = TfidfVectorizer()
    d_tf = tfv.fit_transform(docs).toarray()
    d_dense = np.stack([safe_mean_pool(d, word2id, emb_norm) for d in docs])
    q = "tụt sạc chậm kém"
    tf_idx = int(np.argmax(d_tf @ tfv.transform([q]).toarray()[0]))
    de_idx = int(np.argmax(d_dense @ safe_mean_pool(q, word2id, emb_norm)))
    print(f"Ex4 query='{q}' -> TF-IDF=doc[{tf_idx}] vs Dense=doc[{de_idx}]")

    # Bài 5: IDF-weighted pooling
    idf_w = {"pin": 2.5, "yếu": 2.2, "rất": 0.4}
    wv = safe_mean_pool("pin yếu rất nhanh", word2id, emb_norm, idf_weights=idf_w)
    assert np.isclose(np.linalg.norm(wv), 1.0, atol=1e-5)
    print(f"Ex5 IDF-weighted unit norm={np.linalg.norm(wv):.6f}")


if __name__ == "__main__":
    main()
