"""Lời giải bài tập NLP-05: Skip-gram Negative Sampling và Word Analogy bằng NumPy."""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    orig_shape = x_arr.shape
    flat = np.atleast_1d(x_arr).ravel()
    out = np.empty_like(flat, dtype=np.float64)
    pos = flat >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-flat[pos]))
    exp_neg = np.exp(flat[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out.reshape(orig_shape)


def build_skipgram_pairs(token_ids: list[int], window_size: int) -> list[tuple[int, int]]:
    """Sinh danh sách cặp (center_id, context_id) theo cửa sổ trượt hai phía."""
    if not isinstance(token_ids, list) or len(token_ids) < 2:
        raise ValueError("token_ids phải là danh sách có ít nhất 2 token.")
    if not isinstance(window_size, int) or window_size < 1:
        raise ValueError("window_size phải là số nguyên >= 1.")

    pairs: list[tuple[int, int]] = []
    n_tokens = len(token_ids)
    for idx, center_id in enumerate(token_ids):
        left = max(0, idx - window_size)
        right = min(n_tokens, idx + window_size + 1)
        for j in range(left, right):
            if j != idx:
                pairs.append((int(center_id), int(token_ids[j])))
    return pairs


def sgns_loss_and_grads(
    v_c: np.ndarray,
    u_pos: np.ndarray,
    u_neg: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Tính mất mát Skip-gram Negative Sampling và gradient theo v_c, u_pos, u_neg."""
    vc = np.asarray(v_c, dtype=np.float64)
    upos = np.asarray(u_pos, dtype=np.float64)
    uneg = np.asarray(u_neg, dtype=np.float64)

    if vc.ndim != 1 or upos.ndim != 1 or uneg.ndim != 2:
        raise ValueError("v_c và u_pos phải là mảng 1D (d,), u_neg phải là mảng 2D (k, d).")
    if vc.shape[0] == 0 or vc.shape != upos.shape or uneg.shape[0] == 0 or uneg.shape[1] != vc.shape[0]:
        raise ValueError("Chiều vector embedding giữa v_c, u_pos và u_neg không khớp hoặc rỗng.")

    s_pos = float(np.dot(upos, vc))
    s_neg = uneg @ vc  # (k,)

    # Sử dụng logaddexp để tránh tràn số khi tính -log(sigmoid(.))
    loss = float(np.logaddexp(0.0, -s_pos) + np.sum(np.logaddexp(0.0, s_neg)))

    sig_pos = float(_sigmoid(np.array(s_pos)))
    sig_neg = _sigmoid(s_neg)

    grad_vc = (sig_pos - 1.0) * upos + np.sum(sig_neg[:, None] * uneg, axis=0)
    grad_upos = (sig_pos - 1.0) * vc
    grad_uneg = sig_neg[:, None] * vc[None, :]
    return loss, grad_vc, grad_upos, grad_uneg


def analogy_top_k(
    query_words: tuple[str, str, str],
    embeddings: np.ndarray,
    id_to_word: list[str],
    top_k: int = 1,
) -> list[tuple[str, float]]:
    """Giải bài toán a : b :: c : ? bằng vector v_b - v_a + v_c theo Cosine Similarity."""
    if len(query_words) != 3:
        raise ValueError("query_words phải gồm đúng 3 từ (a, b, c).")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k phải là số nguyên >= 1.")

    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] != len(id_to_word) or emb.shape[0] < 4:
        raise ValueError("embeddings phải có dạng (|V|, d) khớp id_to_word và có ít nhất 4 từ.")

    word_to_id = {w: idx for idx, w in enumerate(id_to_word)}
    for w in query_words:
        if w not in word_to_id:
            raise ValueError(f"Từ '{w}' không tồn tại trong từ điển.")

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Không thể chuẩn hóa vector embedding có chuẩn bằng 0.")
    normed = emb / norms

    a, b, c = query_words
    target = normed[word_to_id[b]] - normed[word_to_id[a]] + normed[word_to_id[c]]
    target_norm = float(np.linalg.norm(target))
    if target_norm <= 1e-12:
        raise ValueError("Vector truy vấn suy luận tương tự bị suy biến về 0.")
    target = target / target_norm

    sims = normed @ target
    for w in query_words:
        sims[word_to_id[w]] = -np.inf

    available = len(id_to_word) - len(set(query_words))
    k = min(top_k, available)
    top_ids = np.argsort(-sims)[:k]
    return [(id_to_word[int(idx)], round(float(sims[int(idx)]), 6)) for idx in top_ids]


if __name__ == "__main__":
    pairs = build_skipgram_pairs([0, 1, 2, 3], window_size=1)
    print("pairs:", pairs)

    v_c = np.array([0.6, 0.2])
    u_pos = np.array([0.5, 0.5])
    u_neg = np.array([[0.4, -0.5], [-0.6, 0.2]])
    loss, g_vc, g_pos, g_neg = sgns_loss_and_grads(v_c, u_pos, u_neg)
    print("sgns_loss:", round(loss, 6))
    print("grad_vc:", np.round(g_vc, 6).tolist())
    print("grad_upos:", np.round(g_pos, 6).tolist())

    words = ["vua", "hoàng_hậu", "đàn_ông", "phụ_nữ", "bác_sĩ"]
    emb = np.array(
        [
            [0.9, 0.85, 0.1],
            [0.9, -0.85, 0.1],
            [0.1, 0.85, 0.1],
            [0.1, -0.85, 0.1],
            [0.3, 0.0, -0.8],
        ]
    )
    print("analogy:", analogy_top_k(("đàn_ông", "vua", "phụ_nữ"), emb, words, top_k=2))
