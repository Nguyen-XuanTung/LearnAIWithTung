"""Lời giải bài tập NLP-11: LoRA Forward/Merge, Masked Mean Pooling và Truy hồi Cosine."""

from __future__ import annotations

import numpy as np


def lora_forward_and_merge(
    x: np.ndarray,
    w0: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính đầu ra LoRA trước khi gộp và ma trận trọng số W_merged sau khi gộp.

    Quy ước kích thước:
    - x: (N, d_in)
    - w0: (d_out, d_in)
    - lora_a: (r, d_in)
    - lora_b: (d_out, r)
    """
    if x.ndim != 2 or w0.ndim != 2 or lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("Tất cả đầu vào x, w0, lora_a, lora_b phải là mảng 2 chiều.")
    if alpha <= 0:
        raise ValueError("alpha phải > 0.")

    d_out, d_in = w0.shape
    rank, a_in = lora_a.shape
    b_out, b_rank = lora_b.shape
    if x.shape[1] != d_in or a_in != d_in or b_out != d_out or rank != b_rank or rank <= 0:
        raise ValueError("Kích thước giữa x, w0, lora_a và lora_b không tương thích.")

    scaling = alpha / float(rank)
    h_unmerged = x @ w0.T + scaling * ((x @ lora_a.T) @ lora_b.T)
    w_merged = w0 + scaling * (lora_b @ lora_a)
    return h_unmerged.astype(np.float64), w_merged.astype(np.float64)


def masked_mean_pool(
    token_embeddings: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    """Tính vector câu bằng Masked Mean Pooling trên các token thật (bỏ qua [PAD])."""
    if token_embeddings.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("token_embeddings phải có dạng (N, T, d) và attention_mask dạng (N, T).")
    if token_embeddings.shape[:2] != attention_mask.shape:
        raise ValueError("Hai chiều (N, T) của token_embeddings và attention_mask phải khớp nhau.")

    mask = attention_mask.astype(np.float64)[..., None]
    counts = mask.sum(axis=1)
    if np.any(counts <= 0):
        raise ValueError("Mỗi câu phải có ít nhất một token thật (attention_mask > 0).")
    summed = (token_embeddings.astype(np.float64) * mask).sum(axis=1)
    return summed / counts


def retrieve_topk_cosine(
    query_embeds: np.ndarray,
    doc_embeds: np.ndarray,
    gold_indices: list[int],
    k: int = 3,
) -> dict[str, object]:
    """Chuẩn hóa L2, tính Cosine Similarity và đánh giá Recall@1, Recall@k, MRR."""
    if query_embeds.ndim != 2 or doc_embeds.ndim != 2:
        raise ValueError("query_embeds và doc_embeds phải là mảng 2 chiều.")
    if query_embeds.shape[0] == 0 or doc_embeds.shape[0] == 0:
        raise ValueError("query_embeds và doc_embeds phải có ít nhất một vector.")
    if query_embeds.shape[1] != doc_embeds.shape[1]:
        raise ValueError("Số chiều embedding giữa truy vấn và tài liệu phải bằng nhau.")
    if len(gold_indices) != query_embeds.shape[0]:
        raise ValueError("Số lượng nhãn gold_indices phải bằng số lượng truy vấn.")
    if k <= 0 or k > doc_embeds.shape[0]:
        raise ValueError("k phải nằm trong khoảng [1, num_docs].")

    q_norms = np.linalg.norm(query_embeds, axis=1, keepdims=True)
    d_norms = np.linalg.norm(doc_embeds, axis=1, keepdims=True)
    if np.any(q_norms == 0) or np.any(d_norms == 0):
        raise ValueError("Vector embedding không được có chuẩn L2 bằng 0.")

    q_unit = query_embeds / q_norms
    d_unit = doc_embeds / d_norms
    sim = q_unit @ d_unit.T

    ranked = np.argsort(-sim, axis=1)
    top1_indices = ranked[:, 0].tolist()
    top1_scores = [float(sim[i, idx]) for i, idx in enumerate(top1_indices)]

    hit_1 = 0
    hit_k = 0
    mrr_sum = 0.0
    for i, gold in enumerate(gold_indices):
        if gold < 0 or gold >= doc_embeds.shape[0]:
            raise ValueError(f"Chỉ số gold không hợp lệ: {gold}")
        pos = int(np.where(ranked[i] == gold)[0][0]) + 1
        if pos == 1:
            hit_1 += 1
        if pos <= k:
            hit_k += 1
        mrr_sum += 1.0 / pos

    n_q = len(gold_indices)
    return {
        "top1_indices": top1_indices,
        "top1_scores": top1_scores,
        "recall_at_1": hit_1 / n_q,
        "recall_at_k": hit_k / n_q,
        "mrr": mrr_sum / n_q,
    }


if __name__ == "__main__":
    x = np.array([[2.0, 1.0, 0.0, 2.0]])
    w0 = np.eye(4)
    lora_a = np.array([[1.0, 0.0, -1.0, 0.5]])
    lora_b = np.array([[0.5], [-0.5], [0.0], [1.0]])
    h_unmerged, w_merged = lora_forward_and_merge(x, w0, lora_a, lora_b, alpha=2.0)
    h_merged = x @ w_merged.T
    print("LoRA h_unmerged:", np.round(h_unmerged, 4).tolist())
    print("Max diff merge :", f"{np.max(np.abs(h_unmerged - h_merged)):.8f}")

    tok_emb = np.array(
        [
            [[1.0, 0.0], [1.0, 2.0], [2.0, -2.0], [2.0, -2.0]],
            [[0.0, 2.0], [0.0, 0.0], [4.0, 4.0], [4.0, 4.0]],
        ]
    )
    mask = np.array([[1, 1, 0, 0], [1, 1, 0, 0]])
    q_pool = masked_mean_pool(tok_emb, mask)
    docs = np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 3.0]])
    res = retrieve_topk_cosine(q_pool, docs, gold_indices=[0, 2], k=2)
    print("Masked pooled  :", np.round(q_pool, 4).tolist())
    print(
        f"Top1={res['top1_indices']}, R@1={res['recall_at_1']:.4f}, "
        f"R@2={res['recall_at_k']:.4f}, MRR={res['mrr']:.4f}"
    )
