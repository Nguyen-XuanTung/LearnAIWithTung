"""Lời giải đầy đủ cho bài tập GenAI-02: Chunking và FAISS Vector Search."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.clip(norms, 1e-12, None)


def verify_l2_ip_identity(n_pairs: int = 100, dim: int = 64, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    u = l2_normalize(rng.normal(size=(n_pairs, dim)).astype(np.float32))
    v = l2_normalize(rng.normal(size=(n_pairs, dim)).astype(np.float32))
    euclid_sq = np.sum((u - v) ** 2, axis=1)
    ip_equiv = 2.0 * (1.0 - np.sum(u * v, axis=1))
    return float(np.max(np.abs(euclid_sq - ip_equiv)))


def recursive_sentence_chunking(text: str, max_chars: int = 180, overlap_sentences: int = 1) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    for sent in sentences:
        candidate = " ".join(buf + [sent]) if buf else sent
        if len(candidate) <= max_chars or not buf:
            buf.append(sent)
        else:
            chunks.append(" ".join(buf))
            buf = buf[-overlap_sentences:] if overlap_sentences > 0 else []
            buf.append(sent)
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def safe_cosine_search(corpus_vecs: np.ndarray, query_vec: np.ndarray) -> int:
    c_norm = l2_normalize(np.asarray(corpus_vecs, dtype=np.float32))
    q_norm = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1)).reshape(-1)
    scores = c_norm @ q_norm
    return int(np.argmax(scores))


class MiniFlatIPIndex:
    def __init__(self) -> None:
        self.vecs: np.ndarray | None = None
        self.metas: list[dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, metadatas: list[dict[str, Any]]) -> None:
        normed = l2_normalize(np.asarray(embeddings, dtype=np.float32))
        self.vecs = normed if self.vecs is None else np.vstack([self.vecs, normed])
        self.metas.extend(metadatas)

    def search(self, query_vec: np.ndarray, top_k: int = 2, category: str | None = None) -> list[tuple[dict[str, Any], float]]:
        assert self.vecs is not None
        q = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1)).reshape(-1)
        cand_indices = [
            i for i, m in enumerate(self.metas)
            if category is None or m.get("category") == category
        ]
        if not cand_indices:
            return []
        scores = self.vecs[cand_indices] @ q
        order = np.argsort(-scores)[: min(top_k, len(cand_indices))]
        return [(self.metas[cand_indices[int(idx)]], float(scores[int(idx)])) for idx in order]


def main() -> None:
    max_diff = verify_l2_ip_identity()
    assert max_diff < 1e-5
    print(f"Ex1 max_diff={max_diff:.2e}")

    policy_text = (
        "Khách hàng được đổi trả miễn phí trong 7 ngày nếu sản phẩm còn nguyên tem. "
        "Phí giao hàng hỏa tốc nội thành là 35000 đồng cho đơn dưới 500000 đồng. "
        "Thời gian hoàn tiền về ví điện tử là 24 giờ sau khi kho xác nhận. "
        "Đơn hàng có dấu hiệu cấn móp vỏ hộp có quyền từ chối nhận ngay với bưu tá. "
        "Trung tâm bảo hành làm việc từ thứ hai đến thứ bảy hàng tuần."
    )
    chunks = recursive_sentence_chunking(policy_text, max_chars=180, overlap_sentences=1)
    print(f"Ex2 recursive chunks={len(chunks)} | sample_overlap_start='{chunks[1][:35]}...'")

    # Bài 3: L2 normalization fix
    corpus = np.array([[10.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    query = np.array([0.6, 0.8], dtype=np.float32)
    best_idx = safe_cosine_search(corpus, query)
    assert best_idx == 1
    print(f"Ex3 best_idx={best_idx} (chuẩn hóa L2 tránh vector dài áp đảo)")

    # Bài 4 & 5: Vector Index + Metadata filter & Benchmark chunking
    docs = [
        ("delivery", "Phí giao hàng hỏa tốc trong ngày là 35000 đồng cho đơn dưới 500000 đồng. Giao hàng tiêu chuẩn mất 2 đến 3 ngày toàn quốc."),
        ("electronics", "Bàn phím cơ có đèn báo pin yếu nhấp nháy màu đỏ cạnh phím CapsLock khi pin còn dưới 10 phần trăm."),
        ("home", "Nồi chiên không dầu 6 lít hoạt động dải nhiệt 80 đến 200 độ C, lần đầu nên chạy không tải với lát chanh 10 phút."),
        ("delivery", "Chính sách hoàn tiền về ví điện tử mất 24 giờ sau kiểm định trả hàng lỗi."),
    ]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    all_chunks = []
    all_metas = []
    for idx, (cat, txt) in enumerate(docs):
        for c in recursive_sentence_chunking(txt, max_chars=180, overlap_sentences=1):
            all_chunks.append(c)
            all_metas.append({"doc_id": idx, "category": cat, "text": c})
    mat = vec.fit_transform(all_chunks).toarray().astype(np.float32)
    index = MiniFlatIPIndex()
    index.add(mat, all_metas)
    q_mat = vec.transform(["đèn đỏ nhấp nháy cạnh phím CapsLock"]).toarray().astype(np.float32)
    hits = index.search(q_mat[0], top_k=1, category="electronics")
    assert len(hits) == 1 and hits[0][0]["category"] == "electronics"
    print(f"Ex4 filter='electronics' -> hit_doc={hits[0][0]['doc_id']} score={hits[0][1]:.4f}")

    # So sánh Fixed 80 vs Recursive 180
    fixed_chunks, fixed_cats = [], []
    for idx, (cat, txt) in enumerate(docs):
        for s in range(0, len(txt), 80):
            fixed_chunks.append(txt[s: s + 80])
            fixed_cats.append(idx)
    vec_f = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    mat_f = l2_normalize(vec_f.fit_transform(fixed_chunks).toarray().astype(np.float32))
    queries = [
        ("đèn đỏ phím CapsLock", 1),
        ("phí giao hàng hỏa tốc 35000", 0),
        ("nồi chiên không dầu khử mùi", 2),
        ("hoàn tiền ví điện tử 24 giờ", 3),
    ]
    r_fixed = sum(
        1 for q, gold in queries
        if fixed_cats[int(np.argmax(mat_f @ l2_normalize(vec_f.transform([q]).toarray().astype(np.float32))[0]))] == gold
    ) / len(queries)
    r_rec = sum(
        1 for q, gold in queries
        if index.search(vec.transform([q]).toarray().astype(np.float32)[0], top_k=1)[0][0]["doc_id"] == gold
    ) / len(queries)
    print(f"Ex5 Recall@1 Fixed(80)={r_fixed:.2f} vs Recursive(180)={r_rec:.2f}")


if __name__ == "__main__":
    main()
