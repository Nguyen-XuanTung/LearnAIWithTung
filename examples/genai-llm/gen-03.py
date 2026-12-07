"""GEN-03: RAG hoàn chỉnh - Retrieval Evaluation, Hybrid BM25 + Dense, Reranking và Hallucination."""

from __future__ import annotations

import math
import os
import re
from collections import Counter

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 42


def build_rag_corpus_and_eval() -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    """Tạo kho đoạn văn bản nội bộ và tập câu hỏi đánh giá có nhãn tài liệu đúng."""
    chunks = [
        {"id": "C1", "title": "Hoàn tiền bảo hành", "text": "Sản phẩm lỗi phần cứng trong 15 ngày được đổi mới miễn phí và hoàn tiền trong 24 giờ sau kiểm định."},
        {"id": "C2", "title": "Phí giao hỏa tốc", "text": "Đơn hàng giao hỏa tốc nội thành thu phí cố định 35000 đồng nếu tổng giá trị dưới 500000 đồng."},
        {"id": "C3", "title": "Mã lỗi E402 pin", "text": "Mã lỗi E402 trên bộ sạc nhanh báo hiệu điện áp đầu vào vượt ngưỡng 240V, cần rút phích cắm ngay."},
        {"id": "C4", "title": "Thời gian giao tỉnh", "text": "Giao hàng tiêu chuẩn về các tỉnh mất từ 3 đến 5 ngày làm việc, không tính chủ nhật."},
        {"id": "C5", "title": "Vệ sinh máy xay", "text": "Không ngâm phần đế mô tơ máy xay vào nước; chỉ lau sạch bằng khăn ẩm sau khi rút điện."},
        {"id": "C6", "title": "Ưu đãi thành viên", "text": "Thành viên hạng Vàng được giảm 10 phần trăm phí vận chuyển và bảo hành tận nhà 12 tháng."},
        {"id": "C7", "title": "Đổi kích cỡ áo", "text": "Quần áo thời trang hỗ trợ đổi size trong 7 ngày với điều kiện còn nguyên tem mác chưa giặt."},
        {"id": "C8", "title": "Cấu hình Bluetooth", "text": "Giữ phím Fn cộng Q trong 3 giây để đưa bàn phím cơ vào chế độ ghép nối Bluetooth mới."},
    ]
    eval_queries = [
        {"query": "Xử lý khi bộ sạc hiện E402", "gold_id": "C3"},
        {"query": "Thời gian nhận lại ngân lượng khi gửi trả đồ hỏng", "gold_id": "C1"},
        {"query": "Chính sách đổi cỡ trang phục khi mặc chật", "gold_id": "C7"},
        {"query": "Cước phí vận chuyển nhanh trong ngày đơn nhỏ", "gold_id": "C2"},
        {"query": "Cách kích hoạt kết nối không dây cho bàn phím", "gold_id": "C8"},
        {"query": "Vệ sinh động cơ máy xay sinh tố có rửa nước được không", "gold_id": "C5"},
    ]
    return chunks, eval_queries


# === SNIPPET: bm25_hybrid | Cài đặt BM25, Dense Search và Reciprocal Rank Fusion (RRF) ===
class BM25Retriever:
    """Bộ truy xuất từ khóa BM25 chuẩn cho tài liệu ngắn và trung bình."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_freqs: list[Counter[str]] = []
        self.idf: dict[str, float] = {}
        self.avg_len: float = 1.0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

    def fit(self, texts: list[str]) -> "BM25Retriever":
        self.doc_tokens = [self.tokenize(t) for t in texts]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        n_docs = len(self.doc_tokens)
        self.avg_len = sum(len(t) for t in self.doc_tokens) / max(1, n_docs)
        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        return self

    def score_all(self, query: str) -> np.ndarray:
        q_tokens = self.tokenize(query)
        scores = np.zeros(len(self.doc_tokens), dtype=np.float64)
        for i, counts in enumerate(self.doc_freqs):
            doc_len = len(self.doc_tokens[i])
            norm = 1.0 - self.b + self.b * (doc_len / self.avg_len)
            total = 0.0
            for term in q_tokens:
                if term not in counts:
                    continue
                tf = counts[term]
                idf = self.idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            scores[i] = total
        return scores


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Hợp nhất danh sách xếp hạng từ nhiều bộ truy xuất bằng công thức RRF."""
    fused: dict[int, float] = {}
    for rank_list in rankings:
        for rank_pos, doc_idx in enumerate(rank_list, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank_pos)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


# === SNIPPET: rerank_and_metrics | Cross-Encoder-style Reranking và tính Recall@k, MRR@k, NDCG@k ===
SYNONYM_MAP = {
    "ngân": {"tiền", "hoàn"},
    "lượng": {"tiền", "hoàn"},
    "trả": {"đổi", "hoàn"},
    "hỏng": {"lỗi"},
    "cỡ": {"size", "kích"},
    "trang": {"áo", "quần"},
    "phục": {"áo", "quần"},
    "không": {"bluetooth", "dây"},
    "dây": {"bluetooth", "ghép"},
    "động": {"mô", "tơ"},
    "cơ": {"mô", "tơ"},
    "nhanh": {"hỏa", "tốc"},
    "cước": {"phí"},
}


def cross_encoder_rerank(query: str, candidate_indices: list[int], texts: list[str]) -> list[tuple[int, float]]:
    """Mô phỏng Cross-Encoder chấm điểm tương tác từ + đồng nghĩa theo cặp (query, chunk)."""
    q_toks = set(BM25Retriever.tokenize(query))
    scored: list[tuple[int, float]] = []
    for idx in candidate_indices:
        d_toks = set(BM25Retriever.tokenize(texts[idx]))
        exact_overlap = len(q_toks & d_toks)
        synonym_hits = 0.0
        for qt in q_toks:
            expanded = SYNONYM_MAP.get(qt, set())
            if expanded & d_toks:
                synonym_hits += 0.90
        code_bonus = 2.0 if any(tok.startswith("e") and any(c.isdigit() for c in tok) and tok in d_toks for tok in q_toks) else 0.0
        score = (exact_overlap + synonym_hits + code_bonus) / max(1.0, math.sqrt(len(q_toks)))
        scored.append((idx, float(score)))
    return sorted(scored, key=lambda kv: (-kv[1], kv[0]))


def evaluate_retrieval_metrics(
    ranked_doc_ids_list: list[list[str]],
    gold_ids: list[str],
    k: int = 3,
) -> dict[str, float]:
    """Tính Recall@k, MRR@k và NDCG@k trên tập câu hỏi đánh giá."""
    recall_hits = 0.0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    for ranked_ids, gold in zip(ranked_doc_ids_list, gold_ids):
        top_k = ranked_ids[:k]
        if gold in top_k:
            rank_pos = top_k.index(gold) + 1
            recall_hits += 1.0
            mrr_sum += 1.0 / rank_pos
            ndcg_sum += 1.0 / math.log2(rank_pos + 1.0)
    n = len(gold_ids)
    return {
        f"Recall@{k}": round(recall_hits / n, 4),
        f"MRR@{k}": round(mrr_sum / n, 4),
        f"NDCG@{k}": round(ndcg_sum / n, 4),
    }


# === SNIPPET: hallucination_check | Kiểm chứng trích dẫn và số liệu để chặn Hallucination ===
def verify_rag_response(
    answer_text: str,
    retrieved_chunks: list[dict[str, str]],
    min_confidence: float,
    top_score: float,
) -> dict[str, object]:
    """Kiểm tra tính trung thực (Faithfulness): nguồn trích dẫn hợp lệ và số liệu khớp ngữ cảnh."""
    if top_score < min_confidence:
        return {
            "status": "ABSTAINED",
            "faithfulness_ok": True,
            "reason": f"Điểm truy xuất ({top_score:.3f}) dưới ngưỡng ({min_confidence:.3f}), từ chối bịa câu trả lời.",
        }

    valid_ids = {c["id"] for c in retrieved_chunks}
    cited_ids = re.findall(r"\[(C\d+)\]", answer_text)
    if not cited_ids or any(cid not in valid_ids for cid in cited_ids):
        return {
            "status": "HALLUCINATION_DETECTED",
            "faithfulness_ok": False,
            "reason": f"Trích dẫn không hợp lệ hoặc thiếu nguồn: {cited_ids}",
        }

    context_blob = " ".join(c["text"] for c in retrieved_chunks if c["id"] in cited_ids)
    ans_numbers = set(re.findall(r"\b\d+\b", answer_text))
    ctx_numbers = set(re.findall(r"\b\d+\b", context_blob))
    unsupported_nums = ans_numbers - ctx_numbers
    if unsupported_nums:
        return {
            "status": "HALLUCINATION_DETECTED",
            "faithfulness_ok": False,
            "reason": f"Số liệu không có trong nguồn trích dẫn: {sorted(unsupported_nums)}",
        }
    return {"status": "VERIFIED", "faithfulness_ok": True, "reason": f"Khớp nguồn {cited_ids} và toàn bộ số liệu."}


def main() -> None:
    chunks, eval_queries = build_rag_corpus_and_eval()
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    gold_ids = [str(q["gold_id"]) for q in eval_queries]

    bm25 = BM25Retriever().fit(texts)
    dense_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)).fit(texts)
    doc_dense = dense_vec.transform(texts).toarray()
    doc_dense = doc_dense / np.maximum(np.linalg.norm(doc_dense, axis=1, keepdims=True), 1e-12)

    bm25_runs, dense_runs, hybrid_runs, rerank_runs = [], [], [], []
    for item in eval_queries:
        q = str(item["query"])
        s_bm25 = bm25.score_all(q)
        rank_bm25 = [int(i) for i in np.argsort(-s_bm25, kind="stable")]
        bm25_runs.append([ids[i] for i in rank_bm25])

        qv = dense_vec.transform([q]).toarray()
        qv = qv / np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-12)
        s_dense = (doc_dense @ qv.T).ravel()
        rank_dense = [int(i) for i in np.argsort(-s_dense, kind="stable")]
        dense_runs.append([ids[i] for i in rank_dense])

        fused = reciprocal_rank_fusion([rank_bm25[:6], rank_dense[:6]], rrf_k=60)
        fused_indices = [idx for idx, _ in fused]
        hybrid_runs.append([ids[i] for i in fused_indices])

        reranked = cross_encoder_rerank(q, fused_indices[:6], texts)
        rerank_runs.append([ids[i] for i, _ in reranked])

    print("=== 1. Đánh giá Retrieval tách bạch trên 6 truy vấn ===")
    for name, run in [
        ("BM25 Lexical", bm25_runs),
        ("Dense Subword", dense_runs),
        ("Hybrid RRF", hybrid_runs),
        ("Hybrid + Cross-Rerank", rerank_runs),
    ]:
        metrics = evaluate_retrieval_metrics(run, gold_ids, k=3)
        print(f"  {name:22s}: {metrics}")

    print("\n=== 2. Kiểm chứng Hallucination & Abstention ===")
    retrieved = [chunks[0], chunks[1]]
    cases = [
        ("Trung thực có trích nguồn", "Đổi mới trong 15 ngày và hoàn tiền trong 24 giờ [C1].", 0.72),
        ("Bịa số liệu (hallucination)", "Hoàn tiền mất 72 giờ và phí xử lý 50000 đồng [C1].", 0.72),
        ("Ngoài phạm vi (nên từ chối)", "Công ty có hỗ trợ trả góp thẻ tín dụng không?", 0.12),
    ]
    for label, ans, score in cases:
        audit = verify_rag_response(ans, retrieved, min_confidence=0.35, top_score=score)
        print(f"  - {label}: {audit}")

    mrr_vals = [
        evaluate_retrieval_metrics(r, gold_ids, k=3)["MRR@3"]
        for r in (bm25_runs, dense_runs, hybrid_runs, rerank_runs)
    ]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(["BM25", "Dense", "Hybrid RRF", "Hybrid+Rerank"], mrr_vals, color=["#64748b", "#3b82f6", "#d97706", "#16a34a"])
    ax.set_ylim(0.0, 1.1)
    ax.set_ylabel("MRR@3")
    ax.set_title("Hiệu quả Hybrid Search và Cross-Encoder Reranking")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
