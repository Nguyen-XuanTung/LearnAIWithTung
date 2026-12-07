"""Lời giải đầy đủ cho bài tập GenAI-03: RAG Evaluation, RRF Reranking và chống Hallucination."""
from __future__ import annotations

import math
import re


def compute_metrics(ranked_lists: list[list[str]], gold_sets: list[set[str]], k: int = 3) -> dict[str, float]:
    recalls, mrrs, ndcgs = [], [], []
    for ranked, gold in zip(ranked_lists, gold_sets):
        topk = ranked[:k]
        recalls.append(1.0 if any(d in gold for d in topk) else 0.0)
        rr = 0.0
        for idx, d in enumerate(topk):
            if d in gold:
                rr = 1.0 / (idx + 1)
                break
        mrrs.append(rr)
        dcg = sum((1.0 if d in gold else 0.0) / math.log2(idx + 2) for idx, d in enumerate(topk))
        ideal_len = min(len(gold), k)
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_len))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    n = len(ranked_lists)
    return {
        f"Recall@{k}": round(sum(recalls) / n, 4),
        f"MRR@{k}": round(sum(mrrs) / n, 4),
        f"NDCG@{k}": round(sum(ndcgs) / n, 4),
    }


def rrf_merge(bm25_ids: list[str], dense_ids: list[str], k0: int = 60, top_k: int = 3) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranked in (bm25_ids, dense_ids):
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k0 + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]


def safe_rag_guard(answer: str, top_score: float, context_map: dict[str, str], min_score: float = 0.35) -> str:
    if top_score < min_score:
        return "ABSTAINED"
    cited = re.findall(r"\[(C\d+)\]", answer)
    if not cited or any(cid not in context_map for cid in cited):
        return "HALLUCINATION_DETECTED"
    cited_text = " ".join(context_map[cid] for cid in cited)
    ctx_nums = set(re.findall(r"\d+", cited_text))
    ans_nums = set(re.findall(r"\d+", re.sub(r"\[C\d+\]", "", answer)))
    if not ans_nums.issubset(ctx_nums):
        return "HALLUCINATION_DETECTED"
    return "VERIFIED"


def rerank_candidates(query: str, candidates: list[tuple[str, str, float]], top_k: int = 3) -> list[tuple[str, float]]:
    q_toks = re.findall(r"\w+", query.lower())
    q_set = set(q_toks)
    q_bigrams = set(zip(q_toks, q_toks[1:]))
    scored = []
    for doc_id, text, base_score in candidates:
        d_toks = re.findall(r"\w+", text.lower())
        d_set = set(d_toks)
        d_bigrams = set(zip(d_toks, d_toks[1:]))
        uni = len(q_set & d_set) / max(len(q_set), 1)
        bi = len(q_bigrams & d_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0
        final = 0.25 * base_score + 0.40 * uni + 0.35 * bi
        scored.append((doc_id, round(final, 4)))
    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


def main() -> None:
    metrics = compute_metrics([["C2", "C1", "C3"], ["C4", "C2", "C1"]], [{"C1"}, {"C2", "C4"}], k=3)
    print("Ex1 metrics=", metrics)

    rrf = rrf_merge(["D2", "D1", "D3"], ["D1", "D4", "D2"], k0=60, top_k=3)
    assert rrf[0][0] == "D1"
    print("Ex2 rrf top3=", rrf)

    ctx = {"C1": "Hoan tien ve vi dien tu trong 24 gio."}
    assert safe_rag_guard("Hoan tien trong 24 gio [C1].", 0.72, ctx) == "VERIFIED"
    assert safe_rag_guard("Hoan tien trong 72 gio [C1].", 0.72, ctx) == "HALLUCINATION_DETECTED"
    assert safe_rag_guard("Hoan tien [C99].", 0.72, ctx) == "HALLUCINATION_DETECTED"
    assert safe_rag_guard("Khong ro", 0.14, ctx) == "ABSTAINED"
    print("Ex3 & Ex4 guards verified: VERIFIED / HALLUCINATION_DETECTED / ABSTAINED")

    cands = [
        ("C1", "giao hang tieu chuan mat 3 ngay", 0.60),
        ("C2", "hoa don dien tu gui qua email", 0.55),
        ("C3", "phi giao hang hoa toc la 35000 dong", 0.50),
    ]
    reranked = rerank_candidates("phi giao hang hoa toc 35000 dong", cands, top_k=3)
    assert reranked[0][0] == "C3"
    print("Ex5 reranked top3=", reranked)


if __name__ == "__main__":
    main()
