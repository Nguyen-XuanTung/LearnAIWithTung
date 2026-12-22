"""GEN-03: RAG, phần truy xuất và phần kiểm tra câu trả lời.

Không gọi mô hình nào. Đánh giá truy xuất chạy thật trên 8 đoạn và 16 câu hỏi tự viết. Phần sinh câu trả lời
cần mô hình, nên mục 4 dùng các câu trả lời viết sẵn để chạy bộ kiểm tra trích dẫn và số liệu.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_rag_corpus_and_eval() -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    """8 đoạn văn và 16 câu hỏi tự viết, mỗi đoạn hai câu: một câu dùng lại từ của đoạn, một câu nói cách khác."""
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
        {"query": "Sản phẩm lỗi phần cứng có được đổi mới không?", "gold_id": "C1"},
        {"query": "Thời gian nhận lại ngân lượng khi gửi trả đồ hỏng", "gold_id": "C1"},
        {"query": "Phí giao hỏa tốc nội thành đơn dưới 500 nghìn là bao nhiêu?", "gold_id": "C2"},
        {"query": "Cước phí vận chuyển nhanh trong ngày đơn nhỏ", "gold_id": "C2"},
        {"query": "Mã lỗi E402 nghĩa là gì?", "gold_id": "C3"},
        {"query": "Củ sạc báo lỗi điện áp cao thì làm gì?", "gold_id": "C3"},
        {"query": "Giao hàng về tỉnh mất mấy ngày?", "gold_id": "C4"},
        {"query": "Ship ra Đà Nẵng bao lâu thì tới?", "gold_id": "C4"},
        {"query": "Có được ngâm đế máy xay vào nước không?", "gold_id": "C5"},
        {"query": "Vệ sinh động cơ máy xay sinh tố có rửa nước được không", "gold_id": "C5"},
        {"query": "Thành viên hạng Vàng được ưu đãi gì?", "gold_id": "C6"},
        {"query": "Khách thân thiết có được bớt tiền ship không?", "gold_id": "C6"},
        {"query": "Đổi size áo trong bao nhiêu ngày?", "gold_id": "C7"},
        {"query": "Chính sách đổi cỡ trang phục khi mặc chật", "gold_id": "C7"},
        {"query": "Cách ghép nối Bluetooth cho bàn phím cơ?", "gold_id": "C8"},
        {"query": "Cách kích hoạt kết nối không dây cho bàn phím", "gold_id": "C8"},
    ]
    return chunks, eval_queries


OUT_OF_SCOPE = [
    "Công ty có hỗ trợ trả góp thẻ tín dụng không?",
    "Cửa hàng mở cửa mấy giờ?",
    "Có xuất hóa đơn đỏ không?",
    "Laptop có bảo hành pin không?",
]


# === SNIPPET: bm25_hybrid | BM25, vector n-gram ký tự và gộp hạng bằng Reciprocal Rank Fusion ===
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


class CharNgramRetriever:
    """TF-IDF trên n-gram ký tự dài 3 đến 4 trong từng từ, vector chuẩn hóa L2, điểm là cosine."""

    def fit(self, texts: list[str]) -> "CharNgramRetriever":
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)).fit(texts)
        self.docs = self._norm(self.vec.transform(texts).toarray())
        return self

    @staticmethod
    def _norm(a: np.ndarray) -> np.ndarray:
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    def score_all(self, query: str) -> np.ndarray:
        return (self.docs @ self._norm(self.vec.transform([query]).toarray()).T).ravel()


def shared_ranks(scores: np.ndarray) -> np.ndarray:
    """Hạng của từng đoạn, bắt đầu từ 1. Các đoạn bằng điểm nhau cùng hạng, nên thứ tự trong file không quyết định."""
    return 1 + (scores[None, :] > scores[:, None]).sum(axis=1)


def reciprocal_rank_fusion(rank_arrays: list[np.ndarray], rrf_k: int = 60) -> np.ndarray:
    """Điểm RRF của từng đoạn: cộng 1/(rrf_k + hạng) từ mỗi bộ tìm."""
    return sum(1.0 / (rrf_k + r) for r in rank_arrays)


# === SNIPPET: metrics | Hạng của đoạn đúng, Recall@k và MRR ===
def gold_rank(scores: np.ndarray, gold_index: int) -> int:
    """Hạng của đoạn đúng; đoạn khác bằng điểm được tính là đứng trước nó."""
    others = np.delete(scores, gold_index)
    return 1 + int((others >= scores[gold_index]).sum())


def recall_at_k(ranks: list[int], k: int) -> int:
    return sum(r <= k for r in ranks)


def mrr(ranks: list[int]) -> float:
    return float(np.mean([1.0 / r for r in ranks]))


def run_retrievers() -> dict[str, object]:
    chunks, eval_queries = build_rag_corpus_and_eval()
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    bm25 = BM25Retriever().fit(texts)
    char = CharNgramRetriever().fit(texts)
    ranks: dict[str, list[int]] = {"BM25": [], "n-gram ký tự": [], "RRF": []}
    top_in = []
    for item in eval_queries:
        q = str(item["query"])
        gi = ids.index(str(item["gold_id"]))
        s_bm25, s_char = bm25.score_all(q), char.score_all(q)
        s_rrf = reciprocal_rank_fusion([shared_ranks(s_bm25), shared_ranks(s_char)])
        ranks["BM25"].append(gold_rank(s_bm25, gi))
        ranks["n-gram ký tự"].append(gold_rank(s_char, gi))
        ranks["RRF"].append(gold_rank(s_rrf, gi))
        top_in.append(float(s_bm25.max()))
    top_out = [float(bm25.score_all(q).max()) for q in OUT_OF_SCOPE]
    return {"chunks": chunks, "queries": eval_queries, "ranks": ranks, "top_in": top_in, "top_out": top_out}


# === SNIPPET: answer_check | Kiểm tra câu trả lời: trích dẫn có thật, số liệu có trong nguồn ===
def check_answer(answer_text: str, chunks: list[dict[str, str]]) -> str:
    """Trả về 'đạt' hoặc lý do bị chặn. Chỉ so khớp đúng chuỗi số, không hiểu nghĩa."""
    by_id = {c["id"]: c for c in chunks}
    cited = re.findall(r"\[(C\d+)\]", answer_text)
    if not cited:
        return "không trích nguồn"
    missing = [c for c in cited if c not in by_id]
    if missing:
        return f"nguồn không tồn tại {missing}"
    context = " ".join(by_id[c]["text"] for c in cited)
    body = re.sub(r"\[C\d+\]", " ", answer_text)
    unsupported = sorted(set(re.findall(r"\d+", body)) - set(re.findall(r"\d+", context)))
    if unsupported:
        return f"số không có trong nguồn {unsupported}"
    return "đạt"


ANSWERS = [
    ("trung thực", "Lỗi phần cứng trong 15 ngày được đổi mới, hoàn tiền trong 24 giờ [C1]."),
    ("bịa số", "Hoàn tiền mất 72 giờ [C1]."),
    ("nguồn bịa", "Phí hỏa tốc là 35000 đồng [C9]."),
    ("không nguồn", "Phí hỏa tốc là 35000 đồng."),
    ("đổi cách viết số", "Phí hỏa tốc 35000 đồng cho đơn dưới 500 nghìn [C2]."),
]


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    r = run_retrievers()
    ranks = r["ranks"]
    n = len(r["queries"])
    print(f"=== 1. {len(r['chunks'])} đoạn, {n} câu hỏi ===")
    print(f"{'':14}{'R@1':>6}{'R@3':>6}{'R@5':>6}{'MRR':>6}")
    for name, rk in ranks.items():
        print(f"{name:14}{recall_at_k(rk, 1):>3}/{n}{recall_at_k(rk, 3):>3}/{n}{recall_at_k(rk, 5):>3}/{n}{mrr(rk):>6.2f}")
    print("Hạng BM25: " + " ".join(str(x) for x in ranks["BM25"]))
    missed = [r["queries"][i]["query"] for i, x in enumerate(ranks["BM25"]) if x > 1]
    print("BM25 không xếp đầu:")
    for q in missed:
        print(f"  {q}")

    print("\n=== 2. Gộp hạng RRF, k = 60 ===")
    print(f"hạng 1 và 3: {1 / 61 + 1 / 63:.5f}")
    print(f"hạng 2 và 2: {2 / 62:.5f}")

    print("\n=== 3. Điểm BM25 cao nhất: trong và ngoài phạm vi ===")
    top_in, top_out = sorted(r["top_in"]), sorted(r["top_out"])
    print("Trong phạm vi, 5 điểm thấp nhất:")
    print(" ".join(f"{v:.2f}" for v in top_in[:5]))
    print("Ngoài phạm vi:")
    print(" ".join(f"{v:.2f}" for v in top_out))
    thr = max(top_out)
    print(f"Ngưỡng {thr:.2f} chặn hết câu ngoài phạm vi, chặn nhầm {sum(v <= thr for v in top_in)}/{n} câu trong phạm vi")

    print("\n=== 4. Kiểm tra câu trả lời viết sẵn ===")
    for label, ans in ANSWERS:
        print(f"{label}: {check_answer(ans, r['chunks'])}")


if __name__ == "__main__":
    main()
