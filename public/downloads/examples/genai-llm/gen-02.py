"""GEN-02: Embeddings, Document Chunking và Vector Search (mô phỏng FAISS IndexFlatIP)."""

from __future__ import annotations

import os
import re
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

SEED = 42


def get_knowledge_documents() -> list[dict[str, str]]:
    """Tạo kho tài liệu chính sách và hướng dẫn kỹ thuật tiếng Việt gồm nhiều đoạn dài."""
    return [
        {
            "doc_id": "POL-01",
            "category": "policy",
            "text": (
                "Chính sách đổi trả sản phẩm điện tử áp dụng trong vòng 15 ngày kể từ khi nhận hàng. "
                "Khách hàng cần giữ nguyên hộp đựng, tem bảo hành và phụ kiện đi kèm. "
                "Nếu lỗi xuất phát từ nhà sản xuất như pin tụt nhanh hoặc liệt nút nguồn, cửa hàng miễn phí 100% cước vận chuyển hai chiều. "
                "Thời gian hoàn tiền về ví điện tử là 24 giờ sau khi kho kiểm tra thiết bị."
            ),
        },
        {
            "doc_id": "POL-02",
            "category": "delivery",
            "text": (
                "Giao hàng tiêu chuẩn nội thành hoàn tất trong 24 đến 48 giờ làm việc. "
                "Với đơn hàng ngoại tỉnh, thời gian vận chuyển dao động từ 3 đến 5 ngày tùy khu vực. "
                "Trường hợp bưu kiện bị móp méo hoặc thiếu phụ kiện khi đồng kiểm, khách hàng có quyền từ chối nhận ngay với bưu tá. "
                "Phí giao hàng hỏa tốc trong ngày là 35000 đồng cho đơn dưới 500000 đồng."
            ),
        },
        {
            "doc_id": "TECH-01",
            "category": "electronics",
            "text": (
                "Bàn phím cơ Bluetooth hỗ trợ kết nối đồng thời tối đa 3 thiết bị qua tổ hợp phím Fn và 1, 2, 3. "
                "Dung lượng pin 4000 mAh cho phép gõ liên tục 120 giờ khi tắt đèn nền RGB. "
                "Khi pin yếu dưới 10 phần trăm, đèn báo cạnh phím CapsLock sẽ nhấp nháy màu đỏ. "
                "Người dùng chỉ nên sạc bằng cáp USB-C 5V-1A đi kèm hộp để bảo vệ mạch nguồn."
            ),
        },
        {
            "doc_id": "TECH-02",
            "category": "home",
            "text": (
                "Nồi chiên không dầu dung tích 6 lít sử dụng công nghệ luân chuyển khí nóng 360 độ ở dải nhiệt 80 đến 200 độ C. "
                "Trước khi sử dụng lần đầu, cần rửa khay chống dính bằng nước ấm và chạy không tải 10 phút để khử mùi nhựa mới. "
                "Không đổ trực tiếp dầu ăn vào đáy nồi vì dễ gây khói và hỏng cảm biến nhiệt."
            ),
        },
    ]


# === SNIPPET: chunking | So sánh cắt đoạn cố định và Recursive Overlap Chunking theo câu ===
def fixed_size_chunking(text: str, chunk_size: int = 160) -> list[str]:
    """Cắt cứng theo số ký tự cố định, không overlap (dễ cắt đứt giữa câu/từ)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size phải > 0.")
    clean = re.sub(r"\s+", " ", text).strip()
    return [clean[i : i + chunk_size].strip() for i in range(0, len(clean), chunk_size) if clean[i : i + chunk_size].strip()]


def recursive_sentence_chunking(
    text: str,
    chunk_size: int = 180,
    chunk_overlap: int = 45,
) -> list[str]:
    """Tách theo ranh giới câu trước, sau đó ghép dần kèm overlap bảo toàn ngữ cảnh."""
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Tham số chunk_size > chunk_overlap >= 0 không hợp lệ.")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip()) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                # Kéo về ranh giới khoảng trắng để không cắt đứt giữa từ
                if tail and " " in tail:
                    tail = tail.split(" ", 1)[1]
                current = f"{tail} {sent}".strip() if tail else sent
            else:
                # Câu đơn lẻ vượt chunk_size -> chia nhỏ an toàn có overlap
                step = chunk_size - chunk_overlap
                for i in range(0, len(sent), step):
                    chunks.append(sent[i : i + chunk_size].strip())
                current = ""
    if current:
        chunks.append(current)
    return chunks


# === SNIPPET: faiss_sim | Chuẩn hóa L2 và chỉ mục Vector mô phỏng FAISS IndexFlatIP / IndexFlatL2 ===
class DenseTextEncoder:
    """Bộ mã hóa lai chữ-subword (3-gram ký tự + từ) xuất vector dày chuẩn hóa L2."""

    def __init__(self) -> None:
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))

    def fit(self, texts: list[str]) -> "DenseTextEncoder":
        self.word_vec.fit(texts)
        self.char_vec.fit(texts)
        return self

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        w = self.word_vec.transform(texts).toarray()
        c = self.char_vec.transform(texts).toarray()
        emb = np.hstack([w * 0.7, c * 0.3]).astype(np.float32)
        if normalize:
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = np.divide(emb, norms, out=np.zeros_like(emb), where=norms > 0.0)
        return emb


class VectorIndexFlatIP:
    """Mô phỏng hành vi faiss.IndexFlatIP bằng NumPy / NearestNeighbors chạy offline."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vectors: np.ndarray | None = None
        self.metadata: list[dict[str, str]] = []
        self.nn_index: NearestNeighbors | None = None

    def add(self, embeddings: np.ndarray, metadata: list[dict[str, str]]) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim or len(metadata) != arr.shape[0]:
            raise ValueError("Kích thước embeddings hoặc metadata không khớp chỉ mục.")
        self.vectors = arr if self.vectors is None else np.vstack([self.vectors, arr])
        self.metadata.extend(metadata)
        self.nn_index = NearestNeighbors(metric="cosine", algorithm="brute").fit(self.vectors)

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 3,
        category_filter: str | None = None,
    ) -> list[dict[str, object]]:
        """Tìm kiếm Top-k theo Inner Product (= Cosine khi vector đã chuẩn hóa L2).

        Áp dụng pre-filter khi có category_filter để tránh post-filter làm rỗng kết quả.
        """
        if self.vectors is None or self.nn_index is None:
            raise RuntimeError("Chỉ mục đang rỗng, cần gọi add() trước.")
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        scores = (self.vectors @ q.T).ravel()
        valid_indices = [
            idx for idx, meta in enumerate(self.metadata)
            if category_filter is None or meta.get("category") == category_filter
        ]
        ranked = sorted(valid_indices, key=lambda i: (-float(scores[i]), i))[:top_k]
        return [
            {
                "rank": r,
                "score": round(float(scores[idx]), 4),
                "doc_id": self.metadata[idx]["doc_id"],
                "category": self.metadata[idx]["category"],
                "text": self.metadata[idx]["text"],
            }
            for r, idx in enumerate(ranked, start=1)
        ]


def main() -> None:
    docs = get_knowledge_documents()
    print("=== 1. So sánh Fixed Chunking vs Recursive Sentence Overlap Chunking ===")
    fixed_chunks, rec_chunks = [], []
    broken_fixed, broken_rec = 0, 0
    for d in docs:
        f_list = fixed_size_chunking(d["text"], chunk_size=150)
        r_list = recursive_sentence_chunking(d["text"], chunk_size=180, chunk_overlap=45)
        for ch in f_list:
            if ch and ch[-1] not in ".!?":
                broken_fixed += 1
            fixed_chunks.append({"doc_id": d["doc_id"], "category": d["category"], "text": ch})
        for ch in r_list:
            if ch and ch[-1] not in ".!?":
                broken_rec += 1
            rec_chunks.append({"doc_id": d["doc_id"], "category": d["category"], "text": ch})

    print(f"Fixed (size=150, overlap=0): {len(fixed_chunks)} chunks | Số chunk bị cắt ngang câu: {broken_fixed}")
    print(f"Recursive Overlap (size=180, overlap=45): {len(rec_chunks)} chunks | Số chunk cắt ngang câu: {broken_rec}")

    # Kiểm chứng đồng nhất thức hình học ||u - v||_2^2 == 2 * (1 - u^T v) trên vector chuẩn hóa L2
    encoder = DenseTextEncoder().fit([c["text"] for c in rec_chunks])
    doc_emb = encoder.encode([c["text"] for c in rec_chunks], normalize=True)

    index = VectorIndexFlatIP(dim=doc_emb.shape[1])
    index.add(doc_emb, rec_chunks)

    queries = [
        ("Hoàn tiền mất bao lâu sau khi gửi trả sản phẩm lỗi?", "POL-01", None),
        ("Cước giao hỏa tốc cho đơn 300 nghìn đồng là bao nhiêu?", "POL-02", "delivery"),
        ("Đèn đỏ nhấp nháy cạnh CapsLock nghĩa là gì?", "TECH-01", "electronics"),
        ("Cách xử lý mùi nhựa khi mới mua nồi chiên không dầu?", "TECH-02", "home"),
    ]

    print("\n=== 2. Kiểm chứng FAISS IndexFlatIP Simulator & Metadata Pre-filter ===")
    t0 = time.perf_counter()
    hits_top1 = 0
    for q_text, expected_doc, cat in queries:
        q_vec = encoder.encode([q_text], normalize=True)
        res = index.search(q_vec, top_k=2, category_filter=cat)
        top1 = res[0]
        if top1["doc_id"] == expected_doc:
            hits_top1 += 1
        print(f"Query: '{q_text}' (filter={cat})")
        print(f"  -> Top-1 [{top1['doc_id']}, score={top1['score']}]: {top1['text']}")

    # Kiểm chứng chuẩn L2 và khoảng cách IndexFlatL2 vs IndexFlatIP
    u = doc_emb[0]
    v = doc_emb[1]
    ip_uv = float(np.dot(u, v))
    l2_sq_uv = float(np.sum((u - v) ** 2))
    print(
        f"\nRecall@1 trên 4 truy vấn: {hits_top1}/4 ({hits_top1/4:.2%}) | "
        f"Thời gian truy vấn: {(time.perf_counter() - t0)*1000:.2f} ms"
    )
    print(f"Kiểm chứng toán học chuẩn L2: ||u-v||_2^2 = {l2_sq_uv:.6f} vs 2*(1 - u^T v) = {2.0*(1.0 - ip_uv):.6f}")

    # Trực quan hóa số chunk và tỷ lệ cắt ngang câu
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(["Fixed (overlap=0)", "Recursive Overlap"], [broken_fixed, broken_rec], color=["#dc2626", "#16a34a"])
    ax.set_ylabel("Số chunk bị cắt đứt giữa câu")
    ax.set_title("Tác động của Recursive Overlap Chunking")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
