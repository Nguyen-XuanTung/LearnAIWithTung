"""GEN-02: Chia đoạn tài liệu, vector hóa và tìm kiếm vector chính xác (cùng phép tính của FAISS IndexFlatIP).

Không cần mô hình embedding hay thư viện FAISS: vector ở đây là TF-IDF đã chuẩn hóa L2, và chỉ mục là phép
nhân ma trận NumPy. Bốn tài liệu và 12 câu hỏi do bài tự viết; mỗi câu hỏi có một câu trả lời nằm trong tài liệu.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def get_knowledge_documents() -> list[dict[str, str]]:
    """Tạo kho tài liệu chính sách và hướng dẫn kỹ thuật tiếng Việt gồm nhiều đoạn dài."""
    return [
        {
            "doc_id": "POL-01",
            "title": "Chính sách đổi trả",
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
            "title": "Giao hàng",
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
            "title": "Bàn phím cơ Bluetooth",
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
            "title": "Nồi chiên không dầu",
            "category": "home",
            "text": (
                "Nồi chiên không dầu dung tích 6 lít sử dụng công nghệ luân chuyển khí nóng 360 độ ở dải nhiệt 80 đến 200 độ C. "
                "Trước khi sử dụng lần đầu, cần rửa khay chống dính bằng nước ấm và chạy không tải 10 phút để khử mùi nhựa mới. "
                "Không đổ trực tiếp dầu ăn vào đáy nồi vì dễ gây khói và hỏng cảm biến nhiệt."
            ),
        },
    ]


QUESTIONS = [
    ("Hoàn tiền mất bao lâu sau khi gửi trả sản phẩm lỗi?", "POL-01", 3),
    ("Muốn đổi trả cần giữ những gì?", "POL-01", 1),
    ("Đổi trả được trong bao nhiêu ngày?", "POL-01", 0),
    ("Cước giao hỏa tốc cho đơn 300 nghìn đồng là bao nhiêu?", "POL-02", 3),
    ("Gửi hàng ra tỉnh mất mấy ngày?", "POL-02", 1),
    ("Hộp bị móp khi nhận thì làm gì?", "POL-02", 2),
    ("Đèn đỏ nhấp nháy cạnh CapsLock nghĩa là gì?", "TECH-01", 2),
    ("Bàn phím kết nối được mấy máy?", "TECH-01", 0),
    ("Nên sạc bàn phím bằng cáp nào?", "TECH-01", 3),
    ("Cách xử lý mùi nhựa khi mới mua nồi chiên không dầu?", "TECH-02", 1),
    ("Có được đổ dầu vào đáy nồi không?", "TECH-02", 2),
    ("Nồi chiên chỉnh nhiệt được trong khoảng nào?", "TECH-02", 0),
]


# === SNIPPET: chunking | Bốn cách chia đoạn: cả tài liệu, cố định theo ký tự, từng câu, từng câu kèm tên tài liệu ===
def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean(text)) if s.strip()]


def fixed_size_chunking(text: str, chunk_size: int = 150) -> list[str]:
    """Cắt cứng mỗi chunk_size ký tự, không quan tâm câu hay từ."""
    if chunk_size <= 0:
        raise ValueError("chunk_size phải > 0.")
    t = clean(text)
    return [t[i : i + chunk_size] for i in range(0, len(t), chunk_size)]


def chunk_document(doc: dict[str, str], strategy: str) -> list[str]:
    if strategy == "cả tài liệu":
        return [clean(doc["text"])]
    if strategy == "150 ký tự":
        return fixed_size_chunking(doc["text"], 150)
    if strategy == "từng câu":
        return split_sentences(doc["text"])
    if strategy == "câu kèm tên":
        return [f"{doc['title']}. {s}" for s in split_sentences(doc["text"])]
    raise ValueError(strategy)


STRATEGIES = ["cả tài liệu", "150 ký tự", "từng câu", "câu kèm tên"]


# === SNIPPET: vector_index | Vector chuẩn hóa L2 và chỉ mục tìm chính xác theo tích vô hướng ===
class TfidfEncoder:
    """Vector TF-IDF theo từ và cặp từ, chuẩn hóa L2. Đứng thay cho một mô hình embedding."""

    def __init__(self) -> None:
        self.vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")

    def fit(self, texts: list[str]) -> "TfidfEncoder":
        self.vec.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        emb = self.vec.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return np.divide(emb, norms, out=np.zeros_like(emb), where=norms > 0.0)


class VectorIndexFlatIP:
    """Tìm chính xác theo tích vô hướng, cùng phép tính với faiss.IndexFlatIP: so truy vấn với mọi vector."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.metadata: list[dict[str, str]] = []

    def add(self, embeddings: np.ndarray, metadata: list[dict[str, str]]) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim or len(metadata) != arr.shape[0]:
            raise ValueError("Kích thước embeddings hoặc metadata không khớp chỉ mục.")
        self.vectors = np.vstack([self.vectors, arr])
        self.metadata.extend(metadata)

    def search(self, query_vec: np.ndarray, top_k: int = 3, category: str | None = None,
               prefilter: bool = True) -> list[dict[str, object]]:
        """Lọc trước: chỉ xếp hạng các đoạn đúng loại. Lọc sau: lấy top_k chung rồi mới bỏ đoạn sai loại."""
        scores = self.vectors @ np.asarray(query_vec, dtype=np.float32).ravel()
        idx = list(range(len(self.metadata)))
        if category is not None and prefilter:
            idx = [i for i in idx if self.metadata[i]["category"] == category]
        ranked = sorted(idx, key=lambda i: (-float(scores[i]), i))[:top_k]
        if category is not None and not prefilter:
            ranked = [i for i in ranked if self.metadata[i]["category"] == category]
        return [dict(self.metadata[i], score=float(scores[i])) for i in ranked]


def build_index(docs: list[dict[str, str]], strategy: str) -> tuple[TfidfEncoder, VectorIndexFlatIP]:
    chunks = [{"doc_id": d["doc_id"], "category": d["category"], "text": c}
              for d in docs for c in chunk_document(d, strategy)]
    encoder = TfidfEncoder().fit([c["text"] for c in chunks])
    emb = encoder.encode([c["text"] for c in chunks])
    index = VectorIndexFlatIP(emb.shape[1])
    index.add(emb, chunks)
    return encoder, index


def evaluate_strategy(docs: list[dict[str, str]], strategy: str) -> dict[str, object]:
    """Đoạn đứng đầu có chứa trọn câu trả lời không, cho từng câu hỏi."""
    by_id = {d["doc_id"]: d for d in docs}
    encoder, index = build_index(docs, strategy)
    hits, tops = [], []
    for question, doc_id, sent_idx in QUESTIONS:
        top = index.search(encoder.encode([question]), top_k=1)[0]
        answer = split_sentences(by_id[doc_id]["text"])[sent_idx]
        hits.append(answer in top["text"])
        tops.append(top["text"])
    lengths = [len(m["text"]) for m in index.metadata]
    return {"chunks": len(lengths), "avg_len": float(np.mean(lengths)), "hits": hits, "tops": tops}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    docs = get_knowledge_documents()
    print(f"=== 1. {len(docs)} tài liệu, {len(QUESTIONS)} câu hỏi có câu trả lời ===")
    print(f"{'':13}{'đoạn':>5}{'ký tự/đoạn':>12}{'chứa trọn':>11}")
    results = {}
    for strategy in STRATEGIES:
        r = evaluate_strategy(docs, strategy)
        results[strategy] = r
        print(f"{strategy:13}{r['chunks']:>5}{r['avg_len']:>12.0f}{sum(r['hits']):>8}/{len(QUESTIONS)}")

    qi = 3
    print(f"\n=== 2. Hỏi: {QUESTIONS[qi][0]} ===")
    for strategy in ("150 ký tự", "câu kèm tên"):
        print(f"{strategy}: «{results[strategy]['tops'][qi]}»")

    qi = 9
    print(f"\n=== 3. Hỏi: {QUESTIONS[qi][0]} ===")
    for strategy in ("từng câu", "câu kèm tên"):
        print(f"{strategy}: «{results[strategy]['tops'][qi]}»")

    print("\n=== 4. Tích vô hướng và khoảng cách L2 ===")
    u, v = np.array([0.6, 0.8]), np.array([1.0, 0.0])
    print(f"u.v = {u @ v:.2f}, |u - v|^2 = {np.sum((u - v) ** 2):.2f}, 2(1 - u.v) = {2 * (1 - u @ v):.2f}")

    print("\n=== 5. Lọc theo loại trước hay sau ===")
    encoder, index = build_index(docs, "câu kèm tên")
    q = encoder.encode(["Pin bị lỗi thì đổi được không?"])
    top = index.search(q, top_k=1)[0]
    print(f"Không lọc, đầu bảng: {top['doc_id']} ({top['category']})")
    for prefilter in (False, True):
        res = index.search(q, top_k=1, category="electronics", prefilter=prefilter)
        name = "Lọc trước" if prefilter else "Lọc sau"
        print(f"{name}, electronics: {len(res)} kết quả" + (f", {res[0]['doc_id']}" if res else ""))


if __name__ == "__main__":
    main()
