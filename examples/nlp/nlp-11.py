"""NLP-11: Sentence Transformers và tìm kiếm ngữ nghĩa (bi-encoder, mean pooling có mặt nạ, InfoNCE)."""

from __future__ import annotations

import math
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


# === SNIPPET: mean_pool_infonce | Mean pooling có mặt nạ, InfoNCE và cách chấm truy xuất ===
def masked_mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Trung bình theo trục T, chỉ trên các vị trí có attention_mask = 1 (bỏ [PAD])."""
    mask_exp = attention_mask.unsqueeze(-1).type_as(token_embeddings)
    summed = torch.sum(token_embeddings * mask_exp, dim=1)
    counts = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
    return summed / counts


def infonce_from_cos(cos: torch.Tensor, temperature: float = 0.15, reduction: str = "mean") -> torch.Tensor:
    """cos[i, j] là cosine của câu hỏi i với tài liệu j trong lô; đáp án đúng nằm trên đường chéo."""
    labels = torch.arange(cos.size(0), device=cos.device)
    return F.cross_entropy(cos / temperature, labels, reduction=reduction)


def infonce_loss(query_embeds: torch.Tensor, doc_embeds: torch.Tensor, temperature: float = 0.15) -> torch.Tensor:
    """Kéo cặp (q_i, d_i) lại gần, đẩy các tài liệu khác trong cùng lô ra xa."""
    q_norm = F.normalize(query_embeds, p=2, dim=-1)
    d_norm = F.normalize(doc_embeds, p=2, dim=-1)
    return infonce_from_cos(q_norm @ d_norm.t(), temperature)


def gold_ranks(sim_matrix: np.ndarray, gold_indices: list[int]) -> list[int]:
    """Hạng của tài liệu đúng; tài liệu khác có điểm bằng nó được tính là đứng trước (cách chấm khắt khe)."""
    return [int((sim_matrix[i] >= sim_matrix[i, g]).sum()) for i, g in enumerate(gold_indices)]


def compute_retrieval_metrics(sim_matrix: np.ndarray, gold_indices: list[int]) -> dict[str, float]:
    """Số câu có tài liệu đúng ở hạng 1, trong 3 hạng đầu, và MRR (trung bình 1/hạng)."""
    ranks = gold_ranks(sim_matrix, gold_indices)
    return {
        "R@1": sum(r == 1 for r in ranks),
        "R@3": sum(r <= 3 for r in ranks),
        "MRR": float(np.mean([1.0 / r for r in ranks])),
    }


# === SNIPPET: bi_encoder_faq | Bi-encoder nhỏ học từ đầu trên FAQ của phòng đào tạo ===
class SentenceBiEncoder(nn.Module):
    """Bi-encoder nhỏ: Embedding -> Linear + GELU -> mean pooling có mặt nạ -> chuẩn hóa L2.

    Câu hỏi và tài liệu đi qua cùng một bộ mã hóa. Mô hình học từ đầu nên chỉ biết những từ có trong
    tài liệu và câu hỏi mẫu; Sentence Transformer thật dùng một Transformer đã học sẵn ở chỗ này.
    """

    def __init__(self, vocab_size: int, emb_dim: int = 32, out_dim: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.proj = nn.Linear(emb_dim, out_dim)

    def encode_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.proj(self.emb(input_ids)))
        pooled = masked_mean_pool(x, attention_mask)
        return F.normalize(pooled, p=2, dim=-1)


FAQ = [
    ("mật khẩu", "quên mật khẩu cổng thông tin cần xác thực email để cấp lại",
     ["mất password đăng nhập phải khôi phục thế nào", "không nhớ mã truy cập tài khoản thì lấy lại ở đâu",
      "quên pass vào cổng sinh viên"],
     ["kẹt ngoài tài khoản do mất password", "làm sao lấy lại pass đăng nhập",
      "không nhớ mã đăng nhập cổng sinh viên"]),
    ("học phí", "thời hạn nộp học phí học kỳ mới qua chuyển khoản ngân hàng trước tuần ba",
     ["hạn cuối đóng tiền học kỳ này là lúc nào", "thanh toán lệ phí đào tạo qua app ngân hàng",
      "chuyển khoản tiền học trước ngày nào"],
     ["trễ ngày đóng tiền học có bị khóa lớp không", "đóng lệ phí đào tạo bằng app được không",
      "khi nào hết hạn chuyển tiền học"]),
    ("bảo lưu", "thủ tục bảo lưu kết quả học tập yêu cầu đơn xin nghỉ có xác nhận cố vấn",
     ["muốn tạm dừng học một năm giữ điểm đã thi", "xin tạm hoãn tiến độ đào tạo cần chữ ký thầy",
      "nghỉ học một thời gian có giữ được điểm không"],
     ["làm hồ sơ tạm nghỉ một năm vẫn giữ điểm cũ", "tạm dừng việc học cần chữ ký ai",
      "nghỉ một kỳ thì điểm cũ còn không"]),
    ("đăng ký tín chỉ", "đăng ký tín chỉ môn tự chọn mở trên trang web vào tối thứ năm",
     ["mấy giờ cổng chọn học phần bắt đầu mở", "lịch ghi danh lớp tự chọn diễn ra tối nào",
      "chọn môn học kỳ sau ở trang nào"],
     ["tối nay vào ghi danh giữ chỗ lớp học phần được chưa", "cổng chọn môn mở lúc mấy giờ",
      "ghi danh môn tự chọn ở đâu"]),
    ("bảng điểm", "nhận bảng điểm chính thức có dấu đỏ tại phòng đào tạo tầng hai",
     ["lấy bản in tổng kết điểm có mộc đỏ ở đâu", "xin phiếu chứng nhận điểm bản cứng",
      "cần giấy xác nhận kết quả học tập"],
     ["cần in giấy tổng kết kết quả có mộc đỏ xin việc", "xin bản cứng kết quả học tập ở phòng nào",
      "phiếu điểm có đóng dấu lấy ở đâu"]),
    ("thư viện", "thư viện cho phép mượn tối đa năm giáo trình trong vòng hai tuần",
     ["được cầm bao nhiêu quyển sách tham khảo về nhà", "quá hạn mười bốn ngày chưa trả tài liệu giấy",
      "mượn sách được giữ bao lâu"],
     ["mang tối đa mấy quyển sách tham khảo trong mười bốn ngày", "giữ sách mượn quá hạn có bị phạt không",
      "một lần mượn được mấy quyển"]),
    ("phúc khảo", "phúc khảo bài thi cuối kỳ nộp đơn trong năm ngày sau khi công bố điểm",
     ["điểm thi thấp muốn chấm lại bài", "xin xem lại bài kiểm tra cuối kỳ", "hạn gửi đơn chấm lại là mấy ngày"],
     ["muốn chấm lại bài thi thì làm sao", "thấy điểm cuối kỳ sai muốn xem lại bài",
      "gửi đơn chấm lại trước ngày nào"]),
    ("ký túc xá", "ký túc xá nhận đăng ký phòng ở cho tân sinh viên vào đầu tháng tám",
     ["tân sinh viên muốn ở nội trú đăng ký thế nào", "chỗ ở trong trường cho năm nhất",
      "khi nào mở đăng ký phòng ở"],
     ["năm nhất xin ở nội trú ở đâu", "đăng ký chỗ ở trong trường lúc nào", "sinh viên mới có được ở ký túc không"]),
]


def build_faq_benchmark() -> tuple[list[str], list[tuple[str, int]], list[tuple[str, int]]]:
    """8 tài liệu tự viết, mỗi tài liệu 3 câu hỏi mẫu để học và 3 câu hỏi khác để thử."""
    docs = [r[1] for r in FAQ]
    train_pairs = [(q, i) for i, r in enumerate(FAQ) for q in r[2]]
    test_pairs = [(q, i) for i, r in enumerate(FAQ) for q in r[3]]
    return docs, train_pairs, test_pairs


def words(text: str) -> list[str]:
    return unicodedata.normalize("NFC", text.lower()).split()


def tokenize_and_pad(texts: list[str], word2id: dict[str, int], max_len: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    mask = np.zeros((len(texts), max_len), dtype=np.int64)
    for r, text in enumerate(texts):
        for c, tok in enumerate(words(text)[:max_len]):
            ids[r, c] = word2id.get(tok, 1)
            mask[r, c] = 1
    return torch.from_numpy(ids), torch.from_numpy(mask)


def build_vocab(texts: list[str]) -> dict[str, int]:
    word2id = {"[PAD]": 0, "[UNK]": 1}
    for text in texts:
        for w in words(text):
            word2id.setdefault(w, len(word2id))
    return word2id


def train_bi_encoder(docs: list[str], train_pairs: list[tuple[str, int]], word2id: dict[str, int],
                     distinct_batches: bool = True, seed: int = SEED, epochs: int = 60) -> tuple[SentenceBiEncoder, list[float]]:
    """Mỗi lượt 3 lô 8 cặp, mỗi lô đủ 8 tài liệu khác nhau; hoặc một lô 24 cặp, mỗi tài liệu lặp 3 lần."""
    if distinct_batches:
        by_doc = [[q for q, i in train_pairs if i == d] for d in range(len(docs))]
        batches = [[(by_doc[d][k], d) for d in range(len(docs))] for k in range(len(by_doc[0]))]
    else:
        batches = [train_pairs]
    set_seed(seed)
    model = SentenceBiEncoder(len(word2id))
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-2)
    history: list[float] = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for batch in batches:
            q_ids, q_mask = tokenize_and_pad([q for q, _ in batch], word2id)
            d_ids, d_mask = tokenize_and_pad([docs[i] for _, i in batch], word2id)
            opt.zero_grad()
            loss = infonce_loss(model.encode_batch(q_ids, q_mask), model.encode_batch(d_ids, d_mask))
            loss.backward()
            opt.step()
            total += float(loss.item())
        history.append(total / len(batches))
    model.eval()
    return model, history


def bi_encoder_scores(model: SentenceBiEncoder, queries: list[str], docs: list[str], word2id: dict[str, int]) -> np.ndarray:
    """Mã hóa tài liệu một lần, câu hỏi một lần, rồi nhân hai ma trận vector đã chuẩn hóa."""
    with torch.no_grad():
        q = model.encode_batch(*tokenize_and_pad(queries, word2id))
        d = model.encode_batch(*tokenize_and_pad(docs, word2id))
    return (q @ d.t()).numpy()


def tfidf_scores(queries: list[str], index_texts: list[str], index_doc: list[int], n_docs: int) -> np.ndarray:
    """TF-IDF trên một chỉ mục; điểm của tài liệu là điểm cao nhất trong các dòng chỉ mục thuộc nó."""
    tv = TfidfVectorizer(tokenizer=words, token_pattern=None, lowercase=False).fit(index_texts)
    sim = cosine_similarity(tv.transform(queries), tv.transform(index_texts))
    out = np.zeros((len(queries), n_docs))
    for j, d in enumerate(index_doc):
        out[:, d] = np.maximum(out[:, d], sim[:, j])
    return out


def run_faq_experiment() -> dict[str, object]:
    docs, train_pairs, test_pairs = build_faq_benchmark()
    queries = [q for q, _ in test_pairs]
    gold = [i for _, i in test_pairs]
    word2id = build_vocab(docs + [q for q, _ in train_pairs])
    n = len(docs)
    scores = {
        "TF-IDF với tài liệu": tfidf_scores(queries, docs, list(range(n)), n),
        "Chưa học": None,
        "Học InfoNCE": None,
        "TF-IDF thêm câu mẫu": tfidf_scores(queries, docs + [q for q, _ in train_pairs],
                                            list(range(n)) + [i for _, i in train_pairs], n),
    }
    set_seed(SEED)
    scores["Chưa học"] = bi_encoder_scores(SentenceBiEncoder(len(word2id)), queries, docs, word2id)
    model, history = train_bi_encoder(docs, train_pairs, word2id)
    scores["Học InfoNCE"] = bi_encoder_scores(model, queries, docs, word2id)
    seeds = [42, 0, 1, 2, 3]
    seed_hits = []
    for sd in seeds:
        m, _ = train_bi_encoder(docs, train_pairs, word2id, seed=sd)
        seed_hits.append(compute_retrieval_metrics(bi_encoder_scores(m, queries, docs, word2id), gold)["R@1"])
    _, dup_history = train_bi_encoder(docs, train_pairs, word2id, distinct_batches=False)
    unseen = sum(w not in word2id for q in queries for w in words(q))
    return {
        "docs": docs, "names": [r[0] for r in FAQ], "queries": queries, "gold": gold, "scores": scores,
        "history": history, "dup_history": dup_history, "seeds": seeds, "seed_hits": seed_hits,
        "unseen": unseen, "n_words": sum(len(words(q)) for q in queries), "n_train": len(train_pairs),
    }


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    set_seed(SEED)
    print("=== 1. Mean pooling trên câu có [PAD] ===")
    tok_emb = torch.tensor([[[1.0, 0.0], [1.0, 2.0], [9.0, -9.0], [9.0, -9.0]]])
    attn_mask = torch.tensor([[1, 1, 0, 0]])
    print("Trung bình cả [PAD]:", tok_emb.mean(dim=1).squeeze(0).tolist())
    print("Chỉ token thật:     ", masked_mean_pool(tok_emb, attn_mask).squeeze(0).tolist())

    print("\n=== 2. InfoNCE trên lô 3 cặp ===")
    cos = torch.tensor([[0.9, 0.3, 0.1], [0.2, 0.8, 0.4], [0.1, 0.5, 0.6]])
    rows = infonce_from_cos(cos, 0.15, reduction="none")
    print("tau 0.15, loss từng hàng: " + " ".join(f"{v:.3f}" for v in rows.tolist()))
    print(f"tau 0.15, trung bình: {rows.mean().item():.3f}")
    print(f"tau 1.0, loss hàng 1: {infonce_from_cos(cos, 1.0, reduction='none')[0].item():.3f}")

    r = run_faq_experiment()
    print(f"\n=== 3. {len(r['docs'])} tài liệu, {r['n_train']} câu hỏi mẫu, {len(r['queries'])} câu thử ===")
    print(f"Từ của câu thử chưa gặp: {r['unseen']}/{r['n_words']}")
    n_q = len(r["queries"])
    print(f"{'':20} {'R@1':>5}  {'R@3':>5}  MRR")
    for name, sim in r["scores"].items():
        m = compute_retrieval_metrics(sim, r["gold"])
        print(f"{name:20} {m['R@1']:>2}/{n_q}  {m['R@3']:>2}/{n_q}  {m['MRR']:.2f}")

    print("\n=== 4. Một câu thử ===")
    qi = 0
    print(f"Hỏi: {r['queries'][qi]}")
    for name, label in (("TF-IDF với tài liệu", "TF-IDF"), ("Học InfoNCE", "InfoNCE")):
        sim = r["scores"][name]
        rank = gold_ranks(sim, r["gold"])[qi]
        top = int(np.argmax(sim[qi]))
        print(f"{label}: hạng {rank}, đứng đầu: {r['names'][top]} {sim[qi, top]:.2f}")

    print("\n=== 5. Đổi seed, mô hình học InfoNCE ===")
    print("R@1: " + ", ".join(f"{h}/{n_q}" for h in r["seed_hits"]))

    print("\n=== 6. Lô có tài liệu trùng ===")
    print(f"Lô 8 tài liệu khác nhau, loss cuối: {r['history'][-1]:.3f}")
    print(f"Lô 24 cặp, mỗi tài liệu 3 lần:     {r['dup_history'][-1]:.3f}")
    print(f"ln 3 = {math.log(3):.3f}")


if __name__ == "__main__":
    main()
