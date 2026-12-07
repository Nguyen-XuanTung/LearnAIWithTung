"""NLP-11: Sentence Transformers và tìm kiếm ngữ nghĩa (Bi-Encoder Mean Pooling + InfoNCE)."""

from __future__ import annotations

import os
import unicodedata

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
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


# === SNIPPET: mean_pool_infonce | Masked Mean Pooling, chuẩn hóa L2 và InfoNCE Contrastive Loss ===
def masked_mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Trung bình có mặt nạ theo trục T (bỏ qua vị trí [PAD] có attention_mask=0)."""
    mask_exp = attention_mask.unsqueeze(-1).type_as(token_embeddings)
    summed = torch.sum(token_embeddings * mask_exp, dim=1)
    counts = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
    return summed / counts


def infonce_loss(query_embeds: torch.Tensor, doc_embeds: torch.Tensor, temperature: float = 0.15) -> torch.Tensor:
    """Tối ưu kéo cặp (q_i, d_i+) lại gần và đẩy các tài liệu âm trong batch ra xa."""
    q_norm = F.normalize(query_embeds, p=2, dim=-1)
    d_norm = F.normalize(doc_embeds, p=2, dim=-1)
    logits = (q_norm @ d_norm.t()) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def compute_retrieval_metrics(sim_matrix: np.ndarray, gold_indices: list[int], ks: tuple[int, ...] = (1, 3)) -> dict[str, float]:
    """Tính Recall@k và MRR@k trên ma trận Cosine (n_queries, n_docs)."""
    n_q = sim_matrix.shape[0]
    ranked = np.argsort(-sim_matrix, axis=1)
    out = {f"R@{k}": 0.0 for k in ks}
    mrr = 0.0
    for i, g in enumerate(gold_indices):
        pos = int(np.where(ranked[i] == g)[0][0]) + 1
        mrr += 1.0 / pos
        for k in ks:
            if pos <= k:
                out[f"R@{k}"] += 1.0
    res = {k: round(v / n_q, 4) for k, v in out.items()}
    res["MRR"] = round(mrr / n_q, 4)
    return res


# === SNIPPET: bi_encoder_faq | Bi-Encoder PyTorch tìm kiếm ngữ nghĩa trên FAQ tiếng Việt ===
class SentenceBiEncoder(nn.Module):
    """Bi-Encoder nhẹ mô phỏng SentenceTransformer: Embedding -> BiGRU -> Masked Mean Pool -> L2 Norm."""

    def __init__(self, vocab_size: int, emb_dim: int = 32, out_dim: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.proj = nn.Linear(emb_dim, out_dim)

    def encode_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.proj(self.emb(input_ids)))
        pooled = masked_mean_pool(x, attention_mask)
        return F.normalize(pooled, p=2, dim=-1)


def build_faq_benchmark() -> tuple[list[str], list[tuple[str, int]], list[tuple[str, int]]]:
    records = [
        ("quên mật khẩu cổng thông tin cần xác thực email để cấp lại",
         ["mất password đăng nhập phải khôi phục thế nào", "không nhớ mã truy cập tài khoản thì lấy lại ở đâu"],
         ["kẹt ngoài tài khoản do mất password"]),
        ("thời hạn nộp học phí học kỳ mới qua chuyển khoản ngân hàng trước tuần ba",
         ["hạn cuối đóng tiền học kỳ này là lúc nào", "thanh toán lệ phí đào tạo qua app ngân hàng"],
         ["trễ ngày đóng tiền học có bị khóa lớp không"]),
        ("thủ tục bảo lưu kết quả học tập yêu cầu đơn xin nghỉ có xác nhận cố vấn",
         ["muốn tạm dừng học một năm giữ điểm đã thi", "xin tạm hoãn tiến độ đào tạo cần chữ ký thầy"],
         ["làm hồ sơ tạm nghỉ một năm vẫn giữ điểm cũ"]),
        ("đăng ký tín chỉ môn tự chọn mở trên trang web vào tối thứ năm",
         ["mấy giờ cổng chọn học phần bắt đầu mở", "lịch ghi danh lớp tự chọn diễn ra tối nào"],
         ["tối nay vào ghi danh giữ chỗ lớp học phần được chưa"]),
        ("nhận bảng điểm chính thức có dấu đỏ tại phòng đào tạo tầng hai",
         ["lấy bản in tổng kết điểm có mộc đỏ ở đâu", "xin phiếu chứng nhận điểm bản cứng"],
         ["cần in giấy tổng kết kết quả có mộc đỏ xin việc"]),
        ("thư viện cho phép mượn tối đa năm giáo trình trong vòng hai tuần",
         ["được cầm bao nhiêu quyển sách tham khảo về nhà", "quá hạn mười bốn ngày chưa trả tài liệu giấy"],
         ["mang tối đa mấy quyển sách tham khảo trong mười bốn ngày"]),
    ]
    docs = [r[0] for r in records]
    train_pairs = [(q, i) for i, (_, tr, _) in enumerate(records) for q in tr]
    test_pairs = [(q, i) for i, (_, _, te) in enumerate(records) for q in te]
    return docs, train_pairs, test_pairs


def tokenize_and_pad(texts: list[str], word2id: dict[str, int], max_len: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    mask = np.zeros((len(texts), max_len), dtype=np.int64)
    for r, text in enumerate(texts):
        toks = unicodedata.normalize("NFC", text.lower()).split()[:max_len]
        for c, tok in enumerate(toks):
            ids[r, c] = word2id.get(tok, 1)
            mask[r, c] = 1
    return torch.from_numpy(ids), torch.from_numpy(mask)


def main() -> None:
    set_seed(SEED)
    print("=== 1. Kiểm chứng Masked Mean Pooling trên batch có [PAD] ===")
    tok_emb = torch.tensor([[[1.0, 0.0], [1.0, 2.0], [9.0, -9.0], [9.0, -9.0]]])
    attn_mask = torch.tensor([[1, 1, 0, 0]])
    print("Unmasked mean (SAI):", tok_emb.mean(dim=1).squeeze(0).tolist())
    print("Masked mean (ĐÚNG) :", masked_mean_pool(tok_emb, attn_mask).squeeze(0).tolist())

    docs, train_pairs, test_pairs = build_faq_benchmark()
    word2id = {"[PAD]": 0, "[UNK]": 1}
    for s in docs + [q for q, _ in train_pairs]:
        for w in unicodedata.normalize("NFC", s.lower()).split():
            if w not in word2id:
                word2id[w] = len(word2id)

    doc_ids, doc_mask = tokenize_and_pad(docs, word2id)
    tr_q_ids, tr_q_mask = tokenize_and_pad([q for q, _ in train_pairs], word2id)
    tr_d_ids, tr_d_mask = tokenize_and_pad([docs[idx] for _, idx in train_pairs], word2id)
    te_q_ids, te_q_mask = tokenize_and_pad([q for q, _ in test_pairs], word2id)
    gold_test = [idx for _, idx in test_pairs]

    # 1) TF-IDF Baseline
    tv = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    tf_docs = tv.fit_transform(docs)
    tf_queries = tv.transform([q for q, _ in test_pairs])
    m_tfidf = compute_retrieval_metrics(cosine_similarity(tf_queries, tf_docs), gold_test)

    # 2) Frozen (chưa fine-tune) Bi-Encoder
    model = SentenceBiEncoder(len(word2id), emb_dim=32, out_dim=24)
    model.eval()
    with torch.no_grad():
        sim_frozen = (model.encode_batch(te_q_ids, te_q_mask) @ model.encode_batch(doc_ids, doc_mask).t()).numpy()
    m_frozen = compute_retrieval_metrics(sim_frozen, gold_test)

    # 3) Contrastive InfoNCE Fine-tuning Bi-Encoder
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-2)
    for _ in range(60):
        model.train()
        opt.zero_grad()
        q_emb = model.encode_batch(tr_q_ids, tr_q_mask)
        d_emb = model.encode_batch(tr_d_ids, tr_d_mask)
        loss = infonce_loss(q_emb, d_emb, temperature=0.15)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        q_emb_te = model.encode_batch(te_q_ids, te_q_mask)
        d_emb_all = model.encode_batch(doc_ids, doc_mask)
        sim_tuned = (q_emb_te @ d_emb_all.t()).numpy()
    m_tuned = compute_retrieval_metrics(sim_tuned, gold_test)

    print("\n=== 2. So sánh hiệu quả truy xuất FAQ tiếng Việt (Test đồng nghĩa) ===")
    print(f"  TF-IDF Lexical      : {m_tfidf}")
    print(f"  Bi-Encoder Frozen   : {m_frozen}")
    print(f"  Bi-Encoder InfoNCE  : {m_tuned}")

    # Ví dụ top-1 truy vấn đồng nghĩa: "trễ ngày đóng tiền học có bị khóa lớp không"
    q_idx = 1
    top1_id = int(np.argmax(sim_tuned[q_idx]))
    print(f"\nTruy vấn: '{test_pairs[q_idx][0]}'")
    print(f"  -> Top-1 Bi-Encoder (score={sim_tuned[q_idx, top1_id]:.4f}): '{docs[top1_id]}'")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(["TF-IDF", "Frozen Bi-Enc", "InfoNCE Bi-Enc"], [m_tfidf["MRR"], m_frozen["MRR"], m_tuned["MRR"]], color=["#64748b", "#f59e0b", "#16a34a"])
    ax.set_ylim(0.0, 1.1)
    ax.set_ylabel("MRR")
    ax.set_title("Chất lượng tìm kiếm ngữ nghĩa FAQ tiếng Việt")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
