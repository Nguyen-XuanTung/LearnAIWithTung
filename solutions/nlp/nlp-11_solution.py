"""Lời giải đầy đủ cho bài tập NLP-11: Sentence Transformers và tìm kiếm ngữ nghĩa."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer


def masked_mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


def infonce_loss(q_vecs: torch.Tensor, p_vecs: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    q = F.normalize(q_vecs, dim=-1)
    p = F.normalize(p_vecs, dim=-1)
    logits = (q @ p.T) / tau
    labels = torch.arange(q.size(0), device=q.device)
    return F.cross_entropy(logits, labels)


class MiniBiEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.proj = nn.Linear(dim, dim)

    def encode(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != 0).float()
        h = torch.tanh(self.proj(self.emb(ids)))
        return F.normalize(masked_mean_pool(h, mask), dim=-1)


FAQ_DOCS = [
    "thời hạn nộp học phí học kỳ mới qua chuyển khoản ngân hàng trước tuần ba",
    "quy trình xin cấp lại thẻ sinh viên bị mất tại phòng công tác chính trị",
    "điều kiện đăng ký xét học bổng khuyến khích học tập loại giỏi xuất sắc",
    "hướng dẫn mượn giáo trình và gia hạn sách online ở thư viện trung tâm",
    "lịch bảo trì cổng thông tin đào tạo vào chủ nhật hàng tuần từ 0 giờ",
    "quy định miễn giảm học phần tiếng anh khi có chứng chỉ ielts quốc tế",
]

TRAIN_PAIRS = [
    ("trễ hạn chuyển tiền học phí thì sao", 0),
    ("đóng tiền học qua ngân hàng khi nào hết hạn", 0),
    ("rớt thẻ sinh viên làm lại ở phòng nào", 1),
    ("mất thẻ từ trường cần thủ tục xin cấp lại", 1),
    ("tiêu chuẩn nhận học bổng giỏi học kỳ", 2),
    ("muốn săn học bổng xuất sắc cần điều kiện gì", 2),
    ("gia hạn mượn sách thư viện trực tuyến", 3),
    ("thuê giáo trình tại thư viện trung tâm", 3),
    ("khi nào hệ thống cổng đào tạo bảo trì", 4),
    ("website trường nâng cấp lúc mấy giờ chủ nhật", 4),
    ("có bằng ielts có được miễn môn anh văn không", 5),
    ("nộp chứng chỉ tiếng anh quốc tế để quy đổi tín chỉ", 5),
]

TEST_QUERIES = [
    ("trễ ngày đóng tiền học có bị khóa lớp không", 0),
    ("làm mất thẻ vào cổng trường xin cấp mới ra sao", 1),
    ("đạt điểm cao có được xét thưởng học bổng không", 2),
    ("quá hạn trả giáo trình muốn gia hạn thêm ngày", 3),
    ("chủ nhật mạng đăng ký môn học có bảo trì không", 4),
    ("đã có bằng ielts muốn miễn thi tiếng anh", 5),
]


def pad_tok(texts: list[str], vocab: dict[str, int], max_len: int = 16) -> torch.Tensor:
    mat = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        for j, w in enumerate(t.lower().split()[:max_len]):
            mat[i, j] = vocab.get(w, 1)
    return torch.from_numpy(mat)


def eval_retrieval(score_mat: np.ndarray, gold_ids: list[int]) -> dict[str, float]:
    r1, r3, mrr = [], [], []
    for row, g in zip(score_mat, gold_ids):
        order = np.argsort(-row).tolist()
        r1.append(1.0 if order[0] == g else 0.0)
        r3.append(1.0 if g in order[:3] else 0.0)
        mrr.append(1.0 / (order.index(g) + 1))
    return {"R@1": round(sum(r1) / len(r1), 4), "R@3": round(sum(r3) / len(r3), 4), "MRR": round(sum(mrr) / len(mrr), 4)}


def main() -> None:
    torch.manual_seed(42)

    h_test = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [9.0, -9.0], [9.0, -9.0]]])
    m_test = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    unmasked = h_test.mean(dim=1)[0].tolist()
    masked = masked_mean_pool(h_test, m_test)[0].tolist()
    assert masked == [1.0, 1.0]
    print(f"Ex1 Unmasked={unmasked} vs Masked={masked}")

    # Bài 2 & 3: InfoNCE Loss chuẩn
    q_b = F.normalize(torch.eye(4), dim=-1)
    p_b = F.normalize(torch.eye(4), dim=-1)
    loss_val = float(infonce_loss(q_b, p_b, tau=0.1).item())
    assert loss_val < 0.05
    print(f"Ex2&3 InfoNCE ideal batch loss={loss_val:.6f}")

    # Bài 4 & 5: So sánh TF-IDF vs Frozen vs InfoNCE với hai giá trị tau
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for s in FAQ_DOCS + [q for q, _ in TRAIN_PAIRS]:
        for w in s.lower().split():
            if w not in vocab:
                vocab[w] = len(vocab)

    tfv = TfidfVectorizer()
    d_tf = tfv.fit_transform(FAQ_DOCS).toarray()
    q_tf = tfv.transform([q for q, _ in TEST_QUERIES]).toarray()
    gold_ids = [g for _, g in TEST_QUERIES]
    print("Ex4 TF-IDF      :", eval_retrieval(q_tf @ d_tf.T, gold_ids))

    d_ids = pad_tok(FAQ_DOCS, vocab)
    q_ids_test = pad_tok([q for q, _ in TEST_QUERIES], vocab)
    q_tr = pad_tok([q for q, _ in TRAIN_PAIRS], vocab)
    p_tr = pad_tok([FAQ_DOCS[g] for _, g in TRAIN_PAIRS], vocab)

    frozen = MiniBiEncoder(len(vocab))
    frozen.eval()
    with torch.no_grad():
        fr_sc = (frozen.encode(q_ids_test) @ frozen.encode(d_ids).T).numpy()
    print("Ex4 Frozen      :", eval_retrieval(fr_sc, gold_ids))

    for tau in (0.5, 0.08):
        torch.manual_seed(42)
        m = MiniBiEncoder(len(vocab))
        opt = torch.optim.AdamW(m.parameters(), lr=0.02)
        for _ in range(70):
            m.train()
            opt.zero_grad()
            loss = infonce_loss(m.encode(q_tr), m.encode(p_tr), tau=tau)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            sc = (m.encode(q_ids_test) @ m.encode(d_ids).T).numpy()
        print(f"Ex5 InfoNCE tau={tau:.2f}:", eval_retrieval(sc, gold_ids))


if __name__ == "__main__":
    main()
