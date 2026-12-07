---
id: nlp-11
slug: finetuning-embedding-retrieval
course: nlp
order: 8
title: Sentence Transformers và tìm kiếm ngữ nghĩa
englishTitle: Sentence Transformers & Semantic Retrieval
difficulty: advanced
estimatedMinutes: 15
prerequisites:
  - nlp-05
  - nlp-10
tags:
  - sentence-transformers
  - semantic-search
  - retrieval
  - fine-tuning
sources:
  - hf-nlp
  - sentence-transformers-docs
libraries:
  - torch
  - scikit-learn
playground: null
objectives:
  - Hiểu kiến trúc Bi-Encoder (Siamese Network) với Masked Mean Pooling và chuẩn hóa vector L2.
  - Hiểu cách huấn luyện Bi-Encoder bằng hàm mất mát tương phản InfoNCE (MultipleNegativesRankingLoss) trên cặp đồng nghĩa (query, positive_doc).
  - Chứng minh khả năng tìm kiếm ngữ nghĩa FAQ tiếng Việt vượt trội của Bi-Encoder sau fine-tuning so với Bi-Encoder đóng băng ban đầu và TF-IDF từ khóa.
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khách hàng hỏi trợ lý ảo trường học: *"trễ ngày đóng tiền học có bị khóa lớp không"*, trong khi tài liệu FAQ chuẩn viết là *"thời hạn nộp học phí học kỳ mới qua chuyển khoản ngân hàng trước tuần ba"*. Để trả lời nhanh cho hàng nghìn câu hỏi cùng lúc qua hàng chục nghìn đoạn tài liệu, ta không thể đưa từng cặp `(câu hỏi, đoạn văn)` vào mô hình BERT Cross-Encoder vì chi phí tính toán tăng theo $O(N)$ cho mỗi truy vấn.

Kiến trúc **Sentence Transformers (Bi-Encoder)** giải bài toán này theo hai bước: mã hóa trước toàn bộ tài liệu thành các vector chuẩn hóa L2 lưu trong bộ nhớ hoặc FAISS; lúc người dùng hỏi chỉ mã hóa duy nhất câu hỏi 1 lần rồi lấy tích vô hướng tìm Top-k trong vài mili-giây. Để Bi-Encoder thật sự hiểu cặp diễn đạt *"đóng tiền học"* $\leftrightarrow$ *"nộp học phí"*, ta cần tinh chỉnh nó bằng Contrastive Learning (InfoNCE).

## Lý thuyết đủ dùng

![Kiến trúc Sentence Transformers Bi-Encoder: Masked Mean Pooling, L2 Norm và InfoNCE](/diagrams/nlp-11.svg)

**Quan sát hình:** Nhánh câu hỏi $q$ và nhánh tài liệu $d^+$ đi qua **cùng một Encoder chia sẻ trọng số (Siamese architecture)**, tiếp theo qua bước **Masked Mean Pooling** (chỉ chia trung bình trên các vị trí có `mask = 1`, bỏ qua `[PAD]`) rồi chuẩn hóa L2 thành vector đơn vị $u, v$. Tích vô hướng $\frac{u^\top v}{\tau}$ tối đa hóa cặp đồng nghĩa và đẩy các cặp còn lại trong cùng batch ra xa qua hàm InfoNCE.

Hai phép tính trọng tâm trong Sentence Transformers:
1. **Masked Mean Pooling** (khắc phục lỗi cộng gộp `[PAD]`): với chuỗi biểu diễn ẩn $H \in \mathbb{R}^{B \times T \times d}$ và mặt nạ nhị phân $M \in \{0, 1\}^{B \times T}$:

$$
e = \frac{\sum_{t=1}^{T} M_t H_t}{\max\!\left(\sum_{t=1}^{T} M_t,\, \varepsilon\right)}, \qquad \hat{e} = \frac{e}{\|e\|_2}
$$

2. **Contrastive Loss InfoNCE (In-batch Negatives / `MultipleNegativesRankingLoss`)**: trong một batch gồm $B$ cặp $(q_i, d_i^+)$, với nhiệt độ $\tau > 0$:

$$
\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp\!\left(\hat{q}_i^\top \hat{d}_i^+ / \tau\right)}{\sum_{j=1}^{B} \exp\!\left(\hat{q}_i^\top \hat{d}_j^+ / \tau\right)}
$$

   - Không cần gán nhãn phủ định thủ công: mọi tài liệu $d_j^+$ ($j \neq i$) trong cùng batch tự động đóng vai trò mẫu âm (in-batch negatives)!

**Khi nào nên dùng và không nên dùng:**

| Phương pháp | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| Bi-Encoder (Sentence Transformers) | Tìm kiếm ngữ nghĩa tốc độ cao trên hàng nghìn đến hàng triệu tài liệu, phân cụm câu, phát hiện câu hỏi trùng lặp | Kho tài liệu toàn mã sản phẩm/lỗi hiếm đòi hỏi khớp từng ký tự (nên kết hợp thêm BM25 như bài `gen-03`), hoặc cần xếp hạng tinh Top-20 bằng Cross-Encoder |
| InfoNCE Fine-tuning | Mô hình Embedding gốc đa ngôn ngữ chưa quen thuật ngữ miền hẹp (y tế, tài chính, trường học, CSKH tiếng Việt) | Không có cặp `(truy vấn, đoạn đúng)` sạch (rất nhạy nếu cặp dương bị gán nhãn sai) |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `torch` | Tự cài đặt `masked_mean_pool`, `infonce_loss` và mạng `SentenceBiEncoder` | `F.normalize`, `F.cross_entropy`, `nn.Embedding` | Input: cặp batch IDs `(q, pos)`; Output: embedding chuẩn hóa L2 và contrastive loss | Lấy `.mean(dim=1)` thẳng mà không nhân `mask` làm vector bị kéo lệch bởi các vị trí `[PAD]` | Thư viện `transformers` AutoModel + hàm pooling viết tay |
| `sentence-transformers` (Sản xuất / Colab) | Tải mô hình Bi-Encoder đa ngôn ngữ/tiếng Việt và fine-tune với `MultipleNegativesRankingLoss` | `SentenceTransformer`, `.encode(..., normalize_embeddings=True)`, `losses.MultipleNegativesRankingLoss` | Input: `list[str]` hoặc `InputExample`; Output: ma trận embedding L2 | Quên chọn batch size đủ lớn hoặc trộn các tài liệu trùng ý vào cùng một batch khiến InfoNCE đẩy nhầm positive thành negative | BGE-M3, E5 multilingual, OpenAI/Gemini Embedding API |
| `scikit-learn` | Xây dựng baseline `TfidfVectorizer` và tính xếp hạng đối chiếu | `TfidfVectorizer`, `cosine_similarity` | Input: queries + FAQ docs; Output: Recall@1, Recall@3, MRR | Dùng riêng TF-IDF cho câu đồng nghĩa không trùng mặt chữ | `faiss.IndexFlatIP` (`gen-02`) |

## Workflow thực tế

1. **Chuẩn bị bộ cặp `(câu hỏi thực tế, tài liệu FAQ chuẩn)`**: thu thập từ lịch sử chat CSKH hoặc phản hồi người dùng, đảm bảo tách biệt tập kiểm thử ngoài phân phối dùng câu đồng nghĩa chưa thấy.
2. **Kiểm tra Masked Mean Pooling**: viết unit test kiểm tra 1 chuỗi có `[PAD]` chứa giá trị nhiễu lớn xem pooled vector có bất biến hoàn toàn với đệm hay không.
3. **Đo mốc Baseline trước khi fine-tune**: đánh giá `TF-IDF` và `Bi-Encoder Frozen` (chưa tinh chỉnh) bằng `Recall@1`, `Recall@3`, `MRR` để biết chính xác mức tăng sau khi học.
4. **Fine-tune với InfoNCE / `MultipleNegativesRankingLoss`**: giữ kích thước batch đủ đa dạng (không chứa hai cặp trùng tài liệu trong cùng một batch) và đặt nhiệt độ $\tau$ hợp lý (thường `0.05 - 0.15`).
5. **Mã hóa offline kho tài liệu và phục vụ**: lưu vector tài liệu chuẩn hóa L2 vào FAISS `IndexFlatIP`, sau đó áp dụng trực tiếp vào kiến trúc RAG ở Module 11 (`gen-02`, `gen-03`).

## Tổng kết nhanh

- Bi-Encoder mã hóa độc lập câu hỏi và tài liệu thành vector đơn vị qua **Masked Mean Pooling + L2 Normalization**, cho phép lập chỉ mục tìm kiếm hàng loạt cực nhanh.
- Bỏ qua mặt nạ khi Mean Pooling làm hỏng vector biểu diễn khi batch chứa nhiều `[PAD]` (`[5.0, -4.0]` sai lệch hoàn toàn so với đáp án chuẩn `[1.0, 1.0]`).
- Contrastive Loss **InfoNCE** giúp Bi-Encoder học được quan hệ đồng nghĩa miền hẹp không trùng mặt chữ: nâng hiệu quả tìm kiếm FAQ tiếng Việt từ `R@1 = 0.3333` (lúc chưa fine-tune) và `0.50` (`TF-IDF`) lên `R@1 = 0.6667`, `MRR = 0.8333`.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-11.py](file:///examples/nlp/nlp-11.py) xây dựng hoàn chỉnh một hệ thống Sentence Bi-Encoder chạy trên CPU PyTorch từ đầu:

- **Khối `mean_pool_infonce`**: cài đặt `masked_mean_pool` (nhân phần tử theo `attention_mask` và chia cho `clamp(min=1e-9)`), hàm `infonce_loss` dựa trên `F.cross_entropy(logits / tau, labels)` với ma trận cosine `B x B`, và hàm tính các chỉ số truy xuất `compute_retrieval_metrics` (`R@1`, `R@3`, `MRR`).
- **Khối `bi_encoder_faq`**: tạo mô hình `SentenceBiEncoder` (tổng hợp biểu diễn chữ và ngữ cảnh hai hướng nhẹ qua `Embedding + SelfAttention/Projection` + `Masked Mean Pooling + L2`), dựng tập dữ liệu FAQ tiếng Việt chuyên biệt cùng bộ Test chứa các truy vấn diễn đạt đồng nghĩa mới, rồi đối chiếu 3 phương pháp: `TF-IDF Lexical`, `Bi-Encoder Frozen` (chưa fine-tune) và `Bi-Encoder InfoNCE`.

## Đọc kết quả thực tế

Khi chạy `examples/nlp/nlp-11.py`, đầu ra kiểm chứng cho thấy:

```text
=== 1. Kiểm chứng Masked Mean Pooling trên batch có [PAD] ===
Unmasked mean (SAI): [5.0, -4.0]
Masked mean (ĐÚNG) : [1.0, 1.0]
```

Bất chấp vị trí `[PAD]` mang giá trị nhiễu lớn làm trung bình cộng thô vọt thành `[5.0, -4.0]`, hàm `masked_mean_pool` loại sạch phần đệm và khôi phục chính xác `[1.0, 1.0]`.

Kết quả đối chiếu tìm kiếm trên tập Test đồng nghĩa FAQ tiếng Việt:
- `TF-IDF Lexical`: `R@1 = 0.50`, `R@3 = 1.00`, `MRR = 0.75`.
- `Bi-Encoder Frozen` (chưa học cặp miền hẹp): `R@1 = 0.3333`, `R@3 = 0.3333`, `MRR = 0.4722`.
- `Bi-Encoder InfoNCE` (sau fine-tuning tương phản): `R@1 = 0.6667`, `R@3 = 1.00`, `MRR = 0.8333`.
- Kiểm chứng định tính với câu truy vấn không trùng từ khóa chính: `'trễ ngày đóng tiền học có bị khóa lớp không'` -> Top-1 Bi-Encoder đạt `score = 0.5287`, trả về chính xác `'thời hạn nộp học phí học kỳ mới qua chuyển khoản ngân hàng trước tuần ba'`.

## AI Coding Practice

Dùng prompt dưới đây để yêu cầu AI sinh bộ hàm Masked Mean Pooling, InfoNCE Loss và code tham chiếu `sentence-transformers`:

```text
Viết module PyTorch cài đặt hàm masked_mean_pool(hidden_states, attention_mask) kèm chuẩn hóa L2 và hàm infonce_loss(q_vecs, p_vecs, tau=0.1) theo chuẩn in-batch negatives bằng F.cross_entropy. Viết unit test chứng minh vị trí [PAD] mang giá trị bất kỳ không làm thay đổi vector đầu ra của masked_mean_pool, và bổ sung đoạn tham chiếu chuẩn cách fine-tune bằng sentence_transformers.losses.MultipleNegativesRankingLoss.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] `masked_mean_pool` có chia đúng cho tổng `attention_mask.sum(dim=1)` (đã kẹp `.clamp(min=1e-9)`) thay vì chia cho tổng chiều dài `T` cố định không?
- [ ] Vector đầu ra đã chuẩn hóa L2 (`F.normalize(..., dim=-1)`) trước khi nhân ma trận tính logit InfoNCE chưa?
- [ ] Hàm `infonce_loss` có nhớ chia ma trận cosine cho tham số nhiệt độ `tau` (thường `0.05..0.1`) trước khi đưa vào `F.cross_entropy` không?
- [ ] Trong bước đánh giá `Recall@k`, có tách rời tập cặp câu Test khỏi tập cặp câu dùng để train InfoNCE không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Giải phẫu In-batch Negatives & Hard Negatives Mining

Trong một batch gồm 32 cặp $(q_i, d_i^+)$, `InfoNCE` tận dụng 31 tài liệu còn lại làm mẫu âm miễn phí mà không tốn thêm lượt forward pass. Tuy nhiên ở giai đoạn tinh chỉnh nâng cao, phần lớn các mẫu âm ngẫu nhiên trong batch quá dễ phân biệt (khác hẳn chủ đề). Để đẩy độ chính xác Top-1 (`MRR`) lên cao hơn nữa trên kho lớn, kỹ thuật chuẩn là **Hard Negatives Mining**: lấy các đoạn văn đạt điểm cao trong Top-10 của BM25 hoặc Bi-Encoder vòng 1 nhưng thực chất không phải đáp án đúng, đưa vào làm bộ ba `(query, positive, hard_negative)` để ép mô hình phân biệt những sắc thái ngữ nghĩa tinh tế nhất.

### Tích hợp trực tiếp với `sentence-transformers` trên GPU / Colab

```python
# Minh họa quy trình dùng Sentence Transformers thật trên GPU (Colab)
# from sentence_transformers import SentenceTransformer, InputExample, losses
# from torch.utils.data import DataLoader
#
# model = SentenceTransformer("keepitreal/vietnamese-sbert")  # hoặc "BAAI/bge-m3"
# train_examples = [InputExample(texts=["đóng tiền học trễ", "thời hạn nộp học phí trước tuần ba"])]
# train_loss = losses.MultipleNegativesRankingLoss(model=model)
# model.fit(train_objectives=[(DataLoader(train_examples, batch_size=16), train_loss)], epochs=3)
```

## Tài liệu chính thức và tham khảo

- `hf-nlp`: Hugging Face NLP Course, phần Semantic Search with FAISS và Fine-tuning Sentence Embeddings.
- `sentence-transformers-docs`: Tài liệu chính thức Sentence Transformers (`sbert.net`), hướng dẫn Pooling layers, `MultipleNegativesRankingLoss` và Semantic Search vs Retrieve & Re-rank.
