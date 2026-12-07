---
id: nlp-05
slug: word-embeddings
course: nlp
order: 4
title: Embeddings và Semantic Similarity
englishTitle: Word & Sentence Embeddings Similarity
difficulty: intermediate
estimatedMinutes: 13
prerequisites:
  - nlp-02
  - dl-08
tags:
  - embeddings
  - semantic-similarity
  - cosine
sources:
  - slp3
  - hf-nlp
libraries:
  - torch
  - scikit-learn
  - numpy
playground: null
objectives:
  - Hiểu bản chất vector dày đặc (dense embedding) học từ ngữ cảnh Skip-gram Negative Sampling so với vector thưa đếm chữ TF-IDF.
  - Tự huấn luyện lớp torch.nn.Embedding trên ngữ liệu thương mại điện tử và kiểm tra các láng giềng ngữ nghĩa qua Cosine Similarity.
  - So sánh trực tiếp điểm mù từ đồng nghĩa của TF-IDF với khả năng khớp ngữ nghĩa của Dense Mean-Pooling trên câu truy vấn mới.
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khách hàng gõ vào thanh tìm kiếm câu truy vấn *"tụt yếu chậm sạc"*, trong khi tài liệu mô tả lỗi sản phẩm trong hệ thống viết là *"pin sụt nhanh thời_lượng kém mất nguồn"*. Nếu chỉ dùng TF-IDF ở bài `nlp-02`, hai câu gần như không trùng bất kỳ từ vựng nào (`Cosine` gần như bằng 0 hoặc bị kéo nhầm sang câu khác trùng chữ vặt), khiến hệ thống tìm kiếm trả về sai tài liệu.

Bài toán đặt ra là làm sao biến từng từ và từng câu thành các vector dày đặc kích thước nhỏ $d$ (ví dụ 24 đến 768 chiều) sao cho những từ cùng xuất hiện trong ngữ cảnh tương tự (`pin` - `hết`, `đóng_gói` - `cẩn_thận`, `giao` - `vận_chuyển`) nằm gần nhau trong không gian hình học, bất kể khác mặt chữ.

## Lý thuyết đủ dùng

![So sánh không gian thưa TF-IDF vs Dense Word Embedding và Cosine Similarity](/diagrams/nlp-05.svg)

**Quan sát hình:** Ở biểu diễn một-nóng hay TF-IDF, mọi từ khác nhau nằm trên các trục trực giao độc lập nhau. Trái lại, **Word Embedding** chiếu mỗi từ $w$ thành một vector liên tục $e_w \in \mathbb{R}^d$ thông qua bảng tra cứu `nn.Embedding(|V|, d)`, giúp những từ chia sẻ ngữ cảnh hội tụ thành từng cụm ngữ nghĩa rõ rệt.

Cốt lõi của mô hình **Skip-gram with Negative Sampling (SGNS)** trong PyTorch là tối đa hóa tích vô hướng giữa cặp từ tâm $w_c$ và từ ngữ cảnh thật $w_o$, đồng thời đẩy xa $K$ từ nhiễu ngẫu nhiên $w_n$:

$$
\mathcal{L}_{\text{SGNS}} = -\log \sigma(v_{w_o}^\top u_{w_c}) - \sum_{i=1}^{K} \log \sigma(-v_{w_{n,i}}^\top u_{w_c})
$$

Khi suy luận độ tương đồng ngữ nghĩa giữa hai từ hoặc hai câu (lấy trung bình các vector từ hợp lệ - Mean Pooling), ta dùng **Cosine Similarity**:

$$
\text{cos}(a, b) = \frac{a^\top b}{\|a\|_2 \, \|b\|_2} \in [-1, 1]
$$

**Khi nào nên dùng và không nên dùng:**

| Phương pháp | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| Static Word Embedding + Mean Pooling (Word2Vec / SGNS) | Muốn tìm kiếm đồng nghĩa nhanh, học cấu trúc cụm từ miền hẹp trên dữ liệu vừa phải | Cần phân biệt từ đa nghĩa theo ngữ cảnh (như *"đường ăn"* vs *"đường đi"* - lúc đó phải nâng cấp lên Transformer/Sentence-BERT ở bài `nlp-10`, `nlp-11`) |
| TF-IDF Lexical | Cần khớp chính xác mã lỗi, tên riêng, từ khóa hiếm đặc thù | Truy vấn dùng cách diễn đạt đồng nghĩa hoàn toàn khác mặt chữ với tài liệu gốc |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `torch` (`nn.Embedding`) | Lưu ma trận nhúng và huấn luyện Skip-gram Negative Sampling | `nn.Embedding`, `F.logsigmoid`, `F.normalize` | Input: tensor ID từ tâm và ngữ cảnh; Output: loss và bảng embedding | Quên `padding_idx=0` hoặc không loại `<PAD>` khi lấy Mean Pooling của câu | `gensim.models.Word2Vec`, FastText |
| `scikit-learn` | Dựng đối trọng `TfidfVectorizer` và `cosine_similarity` | `TfidfVectorizer`, `cosine_similarity` | Input: danh sách văn bản; Output: ma trận tương đồng | Dùng thẳng TF-IDF cho câu đồng nghĩa không trùng từ dẫn tới sai Top-1 | `scipy.spatial.distance.cdist` |
| `numpy` | Chuẩn hóa L2 và truy vấn Top-k láng giềng nhanh gọn | `np.linalg.norm`, phép nhân `@`, `np.argsort` | Input: ma trận embedding `(V, d)`; Output: danh sách từ gần nhất | Để nguyên chia cho chuẩn bằng 0 nếu một câu test toàn từ OOV | `faiss.IndexFlatIP` (bài `gen-02`) |

## Workflow thực tế

1. **Chuẩn bị câu theo ngữ cảnh cụm**: tách từ ghép có dấu gạch dưới (`thời_lượng`, `đóng_gói`, `vận_chuyển`) để ngữ cảnh liền kề mang trọn ý nghĩa từ ghép.
2. **Xây cặp `(center, context)` với cửa sổ `window_size`**: trượt cửa sổ quanh từng từ tâm để tạo dữ liệu huấn luyện tự giám sát không cần gán nhãn thủ công.
3. **Huấn luyện `SkipGramNS` với Negative Sampling**: dùng `K = 5` mẫu nhiễu mỗi bước, chuẩn hóa `target_emb` bằng L2 sau huấn luyện.
4. **Kiểm tra định tính láng giềng gần nhất**: truy vấn Top-3 từ gần nhất với các từ khóa miền như `'pin'`, `'giao'`, `'đóng_gói'`, `'nhân_viên'` để xác nhận không gian vector có cấu trúc hợp lý.
5. **Đối chiếu với TF-IDF trên truy vấn đồng nghĩa**: kiểm tra cả hai phương pháp trên những câu hỏi ít hoặc không trùng từ khóa bề mặt để định lượng ưu thế ngữ nghĩa.

## Tổng kết nhanh

- Dense Embedding giải quyết điểm mù không trùng mặt chữ của TF-IDF bằng cách gom các từ có cùng ngữ cảnh phân bố lại gần nhau trong không gian vector.
- Skip-gram Negative Sampling huấn luyện cực hiệu quả không cần tính softmax toàn từ điển mà chỉ đối chiếu cặp thật với $K$ từ nhiễu âm.
- Mean Pooling vector từ (kèm chuẩn hóa L2) là cách biểu diễn câu đơn giản trước khi nâng cấp lên Bi-Encoder ngữ cảnh ở bài `nlp-11`.
- Vector tĩnh (Word2Vec/SGNS) gán một vector duy nhất cho mỗi từ, không phân biệt từ đồng âm khác nghĩa; đó là lý do thực tế cần kết hợp thêm Sentence Transformers hoặc Hybrid Search.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-05.py](file:///examples/nlp/nlp-05.py) triển khai trọn vẹn một bộ SGNS Embedding bằng PyTorch từ đầu và đối đầu trực tiếp với TF-IDF:

- **Khối `sgns_embedding`**: `build_vocab` dựng từ điển 60 token từ ngữ liệu phản hồi thương mại điện tử có tách từ ghép tiếng Việt. Lớp `SkipGramNS(nn.Module)` có hai bảng `in_embed` và `out_embed`, tính loss `F.logsigmoid` cho cặp thật và `K=5` mẫu âm ngẫu nhiên, huấn luyện 200 epoch trên CPU rồi lấy `in_embed.weight` đã chuẩn hóa L2 để tra láng giềng.
- **Khối `semantic_vs_tfidf`**: hàm `encode_sentence_dense` tính Mean Pooling có chuẩn hóa L2 các từ trong câu, rồi đối chiếu xếp hạng Top-1 giữa `TfidfVectorizer` và `Dense Embedding` trên 3 truy vấn đồng nghĩa rất ít trùng từ với tài liệu gốc.

## Đọc kết quả thực tế

Kết quả chạy `examples/nlp/nlp-05.py` cho thấy không gian vector học được hội tụ rõ rệt:

```text
=== 1. Huấn luyện PyTorch nn.Embedding (Skip-gram NS) ===
Từ điển: 60 tokens | Loss epoch 1=3.4657 -> epoch 200=0.8759
  Từ gần nhất với 'pin': [('hết', 0.7539), ('thời_lượng', 0.6957), ('kém', 0.6947)]
  Từ gần nhất với 'giao': [('hóa', 0.8932), ('vận_chuyển', 0.7236), ('lề_mề', 0.6923)]
  Từ gần nhất với 'đóng_gói': [('sốc', 0.887), ('cẩn_thận', 0.6825), ('va_đập', 0.6116)]
  Từ gần nhất với 'nhân_viên': [('hỗ_trợ', 0.8449), ('tư_vấn', 0.7599), ('nhiệt_tình', 0.7287)]
```

Khi đối chiếu truy xuất trên 3 câu truy vấn đồng nghĩa ít trùng mặt chữ:
- Truy vấn `'tụt yếu chậm sạc'` (đáp án đúng `doc[0]` về lỗi pin): `TF-IDF` chấm nhầm sang `doc[1]` (`score=0.3878`), trong khi `Dense Embedding` khớp chính xác `doc[0]` với điểm Cosine `0.8019`.
- Truy vấn `'tới muộn trễ hẹn'` (đáp án đúng `doc[1]` về giao hàng): cả hai chọn đúng `doc[1]`, nhưng Dense đạt điểm tách biệt `0.7217`.
- Truy vấn `'an_toàn nguyên chống sốc'` (đáp án đúng `doc[2]` về đóng gói): cả hai chọn đúng `doc[2]`, Dense đạt `0.8208`.
- Tổng hợp: `TF-IDF Top-1 = 2/3 vs Dense Embedding Top-1 = 3/3 | Thời gian: 2.42s`.

## AI Coding Practice

Sử dụng prompt sau để AI sinh mô hình huấn luyện Embedding PyTorch sạch sẽ:

```text
Viết module PyTorch cài đặt Skip-gram with Negative Sampling (nn.Embedding cho từ tâm và từ ngữ cảnh, F.logsigmoid loss, padding_idx=0) trên một danh sách câu tiếng Việt đã tách từ. Sau khi huấn luyện, hãy chuẩn hóa L2 bảng in_embed, viết hàm tìm Top-3 từ láng giềng theo Cosine Similarity và viết hàm Mean-Pooling vector từ để so sánh với TfidfVectorizer trên câu truy vấn đồng nghĩa.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Có phân biệt hai bảng `in_embed` (từ tâm) và `out_embed` (từ ngữ cảnh) khi tính dot product không?
- [ ] Công thức Negative Sampling có truyền dấu âm vào hạng thứ hai (`F.logsigmoid(-neg_dot)`) thay vì cộng nhầm dấu dương không?
- [ ] Khi tính Mean Pooling vector câu từ embedding các từ, có kiểm tra trường hợp câu không có từ nào trong từ điển (tránh chia cho 0 dẫn tới `NaN`) không?
- [ ] Trước khi tính Cosine Similarity bằng phép nhân `@`, ma trận đã được chuẩn hóa L2 ở chiều cuối chưa?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Tại sao Skip-gram dùng hai bảng Embedding (`in_embed` và `out_embed`)

Nếu dùng chung một ma trận $E$ cho cả từ tâm và từ ngữ cảnh, tích vô hướng của một từ với chính nó sẽ là $e_w^\top e_w = \|e_w\|_2^2$ luôn lớn nhất, gây khó khăn khi mô hình không muốn một từ tự dự đoán lại chính mình trong cửa sổ ngữ cảnh. Tách thành hai ma trận $U$ (`in_embed`) và $V$ (`out_embed`) giúp tối ưu hóa tự nhiên hơn theo ngữ cảnh phân bố; sau khi train xong có thể dùng $U$ hoặc trung bình $U + V$.

### Giới hạn cố hữu của Embedding tĩnh và hướng tiếp theo

Trong `nlp-05.py`, mỗi từ chỉ có đúng **một** vector cố định, dù từ đó xuất hiện ở câu tích cực hay tiêu cực, hoặc là từ đa nghĩa (*"bàn phím"* vs *"bàn công việc"*). Ngoài ra các từ chưa từng gặp trong lúc huấn luyện (OOV) sẽ bị biến mất. Hai giới hạn này được giải quyết lần lượt ở bài `nlp-09` (tách từ con Subword BPE/WordPiece) và `nlp-10`, `nlp-11` (Transformer ngữ cảnh và Sentence Transformers).

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chapter 6: Vector Semantics and Embeddings (Word2Vec, Skip-gram Negative Sampling, Cosine).
- `hf-nlp`: Hugging Face NLP Course, giới thiệu không gian biểu diễn vector dày đặc và trực giác tìm kiếm ngữ nghĩa.
