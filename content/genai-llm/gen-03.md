---
id: gen-03
slug: rag-evaluation-reranking-hallucination
course: genai-llm
order: 3
title: "RAG hoàn chỉnh: Retrieval Evaluation, Reranking và Hallucination"
englishTitle: Production RAG, Reranking & Hallucination
difficulty: intermediate
estimatedMinutes: 16
prerequisites:
  - gen-02
tags:
  - rag
  - reranking
  - retrieval-eval
  - hallucination
sources:
  - hf-nlp
  - sentence-transformers-docs
libraries:
  - pandas
  - numpy
  - scikit-learn
objectives:
  - Phân biệt hạn chế của tìm kiếm từ khóa đơn thuần vs dense search và kết hợp chúng qua Reciprocal Rank Fusion (RRF).
  - Đánh giá chất lượng bước truy xuất tách rời khỏi bước sinh bằng Recall@k, MRR@k và NDCG@k.
  - Áp dụng Cross-Encoder Reranking cùng cơ chế kiểm chứng trích dẫn và ngưỡng từ chối trả lời (abstention) để chặn Hallucination.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Nhiều hệ thống RAG triển khai lần đầu hoạt động kém dù đã dùng mô hình LLM mạnh nhất. Nguyên nhân nằm ở hai lỗ hổng:
1. **Truy xuất bỏ sót hoặc xếp sai thứ tự**: Người dùng hỏi *"chính sách đổi trả bàn phím lỗi phím"* hoặc mã lỗi kỹ thuật chính xác (`ERR-404`, `CapsLock`). Nếu chỉ dùng Dense Vector nén thành một vector cố định, mã lỗi hiếm dễ bị trôi hạng; nếu chỉ dùng BM25, câu hỏi đồng nghĩa khác mặt chữ dễ trượt.
2. **LLM bịa đặt tự tin (Hallucination)**: Khi ngữ cảnh truy xuất có đoạn viết *"hoàn tiền về ví điện tử là 24 giờ"*, hoặc khi kho tài liệu hoàn toàn không có thông tin câu hỏi (ví dụ hỏi về chính sách bảo hành xe máy trong kho đồ điện tử), LLM vẫn tự suy diễn thành *"50000 đồng"* hoặc *"72 giờ"* nếu thiếu cơ chế kiểm tra tính trung thực (Faithfulness) và ngưỡng từ chối.

## Lý thuyết đủ dùng

![Kiến trúc RAG hoàn chỉnh gồm Hybrid RRF, Reranking và chống Hallucination](/diagrams/gen-03.svg)

**Quan sát hình:** Luồng RAG thực chiến tách rõ 3 tầng: tầng Hybrid kết hợp điểm BM25 (khớp từ khóa chính xác) và Dense Search (khớp ngữ nghĩa/ký tự con) thông qua trộn thứ hạng RRF; tầng Reranker chấm điểm sâu từng cặp `(query, candidate)` cho nhóm Top-$M$ ứng viên; cuối cùng là bộ kiểm chứng trung thực (Faithfulness Verifier) đối chiếu mã trích dẫn, số liệu thực tế và ngưỡng điểm truy xuất để cho phép trả lời hoặc từ chối (`Abstain`).

Công thức **Reciprocal Rank Fusion (RRF)** không cần chuẩn hóa thang điểm khác nhau giữa BM25 và Cosine mà chỉ dùng thứ hạng $r_i(d)$ của tài liệu $d$ trong từng bộ tìm kiếm $i$:

$$
\text{RRF}(d) = \sum_{i} \frac{1}{k_0 + r_i(d)}, \quad k_0 = 60
$$

Ba thước đo đánh giá bước Retrieval độc lập (tại ngưỡng $k$) gồm:
1. **Recall@k**: Tỷ lệ truy vấn tìm được ít nhất một tài liệu chuẩn trong Top-$k$.
2. **MRR@k (Mean Reciprocal Rank)**: Trung bình $1 / r_{\text{first}}$, thưởng mạnh nếu tài liệu đúng đầu tiên nằm ngay hạng 1.
3. **NDCG@k (Normalized Discounted Cumulative Gain)**: Tính phần thưởng giảm dần theo $\log_2(r + 1)$ cho tất cả các tài liệu đúng xuất hiện trong Top-$k$, giúp phản ánh đúng chất lượng toàn danh sách xếp hạng.

**Khi nào nên dùng và không nên dùng:**

| Kỹ thuật | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| Hybrid Search (BM25 + Dense) + RRF | Tài liệu có cả thuật ngữ chuyên ngành, mã sản phẩm, con số lẫn câu hỏi diễn đạt tự nhiên | Truy vấn chỉ có từ khóa tìm kiếm chính xác kiểu Ctrl+F (chỉ cần BM25/SQL) |
| Cross-Encoder Reranking | Cần đẩy tài liệu đúng nhất từ Top-20 lên Top-1..3 trước khi đưa vào prompt LLM | Chạy trực tiếp Cross-Encoder trên toàn bộ hàng nghìn tài liệu (độ trễ rất lớn) |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scikit-learn` + `numpy` | Chấm điểm Dense char-ngram và tính toán BM25, RRF, Recall@k, MRR@k, NDCG@k | `TfidfVectorizer`, phép toán ma trận IDF/BM25, `np.log2` | Input: corpus, queries, qrels; Output: thứ hạng Top-k và điểm đánh giá | Nhầm `rank` bắt đầu từ `0` thay vì `1` khi tính `1 / (60 + rank)` | `rank_bm25` cho BM25, `ranx` cho metric IR |
| Sentence Transformers `CrossEncoder` (Sản xuất) | Chấm điểm tương tác hai chiều `(query, doc)` ở giai đoạn Rerank | `CrossEncoder("BAAI/bge-reranker-base").predict(pairs)` | Input: danh sách cặp `(query, text)`; Output: điểm relevance | Quên cắt danh sách ứng viên ở `top_n` (ví dụ 20 đoạn) trước khi rerank gây chậm hệ thống | Cohere Rerank API, FlashRank |
| `pandas` | Lưu trữ, tổng hợp bảng điểm đánh giá và phân tích ca truy xuất sai | `DataFrame`, `mean()` | Input: log truy vấn; Output: bảng đối chiếu metric theo biến thể | Chưa tách biệt đo metric Retrieval khỏi chất lượng sinh của LLM | `datasets` của Hugging Face |
| Regex & Guard Verifier (`re`) | Kiểm tra mã nguồn `[C1]` và số liệu trích xuất trong câu trả lời so với chunk gốc | `re.findall()` | Input: câu trả lời + danh sách chunk; Output: `VERIFIED`, `HALLUCINATION_DETECTED`, hoặc `ABSTAINED` | Không kiểm tra danh sách nguồn hợp lệ dẫn tới bịa mã nguồn giả `[C99]` | `Ragas`, `TruLens` (framework đánh giá RAG) |

## Workflow thực tế

1. **Xây tập Qrels chuẩn**: tạo tối thiểu 30-100 cặp `(câu hỏi, ID đoạn chuẩn)` bao gồm cả câu hỏi đồng nghĩa, câu hỏi chứa mã kỹ thuật và câu hỏi ngoài phạm vi tài liệu (Out-of-Scope).
2. **Đánh giá từng nhánh Retrieval đơn lẻ**: đo `Recall@k`, `MRR@k`, `NDCG@k` của BM25 và Dense riêng rẽ để hiểu điểm mù của từng phương pháp.
3. **Bật Hybrid RRF + Cross-Encoder Rerank**: lấy Top-$M$ ứng viên từ hợp nhất hai nhánh rồi đưa qua Reranker để tinh lọc còn Top-3 đoạn tốt nhất.
4. **Áp ngưỡng từ chối (Abstention Threshold)**: nếu điểm truy xuất cao nhất thấp hơn ngưỡng an toàn $\theta$ (chẳng hạn `0.35`), hệ thống từ chối suy diễn và yêu cầu chuyển tổng đài hoặc bổ sung thông tin.
5. **Hậu kiểm Faithfulness trước khi hiển thị**: xác minh mọi mã trích dẫn `[C...]` phải nằm trong tập đã truy xuất và các con số quan trọng (tiền, thời gian) phải đối chiếu được trong đoạn nguồn tương ứng.

## Tổng kết nhanh

- Đánh giá RAG hiệu quả đòi hỏi đo riêng Retrieval (`Recall@k`, `MRR@k`, `NDCG@k`) tách khỏi khâu sinh văn bản của LLM.
- BM25 mạnh về khớp chính xác từ khóa/mã lỗi, còn Dense Search bù đắp về đồng nghĩa; trộn hạng RRF (`k_0 = 60`) là giải pháp kết hợp đơn giản và ổn định.
- Cross-Encoder Reranker giúp tinh chỉnh thứ hạng Top-3 rõ rệt so với chỉ dùng Bi-Encoder hoặc Hybrid thô.
- Chống Hallucination hiệu quả phải kết hợp cả hai đầu: ngưỡng từ chối khi điểm truy xuất thấp (Abstention) và bộ hậu kiểm trích dẫn cùng số liệu.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [gen-03.py](file:///examples/genai-llm/gen-03.py) triển khai đầy đủ pipeline RAG đánh giá và chống bịa đặt mà không cần API trả phí:

- **Khối `bm25_hybrid`**: cài đặt `BM25Retriever` từ đầu theo công thức chuẩn $k_1 = 1.5, b = 0.75$ (làm mượt IDF dương), kết hợp bộ mã hóa Dense TF-IDF ký tự con từ `scikit-learn` và hàm `reciprocal_rank_fusion(..., k0=60)`.
- **Khối `rerank_and_metrics`**: cài đặt hàm `cross_encoder_rerank` mô phỏng bước đối chiếu trực tiếp mật độ từ khóa query, tỷ lệ phủ cặp từ bigram liền kề và điểm ban đầu trên tập ứng viên thu hẹp; đi kèm 3 hàm metric chuẩn `evaluate_retrieval_metrics` (`Recall@3`, `MRR@3`, `NDCG@3`).
- **Khối `hallucination_check`**: cài đặt `verify_rag_response` kiểm tra lần lượt 3 tình huống: điểm truy xuất dưới ngưỡng $\theta = 0.35$ (`ABSTAINED`), thiếu mã nguồn hoặc dùng mã nguồn giả không có trong `allowed_ids`, và có con số trong câu trả lời không hề tồn tại trong chunk được trích dẫn (`HALLUCINATION_DETECTED`).

## Đọc kết quả thực tế

Khi chạy `examples/genai-llm/gen-03.py` trên 6 truy vấn kiểm thử đa dạng:

```text
=== 1. Đánh giá Retrieval tách bạch trên 6 truy vấn ===
  BM25 Lexical          : {'Recall@3': 1.0, 'MRR@3': 0.7778, 'NDCG@3': 0.8333}
  Dense Subword         : {'Recall@3': 0.6667, 'MRR@3': 0.6667, 'NDCG@3': 0.6667}
  Hybrid RRF            : {'Recall@3': 0.6667, 'MRR@3': 0.6667, 'NDCG@3': 0.6667}
  Hybrid + Cross-Rerank : {'Recall@3': 1.0, 'MRR@3': 0.8889, 'NDCG@3': 0.9167}
```

Quan sát thấy:
- `BM25 Lexical` tìm lại được tất cả chunk đúng trong Top-3 (`Recall@3 = 1.0`) nhưng chưa đưa được nhiều đáp án lên ngay hạng 1 (`MRR@3 = 0.7778`).
- `Dense Subword` ở cấu hình đơn giản chưa được tinh chỉnh chỉ đạt `Recall@3 = 0.6667`, nên nếu dùng RRF mặc định trên Top-3 bị kéo giảm độ phủ xuống `0.6667`.
- Khi áp dụng bước **Cross-Rerank** lấy ứng viên đủ rộng rồi xếp lại sâu, hệ thống đạt kết quả cao nhất ở cả ba thước đo: `Recall@3 = 1.0`, `MRR@3 = 0.8889`, và `NDCG@3 = 0.9167`.

Kết quả phần kiểm chứng Hallucination & Abstention:
- Ca trung thực (`[C1]` khớp số `24`, `100`): `status = 'VERIFIED'`, `faithfulness_ok = True`.
- Ca bịa số liệu (`"50000"`, `"72"` không có trong `[C1]`): `status = 'HALLUCINATION_DETECTED'`, `faithfulness_ok = False`.
- Ca ngoài phạm vi (`top_score = 0.120 < min_score = 0.350`): `status = 'ABSTAINED'`, `faithfulness_ok = True`, ngăn hệ thống tự bịa câu trả lời.

## AI Coding Practice

Sử dụng prompt sau để AI viết module đánh giá và hậu kiểm cho dự án RAG của bạn:

```text
Viết script Python cài đặt hàm tính Recall@k, MRR@k và NDCG@k cho hệ thống RAG, hỗ trợ so sánh 3 cấu hình: BM25, Dense Search và Hybrid RRF kết hợp Cross-Encoder Reranking. Sau đó viết hàm verify_rag_response kiểm tra 3 điều kiện chống Hallucination: (1) từ chối trả lời khi điểm truy xuất dưới ngưỡng min_score, (2) mọi mã trích dẫn [Cid] phải tồn tại trong ngữ cảnh đã nạp, và (3) các con số định lượng trong câu trả lời phải khớp với chunk nguồn tương ứng.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Công thức NDCG@k có chuẩn hóa theo `IDCG@k` trên tập `min(len(relevant_ids), k)` thay vì chia nhầm cho `k` cố định không?
- [ ] Giai đoạn Rerank có nhận danh sách ứng viên rộng hơn `k` (ví dụ hợp nhất Top-5 hoặc Top-20 từ BM25 và Dense) trước khi cắt về Top-3 không?
- [ ] Bộ kiểm chứng có kiểm tra cả kịch bản bịa mã nguồn giả (như `[C9]`) lẫn kịch bản trích đúng `[C1]` nhưng sửa sai số tiền/thời hạn không?
- [ ] Khi `top_score < min_score`, hệ thống có trả về trạng thái từ chối rõ ràng thay vì vẫn gọi LLM sinh câu trả lời không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Giải phẫu Cross-Encoder vs Bi-Encoder trong Reranking

Trong Bi-Encoder (`gen-02`), câu hỏi $q$ và đoạn văn $d$ được mã hóa **độc lập** thành hai vector trước khi lấy tích vô hướng, nên không có cơ chế Attention chéo giữa từng từ của $q$ và từng từ của $d$. Ngược lại, **Cross-Encoder** nối trực tiếp `[CLS] q [SEP] d [SEP]` vào cùng một Transformer để tất cả các tầng Self-Attention so sánh chéo mọi cặp token giữa câu hỏi và đoạn văn, nhờ đó phát hiện tinh tế hơn hẳn các quan hệ phủ định, điều kiện thời gian hay chủ thể (như phân biệt *"lỗi phím"* với *"lỗi phần mềm"*). Chi phí phải trả là $O(M)$ lượt chạy Transformer cho mỗi truy vấn, nên chỉ chạy trên $M \approx 10\text{--}50$ ứng viên sau bước Hybrid Retrieval.

### Khung đánh giá RAG Triad (Context Relevance - Groundedness - Answer Relevance)

Trong hệ thống hoàn chỉnh, việc gỡ lỗi dựa trên bộ 3 mối liên kết gọi là RAG Triad:
1. **Context Relevance** (Query $\leftrightarrow$ Context): đoạn truy xuất có thực sự chứa thông tin trả lời câu hỏi không (đo bằng `Recall@k`, `MRR@k`, `NDCG@k`).
2. **Groundedness / Faithfulness** (Context $\leftrightarrow$ Answer): từng nhận định và con số trong câu trả lời có bám sát ngữ cảnh truy xuất không (như hàm `verify_rag_response`).
3. **Answer Relevance** (Query $\leftrightarrow$ Answer): câu trả lời có trả lời thẳng trọng tâm câu hỏi hay né tránh dài dòng.

## Tài liệu chính thức và tham khảo

- `hf-nlp`: Hugging Face NLP Course, phần Semantic Search, Evaluation và kết hợp mô hình trong hệ thống hỏi đáp.
- `sentence-transformers-docs`: Tài liệu Sentence Transformers về quy trình Retrieve & Re-rank, thiết kế `CrossEncoder` và đánh giá truy xuất thông tin.
