---
id: gen-03
title: "RAG hoàn chỉnh: Retrieval Evaluation, Reranking và Hallucination"
format: lecture
---

## Đo phần tìm trước khi đo câu trả lời

RAG (retrieval-augmented generation) tìm vài đoạn tài liệu liên quan rồi đưa vào prompt để mô hình trả lời. Nếu bước tìm bỏ sót đoạn đúng, mô hình không có gì để trả lời đúng. Vì vậy đo riêng phần tìm trước.

```pipeline
Câu hỏi | người dùng hỏi
*Tìm k đoạn | BM25, vector, hoặc gộp cả hai
Xếp lại | chấm kỹ từng cặp câu hỏi và đoạn
Sinh câu trả lời | mô hình đọc các đoạn, trích nguồn
Kiểm tra | nguồn có thật, số liệu có trong nguồn
caption: Các bước của RAG trong bài. Ví dụ chạy thật bước tìm và bước kiểm tra; bước sinh cần mô hình nên dùng câu trả lời viết sẵn.
```

Ví dụ tự viết 8 đoạn chính sách cửa hàng và 16 câu hỏi, mỗi đoạn hai câu: một câu dùng lại từ của đoạn, một câu nói cách khác.

```figure
/images/fig/gen/gen-recall-k.png | Số câu hỏi có đoạn đúng trong k đoạn lấy về, theo BM25, n-gram ký tự và gộp RRF
caption: Lấy 1 đoạn, cả ba cách đều đúng 12/16. RRF và n-gram ký tự đủ 16/16 từ k = 6, BM25 phải lấy cả 8 đoạn. Đoạn bằng điểm với đoạn đúng được tính là đứng trước nó. Số liệu tính từ ví dụ của bài.
```

## Recall@k và MRR

Recall@k đếm số câu hỏi có đoạn đúng trong $k$ đoạn đầu. MRR lấy trung bình của 1 chia cho hạng của đoạn đúng:

$$
\text{MRR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{r_i}
$$

```output
                 R@1   R@3   R@5   MRR
BM25           12/16 14/16 14/16  0.81
n-gram ký tự   12/16 14/16 14/16  0.81
RRF            12/16 14/16 15/16  0.82
Hạng BM25: 1 8 1 3 1 1 1 8 1 1 1 3 1 1 1 1
```

Tính tay MRR của BM25: 12 câu hạng 1, hai câu hạng 3, hai câu hạng 8. $(12 + 2 \cdot \tfrac{1}{3} + 2 \cdot \tfrac{1}{8})/16 = 12{,}92/16 = 0{,}81$.

Bốn câu BM25 không xếp đầu đều là câu nói cách khác. "Ship ra Đà Nẵng bao lâu thì tới?" không chung từ nào với đoạn "Giao hàng tiêu chuẩn về các tỉnh mất từ 3 đến 5 ngày làm việc", nên đoạn đúng được 0 điểm, bằng các đoạn khác. Với câu này BM25 không biết gì, và ví dụ ghi hạng 8 thay vì để thứ tự trong file quyết định.

## Gộp hạng và xếp lại

RRF (reciprocal rank fusion) gộp nhiều bảng xếp hạng: mỗi đoạn được cộng ${1/(k + r)}$ từ mỗi bảng, với $r$ là hạng của nó và $k = 60$.

```output
hạng 1 và 3: 0.03227
hạng 2 và 2: 0.03226
```

Đứng đầu một bảng và thứ ba bảng kia gần bằng đứng thứ hai ở cả hai. Với "Ship ra Đà Nẵng", BM25 cho cả 8 đoạn cùng hạng 1, nên chỉ n-gram ký tự quyết định và đoạn đúng lên hạng 3. Nhờ vậy RRF có R@5 là 15/16, hơn cả hai bộ tìm riêng.

Xếp lại (rerank) dùng một mô hình chấm kỹ hơn, như cross-encoder đọc cả câu hỏi lẫn đoạn cùng lúc, để sắp lại $k$ đoạn đầu. Nó chỉ đổi thứ tự, không đem về được đoạn nằm ngoài $k$ đoạn. Với RRF, 5 đoạn đầu chứa đoạn đúng của 15/16 câu, nên xếp lại 5 đoạn đó tốt đến đâu cũng chỉ đưa R@1 từ 12/16 lên tối đa 15/16. Câu còn lại phải sửa ở bước tìm. Ví dụ không chạy cross-encoder vì cần tải mô hình; xem [Sentence Transformers và tìm kiếm ngữ nghĩa](/#/lesson/nlp-11).

## Khi nào nên nói "không biết"

Một cách hay gặp: điểm tìm kiếm thấp thì từ chối trả lời. Ví dụ thêm 4 câu hỏi ngoài phạm vi tài liệu, như "Cửa hàng mở cửa mấy giờ?":

```output
Trong phạm vi, 5 điểm thấp nhất:
0.00 1.80 2.95 3.08 4.64
Ngoài phạm vi:
1.72 1.80 3.59 3.68
Ngưỡng 3.68 chặn hết câu ngoài phạm vi, chặn nhầm 4/16 câu trong phạm vi
```

Hai nhóm điểm chồng lên nhau. Câu "Ship ra Đà Nẵng" không chung từ nào với tài liệu nên được 0, còn "Laptop có bảo hành pin không?" chung chữ "bảo hành" nên được 3,68. Một ngưỡng điểm không đủ để biết khi nào nên từ chối.

## Kiểm câu trả lời theo nguồn

Sau khi mô hình trả lời, chương trình kiểm: có trích nguồn không, nguồn có thật không, mọi con số có xuất hiện trong nguồn không. Chạy trên năm câu trả lời viết sẵn:

```output
trung thực: đạt
bịa số: số không có trong nguồn ['72']
nguồn bịa: nguồn không tồn tại ['C9']
không nguồn: không trích nguồn
đổi cách viết số: số không có trong nguồn ['500']
```

Luật này bắt được số bịa và nguồn bịa, nhưng báo nhầm khi "500 nghìn" được viết thay cho 500000. Nó cũng để lọt một câu bịa không có con số nào. Xem thêm [Hallucination](/#/lesson/llm-13) và [Đánh giá ứng dụng LLM](/#/lesson/app-13).

## Khi nào dùng

- Luôn có bộ câu hỏi kèm đoạn đúng để đo Recall@k trước khi đổi cách tìm, cách chia đoạn hay mô hình.
- Chọn $k$ theo đường Recall@k: đủ lớn để chứa đoạn đúng, đủ nhỏ để prompt không quá dài.
- Thêm xếp lại khi R@k cao mà R@1 thấp; nếu R@k cũng thấp thì phải sửa bước tìm.

## Tự kiểm tra

**1.** Tính MRR của n-gram ký tự, biết hạng đúng của 16 câu là 1 6 1 6 1 1 1 3 1 1 1 3 1 1 1 1.

> [!solution] Lời giải
> 12 câu hạng 1, hai câu hạng 6, hai câu hạng 3. $(12 + 2 \cdot \tfrac{1}{6} + 2 \cdot \tfrac{1}{3})/16 = 13/16 = 0{,}81$, khớp bảng.

**2.** Một đoạn đứng thứ 1 trong bảng BM25 và không có trong bảng thứ hai. Đoạn khác đứng thứ 2 ở cả hai bảng. Theo RRF với $k = 60$, đoạn nào xếp trên?

> [!solution] Lời giải
> Đoạn đầu: $1/61 = 0{,}0164$. Đoạn sau: $2/62 = 0{,}0323$. Đoạn đứng thứ 2 ở cả hai bảng xếp trên, vì RRF thưởng cho đoạn được nhiều bảng cùng chọn.

**3.** Câu trả lời "Hoàn tiền trong 24 giờ, áp dụng cho mọi sản phẩm [C1]" qua được bộ kiểm tra không? Có đúng không?

> [!solution] Lời giải
> Qua được: có nguồn C1, số 24 có trong C1. Nhưng "mọi sản phẩm" là bịa, vì C1 chỉ nói sản phẩm lỗi phần cứng trong 15 ngày. Luật so khớp số không đọc nghĩa, nên cần thêm cách kiểm khác.

## Thực hành với code

Ví dụ: `examples/genai-llm/gen-03.py`. BM25, n-gram ký tự và RRF:

```snippet
bm25_hybrid
```

Hạng đúng, Recall@k và MRR:

```snippet
metrics
```

Kiểm tra câu trả lời theo nguồn:

```snippet
answer_check
```

```snippet
main_run
```

> [!deep] Đào sâu: NDCG khi chỉ có một đoạn đúng
> NDCG@k cộng điểm $1/\log_2(r + 1)$ cho mỗi đoạn đúng ở hạng $r \le k$, rồi chia cho điểm của thứ tự lý tưởng. Khi mỗi câu hỏi chỉ có một đoạn đúng, điểm lý tưởng là 1, nên NDCG@k của một câu là $1/\log_2(r + 1)$: hạng 1 được 1, hạng 3 được 0,5. NDCG hữu ích hơn khi một câu hỏi có nhiều đoạn đúng với mức liên quan khác nhau.

> [!sources]
> - Stephen Robertson, Hugo Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond, Foundations and Trends in Information Retrieval, 2009.
> - Gordon V. Cormack, Charles L. A. Clarke, Stefan Büttcher, Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods, SIGIR 2009.
> - Patrick Lewis và cộng sự, Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, NeurIPS 2020.
> - Sentence Transformers Documentation: cross-encoder và xếp lại kết quả tìm kiếm.
