---
id: nlp-11
title: Sentence Transformers và tìm kiếm ngữ nghĩa
format: lecture
---

## Câu hỏi và tài liệu dùng từ khác nhau

Phòng đào tạo có 8 mục hỏi đáp (FAQ). Sinh viên gõ: "kẹt ngoài tài khoản do mất password". Mục đúng viết: "quên mật khẩu cổng thông tin cần xác thực email để cấp lại". Hai câu không chung một từ nào.

```figure
/images/fig/nlp/nlp-faq-scores.png | Điểm của câu hỏi kẹt ngoài tài khoản do mất password với 8 mục FAQ, theo TF-IDF và theo bi-encoder đã học
caption: Cột cam là mục đúng. TF-IDF chỉ thấy chữ "khoản" chung với "chuyển khoản" của mục học phí, còn mục đúng được 0. Bi-encoder học từ 24 câu hỏi mẫu đưa mục đúng lên đầu, mục phúc khảo đứng sau không xa. Tính bằng hàm run_faq_experiment của ví dụ.
```

Tìm kiếm theo từ khóa chỉ đếm từ chung. Tìm kiếm ngữ nghĩa (semantic search) biến mỗi câu thành một vector, sao cho câu cùng nghĩa nằm gần nhau dù khác từ.

## Bi-encoder: mã hóa riêng, so bằng cosine

Bi-encoder đưa câu hỏi và tài liệu qua cùng một bộ mã hóa, mỗi câu thành một vector dài 1. Điểm là cosine, cũng là tích vô hướng của hai vector đó. Tài liệu được mã hóa trước một lần; khi có câu hỏi, chỉ cần mã hóa câu hỏi rồi nhân với ma trận tài liệu.

Cross-encoder đưa từng cặp (câu hỏi, tài liệu) vào mô hình nên chấm kỹ hơn, nhưng mỗi câu hỏi phải chạy mô hình một lần cho mỗi tài liệu. Bài báo Sentence-BERT nêu: tìm cặp câu giống nhau nhất trong 10.000 câu mất khoảng 65 giờ với BERT, còn khoảng 5 giây với bi-encoder.

Vector của câu là trung bình vector các token (mean pooling), và phải bỏ [PAD]. Hai token thật $(1, 0)$, $(1, 2)$ và hai [PAD] $(9, -9)$: trung bình token thật là $(1, 1)$, gộp cả [PAD] thành $(5, -4)$.

```output
Trung bình cả [PAD]: [5.0, -4.0]
Chỉ token thật:      [1.0, 1.0]
```

## InfoNCE: chọn đúng cặp trong lô

Mỗi lô có $B$ cặp (câu hỏi, tài liệu đúng). Tài liệu của các cặp khác đóng vai mẫu âm (in-batch negatives). Lấy ma trận cosine $B \times B$, chia cho nhiệt độ $\tau$, rồi softmax theo hàng: ô trên đường chéo phải thắng.

```matrix
[Cosine trong một lô 3 cặp]
*0,9 0,3 0,1
0,2 *0,8 0,4
0,1 0,5 *0,6
caption: Hàng là câu hỏi, cột là tài liệu, ô đánh dấu là cặp đúng.
```

Tính tay hàng 1 với $\tau = 0{,}15$: chia ra 6; 2; 0,667. Xác suất ô đúng là $403{,}4/(403{,}4 + 7{,}389 + 1{,}948) = 0{,}977$, loss $= -\ln 0{,}977 = 0{,}023$. Hàng 3 có ô đúng 0,6 chỉ hơn ô sai 0,5 một chút, nên loss lớn hơn nhiều:

```output
tau 0.15, loss từng hàng: 0.023 0.084 0.438
tau 1.0, loss hàng 1: 0.692
```

$$
\mathcal{L}_i = -\log \frac{\exp(\cos(q_i, d_i)/\tau)}{\sum_{j=1}^{B} \exp(\cos(q_i, d_j)/\tau)}
$$

Với $\tau = 1$, các điểm chỉ chênh vài phần mười nên softmax gần đều. Thư viện sentence-transformers gọi hàm này là `MultipleNegativesRankingLoss`.

## Đo trên 24 câu hỏi thử

Ví dụ tự viết 8 mục FAQ, mỗi mục 3 câu hỏi mẫu để học và 3 câu hỏi khác để thử. R@1 đếm số câu có mục đúng ở hạng 1, R@3 trong 3 hạng đầu. MRR là trung bình của 1/hạng: câu "kẹt ngoài tài khoản" với TF-IDF ở hạng 8, góp $1/8$.

```output
                       R@1    R@3  MRR
TF-IDF với tài liệu  15/24  21/24  0.77
Chưa học              7/24  13/24  0.49
Học InfoNCE          21/24  24/24  0.93
TF-IDF thêm câu mẫu  24/24  24/24  1.00
```

Bi-encoder học InfoNCE hơn TF-IDF trên tài liệu. Nhưng chỉ cần đưa 24 câu hỏi mẫu vào chỉ mục TF-IDF là đúng cả 24: câu thử dùng lại nhiều từ của câu mẫu, như "mất password". Mô hình học từ đầu cũng chỉ học được những liên hệ đó; với từ chưa gặp, nó chỉ có [UNK].

```output
Từ của câu thử chưa gặp: 29/207
R@1: 21/24, 17/24, 23/24, 20/24, 23/24
```

Dòng thứ hai là R@1 với 5 seed khác nhau. Với 24 câu, mỗi câu là khoảng 4 điểm phần trăm, nên chênh vài câu chưa nói được nhiều.

Sentence Transformer thật bắt đầu từ một mô hình đã học sẵn trên rất nhiều cặp câu, nên đặt gần nhau cả những cách nói không có trong câu mẫu. Bài này không chạy mô hình đó, vì cần tải về máy, nên không có số để so.

## Khi nào dùng

- Bi-encoder để lọc nhanh trên kho lớn; cross-encoder xếp lại vài chục đến một trăm kết quả đầu.
- Luôn đặt cạnh TF-IDF hoặc BM25. Có sẵn câu hỏi mẫu thì thử đưa chúng vào chỉ mục trước khi huấn luyện gì.
- Chọn mô hình theo kiểu tìm: câu hỏi ngắn tìm đoạn văn dài khác với tìm câu giống câu.

## Tự kiểm tra

**1.** Tính loss hàng 2 của ma trận trên với $\tau = 0{,}15$.

> [!solution] Lời giải
> Chia cho 0,15: 1,333; 5,333; 2,667. Lũy thừa: 3,79; 207,1; 14,39. Xác suất ô đúng $207{,}1/225{,}3 = 0{,}919$, loss $= -\ln 0{,}919 = 0{,}084$, khớp số thứ hai ví dụ in ra.

**2.** Mô hình chưa học được 7/24 ở R@1. Chọn bừa 1 trong 8 mục thì trung bình đúng mấy câu? Vì sao mô hình chưa học vẫn hơn?

> [!solution] Lời giải
> Chọn bừa đúng trung bình $24/8 = 3$ câu. Mô hình chưa học có vector từ ngẫu nhiên, nhưng cùng một từ luôn có cùng vector. Câu hỏi chung từ với tài liệu thì trung bình vector cũng gần nhau hơn, nên nó đã chấm như đếm từ chung một cách thô.

**3.** Nếu một lô chứa cùng một tài liệu 3 lần, vì sao loss không xuống dưới $\ln 3$?

> [!solution] Lời giải
> Ba cột của tài liệu đó giống hệt nhau nên có cùng điểm. Softmax chia đều cho ba cột, xác suất của ô đúng tối đa là 1/3, nên loss ít nhất là $\ln 3 = 1{,}099$:
>
> ```output
> Lô 8 tài liệu khác nhau, loss cuối: 0.004
> Lô 24 cặp, mỗi tài liệu 3 lần:     1.104
> ```

## Thực hành với code

Ví dụ: `examples/nlp/nlp-11.py`. Mean pooling có mặt nạ, InfoNCE và cách chấm hạng:

```snippet
mean_pool_infonce
```

Bi-encoder nhỏ, bộ FAQ và vòng học:

```snippet
bi_encoder_faq
```

```snippet
main_run
```

> [!deep] Đào sâu: chấm hạng khi điểm bằng nhau và lô có tài liệu trùng
> TF-IDF cho nhiều tài liệu cùng điểm 0. Nếu xếp hòa theo thứ tự tài liệu, mục đứng đầu danh sách được lợi. Hàm `gold_ranks` của ví dụ tính mọi tài liệu cùng điểm là đứng trước tài liệu đúng, nên câu "kẹt ngoài tài khoản" có hạng 8 chứ không phải 2.
>
> Lô có tài liệu trùng làm loss dừng ở $\ln 3$, nên đọc loss để biết mô hình học xong chưa sẽ sai. Tệ hơn, hai tài liệu khác chữ nhưng cùng nghĩa trong một lô bị coi là mẫu âm của nhau. Tài liệu của sentence-transformers khuyên dùng bộ chia lô `BatchSamplers.NO_DUPLICATES` cho các hàm mất mát dùng mẫu âm trong lô.

> [!sources]
> - Nils Reimers, Iryna Gurevych, Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks, EMNLP 2019.
> - Sentence Transformers Documentation: `MultipleNegativesRankingLoss`, batch samplers, cross-encoder và tìm kiếm ngữ nghĩa.
> - Hugging Face NLP Course: tìm kiếm ngữ nghĩa với embedding.
