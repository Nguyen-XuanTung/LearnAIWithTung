---
id: app-07
title: Embedding và tìm kiếm vector
format: lecture
---

Bài [Embedding](/#/lesson/llm-04) cho thấy những câu cùng nghĩa có vector gần nhau. Bài này biến ý tưởng đó thành một hệ thống tìm kiếm thật: làm sao tìm nhanh trong hàng nghìn đoạn tài liệu, cắt tài liệu thế nào, và khi nào tìm theo từ khóa lại tốt hơn.

## Hai giai đoạn

```pipeline
Cắt tài liệu | thành các đoạn vài trăm token
Tính embedding | mỗi đoạn thành một vector
*Lưu chỉ mục | vector cùng nội dung và thông tin đi kèm
Tìm | vector của câu hỏi, lấy các đoạn gần nhất
caption: Ba bước đầu làm một lần khi nạp tài liệu. Bước cuối chạy cho mỗi câu hỏi.
```

Một quy tắc quan trọng: câu hỏi và tài liệu phải dùng **cùng một mô hình embedding**. Vector từ hai mô hình khác nhau không so được với nhau.

## Cắt tài liệu

Cả cuốn quy chế thành một vector thì mất chi tiết. Mỗi câu một vector thì mất ngữ cảnh. Thường người ta cắt thành đoạn vài trăm token, và cho các đoạn gối lên nhau một chút để một ý không bị chặt đôi.

Cắt theo cấu trúc tài liệu thường tốt hơn cắt theo số token: mỗi điều khoản của quy chế là một đoạn, kèm tên chương và tên điều ở đầu đoạn. Như vậy đoạn "Mỗi học phần được thi lại tối đa một lần" vẫn biết nó thuộc điều nào.

## Lưu và tìm nhanh

Tính tay: 10.000 đoạn, mỗi vector 768 số, mỗi số 4 byte.

$$
\begin{aligned}
&10.000 \times 768 \times 4 \\
&= 30.720.000 \text{ byte} \approx 30{,}7 \text{ MB}
\end{aligned}
$$

Vừa trong bộ nhớ một máy bình thường. Mỗi câu hỏi so cosine với 10.000 vector, máy tính làm trong chớp mắt. Với hàng triệu hay hàng tỉ đoạn, so từng cái trở nên chậm. Các thư viện như FAISS dùng chỉ mục **tìm gần đúng** (approximate nearest neighbor): chấp nhận đôi khi bỏ sót một kết quả gần nhất để tìm nhanh hơn rất nhiều lần.

## Từ khóa vẫn có chỗ đứng

- **"Rớt môn thì làm sao?"** Từ khóa không thấy, vì tài liệu viết "điểm dưới 4,0", "thi lại". Vector có khả năng tìm được đoạn về thi lại nhờ gần nghĩa.
- **"Học phần INT3401 mấy tín chỉ?"** Từ khóa tìm đúng mã học phần. Vector dễ trả về học phần khác có mô tả giống.
- **"Hạn nộp học phí kỳ 2".** Từ khóa khớp "học phí" nhưng không phân biệt được kỳ. Với vector, hai đoạn kỳ 1 và kỳ 2 gần như trùng nhau.

Vì vậy nhiều hệ thống dùng **tìm kiếm lai** (hybrid): chạy cả hai cách rồi gộp kết quả. Thêm **bộ lọc theo thông tin đi kèm**, như năm học, khoa, loại văn bản, để loại các đoạn chắc chắn không liên quan trước khi so.

## Gộp hai danh sách

Hai cách tìm cho ra hai danh sách xếp hạng, điểm của chúng không cùng thang. Một cách gộp đơn giản chỉ dùng thứ hạng là reciprocal rank fusion (RRF) của Cormack và cộng sự (2009):

$$
\text{RRF}(d) = \sum_{r} \frac{1}{k + r(d)}
$$

Trong đó $r(d)$ là hạng của đoạn $d$ trong danh sách $r$, cộng qua các danh sách có chứa $d$. Bài gốc chọn $k = 60$ qua một thử nghiệm ban đầu rồi giữ nguyên, và Elasticsearch cũng lấy 60 làm mặc định.

Tính tay cho câu hỏi "Rớt môn INT3401 thì thi lại thế nào?" với bốn đoạn bịa ra cho ví dụ: A là điều quy chế về thi lại, B là đề cương INT3401, C là lịch thi lại, D là quy định về điểm dưới 4,0. D không chứa chữ nào của câu hỏi nên không có trong danh sách từ khóa.

![Ba cột xếp hạng: từ khóa B, A, C; vector A, D, C, B; sau khi gộp A, B, C, D kèm điểm](/images/fig/app/rrf-merge.png "Gộp bằng RRF với k = 60. Đoạn A đứng hạng 2 và hạng 1 nên lên đầu; D chỉ có trong một danh sách nên điểm chỉ bằng khoảng một nửa.")

- A: $1/62 + 1/61 \approx 0{,}0161 + 0{,}0164 = 0{,}0325$.
- B: $1/61 + 1/64 \approx 0{,}0164 + 0{,}0156 = 0{,}0320$.
- C: $1/63 + 1/63 \approx 0{,}0317$.
- D: $1/62 \approx 0{,}0161$.

Với $k = 60$, hạng 1 và hạng 4 chỉ chênh nhau vài phần trăm, còn có mặt trong cả hai danh sách thì điểm gần gấp đôi.

## Tự kiểm tra

**1.** Một hệ thống có 200.000 đoạn, vector 1.536 số, mỗi số 4 byte. Cần bao nhiêu bộ nhớ cho các vector?

> [!solution] Lời giải
> $200.000 \times 1.536 \times 4 = 1.228.800.000$ byte, khoảng 1,2 GB, chưa kể nội dung đoạn và chỉ mục.

**2.** Nhóm bạn đổi sang mô hình embedding mới tốt hơn, nhưng chỉ tính lại vector cho câu hỏi, giữ nguyên vector tài liệu cũ. Điều gì xảy ra?

> [!solution] Lời giải
> Kết quả tìm kiếm gần như ngẫu nhiên, vì vector của hai mô hình nằm trong hai không gian khác nhau. Đổi mô hình embedding thì phải tính lại vector cho toàn bộ tài liệu.

**3.** Với $k = 60$, đoạn X đứng hạng 1 trong một danh sách và không có trong danh sách kia. Đoạn Y đứng cùng hạng $n$ trong cả hai danh sách. Với $n$ lớn nhất bằng bao nhiêu thì Y vẫn vượt X?

> [!solution] Lời giải
> X được $1/61$. Y được $2/(60 + n)$. Y vượt X khi $2/(60 + n) > 1/61$, tức $60 + n < 122$, hay $n < 62$. Vậy đứng hạng 61 ở cả hai danh sách vẫn vượt một đoạn đứng đầu chỉ một danh sách. RRF ưu tiên những đoạn mà cả hai cách tìm cùng đồng ý.

> [!sources]
> - Cormack, Clarke và Büttcher, [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), SIGIR 2009.
> - Elastic, [Reciprocal rank fusion](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion), tài liệu Elasticsearch.
> - [Sentence Transformers](https://sbert.net/), tài liệu thư viện.
> - Meta AI Research, [FAISS](https://faiss.ai/), tài liệu thư viện.
> - Mikolov và cộng sự, [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781), 2013.
