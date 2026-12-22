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

| Câu hỏi | Tìm theo từ khóa | Tìm theo vector |
|---|---|---|
| "Rớt môn thì làm sao?" | không thấy, vì tài liệu viết "điểm dưới 4,0", "thi lại" | có khả năng tìm được đoạn về thi lại nhờ gần nghĩa |
| "Học phần INT3401 mấy tín chỉ?" | tìm đúng mã học phần | dễ trả về học phần khác có mô tả giống |
| "Hạn nộp học phí kỳ 2" | khớp "học phí", không phân biệt được kỳ | hai đoạn kỳ 1 và kỳ 2 gần như trùng vector |

Vì vậy nhiều hệ thống dùng **tìm kiếm lai** (hybrid): chạy cả hai cách rồi gộp kết quả. Thêm **bộ lọc theo thông tin đi kèm**, như năm học, khoa, loại văn bản, để loại các đoạn chắc chắn không liên quan trước khi so.

## Tự kiểm tra

**1.** Một hệ thống có 200.000 đoạn, vector 1.536 số, mỗi số 4 byte. Cần bao nhiêu bộ nhớ cho các vector?

> [!solution] Lời giải
> $200.000 \times 1.536 \times 4 = 1.228.800.000$ byte, khoảng 1,2 GB, chưa kể nội dung đoạn và chỉ mục.

**2.** Nhóm bạn đổi sang mô hình embedding mới tốt hơn, nhưng chỉ tính lại vector cho câu hỏi, giữ nguyên vector tài liệu cũ. Điều gì xảy ra?

> [!solution] Lời giải
> Kết quả tìm kiếm gần như ngẫu nhiên, vì vector của hai mô hình nằm trong hai không gian khác nhau. Đổi mô hình embedding thì phải tính lại vector cho toàn bộ tài liệu.

> [!sources]
> - [Sentence Transformers](https://sbert.net/), tài liệu thư viện.
> - Meta AI Research, [FAISS](https://faiss.ai/), tài liệu thư viện.
> - Mikolov và cộng sự, [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781), 2013.
