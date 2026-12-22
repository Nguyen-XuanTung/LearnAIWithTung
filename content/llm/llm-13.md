---
id: llm-13
title: Hallucination
format: lecture
---

Bạn nhờ chatbot gợi ý tài liệu tham khảo cho đồ án. Nó đưa năm bài báo, có tên tác giả, năm, tên hội nghị, trông rất thật. Bạn tìm thì hai bài không tồn tại. Hiện tượng mô hình tạo ra thông tin sai nhưng nghe hợp lý, nói với giọng chắc chắn, gọi là **hallucination** (ảo giác). Đây không phải lỗi hiếm gặp có thể vá một lần là xong, mà là hệ quả của cách mô hình được làm ra.

## Các dạng hay gặp

- **Bịa sự kiện:** ngày sinh, số liệu, tên người.
- **Bịa nguồn:** bài báo, đường dẫn, điều luật không tồn tại.
- **Sai lệch so với tài liệu được đưa vào:** tóm tắt thêm chi tiết không có trong văn bản gốc.
- **Lập luận sai nhưng trôi chảy:** mỗi câu nghe hợp lý, kết luận sai.

## Vì sao xảy ra

Mô hình viết ra chuỗi token có xác suất cao, như bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02) đã mô tả. Nó không tra một cơ sở dữ liệu sự thật. Một câu sai nhưng có dạng giống câu đúng vẫn có thể có xác suất cao.

Kalai và cộng sự (2025) giải thích thêm hai nguyên nhân:

**Từ pretraining.** Với những sự kiện chỉ xuất hiện một lần trong dữ liệu huấn luyện, ví dụ ngày sinh của một người ít nổi tiếng, mô hình không có cách nào học chắc chắn. Nhóm tác giả lập luận rằng nếu 20% các sự kiện ngày sinh chỉ xuất hiện đúng một lần trong dữ liệu, có thể dự đoán mô hình nền sẽ bịa ở ít nhất khoảng 20% câu hỏi về ngày sinh.

**Từ cách chấm điểm.** Phần lớn bộ đánh giá chỉ chấm đúng hay sai. Trả lời "tôi không biết" được 0 điểm, đoán bừa có khi được 1. Mô hình được tối ưu cho các bộ đánh giá đó học cách đoán thay vì thừa nhận không biết, giống sinh viên đi thi trắc nghiệm không bị trừ điểm khi sai.

## Tính tay: khi nào nên đoán

Một bài thi trắc nghiệm 4 lựa chọn. Cách chấm A: đúng 1 điểm, sai 0 điểm, bỏ trống 0 điểm. Đoán bừa được kỳ vọng $1/4 = 0{,}25$ điểm, lớn hơn 0 của bỏ trống. Luôn nên đoán.

Cách chấm B: đúng 1 điểm, sai bị trừ 1 điểm. Nếu bạn chắc đúng với xác suất $p$, kỳ vọng khi trả lời là $p \cdot 1 + (1 - p) \cdot (-1) = 2p - 1$. Chỉ nên trả lời khi $2p - 1 > 0$, tức $p > 0{,}5$. Đoán bừa với $p = 0{,}25$ có kỳ vọng $-0{,}5$, tệ hơn bỏ trống.

```figure
/images/fig/llm/guess-score.png | Điểm kỳ vọng khi trả lời theo xác suất đúng p, với hai cách chấm, so với bỏ trống
caption: Đường xanh luôn nằm trên đường bỏ trống: với cách A, đoán luôn có lợi. Đường cam cắt đường bỏ trống ở p = 0,5: đoán bừa với p = 0,25 được −0,5 điểm.
```

Đây là đề xuất của Kalai và cộng sự: chấm điểm sao cho sai một cách tự tin bị phạt nặng hơn nói "không biết", thì mô hình mới có lý do để thừa nhận không chắc.

## Giảm thiểu, không loại bỏ

| Cách | Giúp gì |
|---|---|
| Đưa tài liệu nguồn vào prompt (RAG) | mô hình trả lời từ văn bản thay vì từ trí nhớ, xem [RAG](/#/lesson/app-08) |
| Yêu cầu trích dẫn và kiểm tra trích dẫn | phát hiện chỗ không có căn cứ |
| Cho phép, thậm chí khuyến khích, nói "không biết" | giảm đoán bừa |
| Dùng công cụ cho việc tính toán, tra cứu | không bắt mô hình nhớ hay tính nhẩm |
| Kiểm tra bằng một bước độc lập | phát hiện lỗi trước khi tới người dùng |

> [!warn] Cần lưu ý
> - Hạ temperature về 0 không chữa được hallucination. Nó chỉ làm mô hình lặp lại cùng một câu trả lời, đúng hay sai, xem [Temperature và sampling](/#/lesson/llm-10).
> - RAG giảm hallucination nhưng không loại bỏ: mô hình vẫn có thể hiểu sai hoặc thêm thắt khi diễn đạt lại tài liệu.
> - Giọng văn tự tin không phải là dấu hiệu của sự chính xác.

## Tự kiểm tra

**1.** Với cách chấm đúng 1 điểm, sai trừ 2 điểm, bỏ trống 0 điểm, nên trả lời khi xác suất đúng lớn hơn bao nhiêu?

> [!solution] Lời giải
> Kỳ vọng khi trả lời là $p - 2(1 - p) = 3p - 2$. Nên trả lời khi $3p - 2 > 0$, tức $p > 2/3 \approx 0{,}67$. Phạt sai càng nặng, ngưỡng tự tin cần có càng cao.

**2.** Chatbot của khoa trả lời câu hỏi về quy chế bằng RAG, nhưng đôi khi trích một điều khoản không có trong quy chế. Bạn thêm bước gì?

> [!solution] Lời giải
> Yêu cầu mô hình trích nguyên văn đoạn quy chế làm căn cứ, rồi dùng code kiểm tra đoạn trích đó có thật trong các tài liệu đã tìm được không. Nếu không có, không hiển thị câu trả lời đó mà báo không tìm thấy căn cứ, kèm cách liên hệ phòng đào tạo.

**3.** Mô hình X trả lời mọi câu và đúng 60%. Mô hình Y nói "không biết" ở 30% số câu, trả lời 70% còn lại và đúng 80% trong số đó. Chấm theo cách A thì mô hình nào điểm cao hơn? Theo cách B thì sao?

> [!solution] Lời giải
> Y đúng $0{,}7 \times 0{,}8 = 0{,}56$ số câu và sai $0{,}7 \times 0{,}2 = 0{,}14$. Cách A chỉ đếm câu đúng: X được 0,60, Y được 0,56, X thắng dù sai tới 40% số câu. Cách B trừ điểm câu sai: X được $0{,}60 - 0{,}40 = 0{,}20$, Y được $0{,}56 - 0{,}14 = 0{,}42$, Y thắng. Cách chấm quyết định mô hình nào trông tốt hơn.

> [!sources]
> - Kalai, Nachum, Vempala, Zhang, [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664), 2025.
> - Lewis và cộng sự, [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), NeurIPS 2020.
