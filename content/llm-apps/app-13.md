---
id: app-13
title: Đánh giá ứng dụng LLM
format: lecture
---

Bạn sửa một câu trong system prompt để chatbot trả lời thân thiện hơn. Thử ba câu hỏi, thấy ổn, đưa lên. Hôm sau sinh viên báo chatbot bắt đầu bịa hạn nộp học phí. Không ai biết thay đổi nào gây ra lỗi, vì không ai đo. Đánh giá là cách duy nhất để biết một thay đổi làm ứng dụng tốt lên hay tệ đi.

## Bắt đầu từ một bộ câu hỏi

- **30 tới 100 câu hỏi thật**, lấy từ log hoặc nhờ người dùng thật viết. Đừng chỉ tự nghĩ ra câu dễ.
- **Đủ loại:** câu thường gặp, câu khó, câu ngoài phạm vi, câu có bẫy như hỏi về quy chế năm cũ.
- **Mỗi câu có tiêu chí đúng:** những sự kiện phải có trong câu trả lời, nguồn phải trích, hoặc hành vi mong muốn như "phải nói không tìm thấy".

Bộ này lớn dần theo thời gian: mỗi lỗi người dùng báo là một câu mới.

## Chấm bằng gì

- **Code**, cho những gì kiểm tra được bằng quy tắc: JSON đúng schema, có con số 4,0, trích dẫn có thật trong tài liệu.
- **So với đáp án mẫu**, cho câu trả lời ngắn, rõ, như loại yêu cầu của email.
- **Mô hình chấm**, cho câu trả lời dài, nhiều cách diễn đạt: có đủ ý không, có thêm thắt không.
- **Người chấm**, để xây và kiểm tra các cách trên, như đọc một mẫu nhỏ mỗi tuần.

Ưu tiên chấm bằng code khi được: rẻ, nhanh, lặp lại y hệt.

## Mô hình chấm mô hình

Dùng một mô hình mạnh làm giám khảo, kèm tiêu chí chấm rõ ràng, giúp chấm được hàng trăm câu trả lời dài. Zheng và cộng sự (2023) thấy GPT-4 làm giám khảo đồng ý với người trên 80% số lần, ngang mức hai người chấm đồng ý với nhau. Nhưng họ cũng chỉ ra các thiên lệch:

- **Vị trí:** khi so hai câu trả lời, thiên về câu đứng trước hoặc sau. Cách giảm: chấm hai lần, đổi chỗ.
- **Độ dài:** thích câu trả lời dài hơn dù không tốt hơn.
- **Tự khen:** có xu hướng chấm cao câu trả lời do chính mình viết.

Trước khi tin giám khảo, cho nó chấm 30 câu đã có người chấm, xem hai bên khớp tới đâu.

## Đọc kết quả theo từng câu

Prompt cũ đúng 42/50, prompt mới đúng 44/50. Tốt lên? Xem theo từng câu: prompt mới làm đúng thêm 5 câu, nhưng làm sai 3 câu trước đó đúng.

![50 ô vuông, mỗi ô một câu hỏi: 39 ô xám cùng đúng, 5 ô xanh bản mới sửa được, 3 ô cam bản mới làm hỏng, 3 ô sẫm cùng sai](/images/fig/app/eval-grid.png "Mỗi ô là một câu trong bộ thử. Tổng 42 lên 44 là 5 ô xanh trừ 3 ô cam.")

Đếm lại: cùng đúng $42 - 3 = 39$, bản mới đúng $39 + 5 = 44$, cùng sai $50 - 39 - 5 - 3 = 3$. Ba ô cam có thể là những câu quan trọng nhất. Luôn đọc những câu bị sai đi, không chỉ nhìn tổng.

Với 50 câu, chênh 2 câu có thể chỉ là ngẫu nhiên, nhất là khi temperature khác 0. Chạy mỗi câu vài lần nếu kết quả không ổn định.

> [!deep] Đào sâu: 5 so với 3 có phải ngẫu nhiên không
> Chỉ 8 câu đổi kết quả mới cho biết hai prompt khác nhau thế nào; 42 câu kia giống nhau ở cả hai. Nếu hai prompt thật ra ngang nhau, mỗi câu đổi giống một lần tung đồng xu: nghiêng về bản mới hay bản cũ đều có xác suất một nửa.
>
> Khả năng ít nhất 5 trong 8 lần nghiêng về bản mới là $(56 + 28 + 8 + 1)/256 = 93/256 \approx 0{,}36$, với các số là $\tbinom{8}{5}, \tbinom{8}{6}, \tbinom{8}{7}, \tbinom{8}{8}$. Tức là cứ ba lần so hai prompt ngang nhau thì khoảng một lần thấy kết quả như vậy. Cách tính này là kiểm định dấu (sign test), áp dụng cho các cặp kết quả đúng sai.

## Sau khi đưa lên

Bộ câu hỏi không bao hết được người dùng thật. Ghi log, cho người dùng bấm hữu ích hay không, đọc một mẫu ngẫu nhiên mỗi tuần, đặc biệt là những câu bị đánh giá kém.

## Tự kiểm tra

**1.** Bạn muốn kiểm tra chatbot không bịa hạn nộp học phí. Viết một tiêu chí chấm bằng code.

> [!solution] Lời giải
> Ví dụ: với các câu hỏi về hạn nộp học phí, câu trả lời phải chứa đúng cụm "cuối tuần thứ tư của học kỳ" như trong tài liệu, và không chứa ngày tháng cụ thể nào không có trong tài liệu. Code tìm các mẫu ngày tháng trong câu trả lời và so với danh sách ngày có trong tài liệu nguồn.

**2.** Giám khảo mô hình chấm prompt mới cao hơn prompt cũ, nhưng câu trả lời của prompt mới dài gấp đôi. Bạn nghi ngờ gì và kiểm tra thế nào?

> [!solution] Lời giải
> Nghi thiên lệch độ dài. Kiểm tra bằng cách cho người chấm một mẫu nhỏ, hoặc thêm vào tiêu chí "không cộng điểm cho độ dài", hoặc giới hạn độ dài cả hai bản rồi chấm lại.

**3.** Một prompt khác đúng 45/50 và làm hỏng 2 câu mà prompt cũ (42/50) làm đúng. Nó sửa được bao nhiêu câu, và có bao nhiêu câu cả hai cùng sai?

> [!solution] Lời giải
> Cùng đúng: $42 - 2 = 40$. Sửa được: $45 - 40 = 5$ câu. Cùng sai: $50 - 40 - 5 - 2 = 3$ câu. Vẫn cần đọc 2 câu bị hỏng trước khi đưa lên.

> [!sources]
> - Zheng và cộng sự, [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685), NeurIPS 2023.
> - EleutherAI, [Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness), kho mã nguồn.
