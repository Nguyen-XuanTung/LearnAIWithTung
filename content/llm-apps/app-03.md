---
id: app-03
title: Prompt engineering
format: lecture
---

Prompt engineering nghe như một bộ bí kíp, nhưng phần lớn chỉ là viết yêu cầu rõ ràng cho một người giỏi nhưng chưa biết gì về việc của bạn. Hãy tưởng tượng bạn giao việc cho một bạn thực tập mới vào: bạn sẽ nói gì để bạn ấy làm đúng ngay lần đầu? Những gì bạn nói đó chính là prompt tốt.

## Trước và sau

Prompt yếu:

```text
Tóm tắt email này.
```

Prompt tốt hơn:

```text
Bạn đọc email của sinh viên gửi Phòng Đào tạo và tóm tắt cho cán bộ xử lý.

Viết tối đa 3 gạch đầu dòng:
- Sinh viên cần gì, một câu.
- Thông tin đã có: mã sinh viên, học phần, ngày, nếu email có.
- Thông tin còn thiếu để xử lý được yêu cầu.

Không thêm thông tin không có trong email.

<email>
...
</email>
```

Bản thứ hai nói rõ: ai đọc kết quả, cần những ý gì, độ dài, định dạng, và một ràng buộc quan trọng. Không có câu thần chú nào cả.

## Sáu thói quen tốt

1. **Nói rõ việc, người đọc và tiêu chí xong.** "Ngắn gọn" là bao nhiêu câu? Viết cho ai?
2. **Cho bối cảnh và lý do.** "Không dùng thuật ngữ vì người đọc là sinh viên năm nhất" giúp mô hình tự suy ra nhiều quy tắc khác, hơn là chỉ cấm.
3. **Cho ví dụ.** Một hai ví dụ đầu vào và đầu ra mong muốn, gọi là few-shot, thường hiệu quả hơn nhiều dòng mô tả. Brown và cộng sự (2020) cho thấy mô hình đủ lớn học được việc mới chỉ từ vài ví dụ trong prompt. Chọn ví dụ đa dạng, vì mô hình dễ bắt chước cả những chi tiết vô tình giống nhau.
4. **Tách các phần rõ ràng.** Dùng tiêu đề hoặc thẻ như `<email>`, `<tai_lieu>` để mô hình không lẫn hướng dẫn với dữ liệu.
5. **Cho chỗ nháp với việc nhiều bước.** Yêu cầu phân tích trước rồi kết luận sau. Với mô hình suy luận thì việc này đã có sẵn, xem [Mô hình suy luận](/#/lesson/llm-11).
6. **Thử trên nhiều đầu vào.** Một prompt chạy tốt với một email chưa nói lên gì. Thử với 20 email thật, kể cả email lộn xộn, viết tắt, thiếu thông tin.

## Những thứ ít tác dụng hơn bạn nghĩ

- **Câu thần chú.** "Bạn là chuyên gia hàng đầu thế giới" hay đe dọa, hứa thưởng tiền không phải cách đáng tin để cải thiện kết quả. Mô tả việc rõ ràng có tác dụng hơn.
- **Prompt dài ngoằng.** Mỗi quy tắc thêm vào có thể mâu thuẫn với quy tắc khác và làm loãng điều quan trọng.
- **Viết hoa và nhắc đi nhắc lại.** Với các mô hình mới, nhấn mạnh quá mức có thể làm mô hình áp dụng quy tắc cứng nhắc cả ở chỗ không cần.

## Sửa prompt là một vòng lặp

```pipeline
Viết hoặc sửa prompt | một thay đổi mỗi lần
*Chạy trên bộ thử | 20 email thật, kể cả email lộn xộn
So từng email | với kết quả của bản trước
Giữ hoặc bỏ thay đổi | dựa trên từng email, không chỉ tổng
loop: lặp tới khi đủ tốt
caption: Lưu prompt trong git và chạy lại bộ thử sau mỗi lần sửa, như với code.
```

Tính tay với số giả định. Bản 1 xử lý đúng 17 trên 20 email thử, bản 2 đúng 18. Nhìn tổng thì bản 2 tốt hơn. Nhìn từng email:

| | Bản 2 đúng | Bản 2 sai |
|---|---|---|
| Bản 1 đúng | 15 | 2 |
| Bản 1 sai | 3 | 0 |

Bản 2 sửa được 3 email bản 1 làm sai, nhưng làm hỏng 2 email bản 1 đã làm đúng. Chênh lệch tổng chỉ là $3 - 2 = 1$. Hai email bị hỏng cần được xem: có thể chúng là loại email quan trọng hơn. Một chữ thay đổi có thể làm tốt lên ở chỗ này và tệ đi ở chỗ khác. Xem [Đánh giá ứng dụng LLM](/#/lesson/app-13).

## Tự kiểm tra

**1.** Viết lại prompt "Dịch đoạn này sang tiếng Việt" cho trường hợp đoạn văn là tài liệu kỹ thuật về học máy, người đọc là sinh viên năm hai.

> [!solution] Lời giải
> Một cách viết: "Dịch đoạn tài liệu kỹ thuật về học máy dưới đây sang tiếng Việt cho sinh viên năm hai. Giữ thuật ngữ tiếng Anh trong ngoặc ở lần xuất hiện đầu tiên, ví dụ: hàm mất mát (loss function). Giữ nguyên code, công thức và tên hàm. Văn phong tự nhiên, không dịch từng chữ." Kèm đoạn văn trong thẻ riêng.

**2.** Prompt có ba ví dụ, cả ba đều là email phúc khảo. Khi chạy thật, mô hình hay xếp nhầm các email khác vào loại phúc khảo. Vì sao?

> [!solution] Lời giải
> Ví dụ không đa dạng: mô hình học được rằng "câu trả lời thường là phúc khảo". Nên chọn ví dụ thuộc nhiều loại khác nhau, kể cả một ví dụ thuộc loại "khác".

**3.** Trong bảng ở trên, nếu bản 2 sửa được 3 email nhưng làm hỏng 4 email, tổng của bản 2 là bao nhiêu? Bạn rút ra gì về việc chỉ nhìn tổng?

> [!solution] Lời giải
> Bản 1 đúng 17. Bản 2 đúng $17 + 3 - 4 = 16$. Ở trường hợp gốc, tổng 18 so với 17 che mất 2 email bị hỏng; ở trường hợp này tổng giảm nên dễ thấy hơn. Dù tổng tăng hay giảm, cần so từng email để biết thay đổi đã làm hỏng gì.

> [!sources]
> - Brown và cộng sự, [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), NeurIPS 2020.
> - Wei và cộng sự, [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903), NeurIPS 2022.
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 29/9/2025.
