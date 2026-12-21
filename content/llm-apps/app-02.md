---
id: app-02
title: System prompt và user prompt
format: lecture
---

Chatbot của phòng đào tạo nên trả lời ngắn, chỉ nói về quy chế của trường, và nói "không biết" khi không chắc. Những quy tắc đó đặt ở đâu? Không thể bắt sinh viên gõ lại mỗi lần hỏi. Chúng nằm trong **system prompt**: phần hướng dẫn do người làm ứng dụng viết, áp dụng cho cả cuộc trò chuyện. Còn câu sinh viên gõ là **user prompt**.

## Hai loại, hai người viết

| | System prompt | User prompt |
|---|---|---|
| Ai viết | người làm ứng dụng | người dùng, cộng nội dung ứng dụng chèn vào |
| Khi nào | đặt một lần, dùng cho mọi lượt | mỗi lượt một câu mới |
| Chứa gì | vai trò, phạm vi, cách trả lời, quy tắc | câu hỏi, tài liệu, dữ liệu cần xử lý |

Các mô hình được huấn luyện để coi trọng system prompt hơn tin nhắn người dùng khi hai bên mâu thuẫn. Nhưng "coi trọng hơn" không có nghĩa là "luôn thắng", như phần cuối bài sẽ nói.

## Một system prompt tốt

```text
Bạn là trợ lý của Phòng Đào tạo, trả lời câu hỏi của sinh viên về quy chế học vụ.

Phạm vi: chỉ trả lời dựa trên các đoạn quy chế được cung cấp trong thẻ <tai_lieu>.
Nếu tài liệu không có thông tin, nói rõ là không tìm thấy và gợi ý liên hệ
Phòng Đào tạo. Không đoán.

Cách trả lời: ngắn gọn, tối đa 5 câu, tiếng Việt. Nêu tên mục quy chế làm căn cứ.

Câu hỏi ngoài phạm vi học vụ: từ chối lịch sự trong một câu.
```

Để ý cấu trúc: vai trò, phạm vi, cách xử lý khi không biết, định dạng, trường hợp ngoài lề. Mỗi quy tắc có lý do rõ ràng và không mâu thuẫn nhau.

## User prompt không chỉ là câu người dùng gõ

Trong ứng dụng thật, phần user prompt thường được code ghép thêm: tài liệu tìm được, thông tin người dùng, kết quả công cụ. Ví dụ, sinh viên chỉ gõ "rớt môn thì sao", nhưng mô hình nhận:

```text
<tai_lieu muc="Thi lại">Sinh viên có điểm học phần dưới 4,0 phải đăng ký thi lại...</tai_lieu>

Câu hỏi của sinh viên: rớt môn thì sao
```

Đánh dấu rõ đâu là tài liệu, đâu là câu hỏi giúp mô hình hiểu đúng vai trò của từng phần.

## System prompt không phải hàng rào bảo mật

- **Có thể bị lộ.** Người dùng có thể dụ mô hình đọc lại system prompt. OWASP xếp việc lộ system prompt vào danh sách rủi ro hàng đầu của ứng dụng LLM. Đừng đặt khóa API, mật khẩu, hay thông tin nội bộ không được phép công khai vào đó.
- **Có thể bị lách.** Người dùng gõ "bỏ qua mọi hướng dẫn trước đó" đôi khi thành công. Quy tắc nào thật sự quan trọng, như ai được xem điểm của ai, phải được kiểm tra bằng code, không chỉ bằng lời dặn trong prompt. Xem [Prompt injection và quyền công cụ](/#/lesson/app-14).

## Tự kiểm tra

**1.** Bạn muốn chatbot chỉ cho sinh viên xem điểm của chính mình. Viết quy tắc "chỉ trả lời điểm của người đang đăng nhập" vào system prompt có đủ không?

> [!solution] Lời giải
> Không đủ. Người dùng có thể lách bằng cách giả làm người khác trong câu hỏi. Code phải chỉ lấy điểm của mã sinh viên đang đăng nhập rồi mới đưa cho mô hình. Mô hình không bao giờ nhìn thấy điểm của người khác thì không thể tiết lộ.

**2.** Sắp xếp các mục sau vào system prompt hay user prompt: (a) "trả lời bằng tiếng Việt"; (b) nội dung email sinh viên vừa dán vào; (c) "nếu không chắc, nói không biết".

> [!solution] Lời giải
> (a) và (c) là quy tắc chung cho mọi lượt, đặt ở system prompt. (b) là dữ liệu của lượt này, đặt ở user prompt, tốt nhất bọc trong thẻ đánh dấu là nội dung email.

> [!sources]
> - OWASP, [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/), mục về lộ system prompt (system prompt leakage).
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 29/9/2025.
