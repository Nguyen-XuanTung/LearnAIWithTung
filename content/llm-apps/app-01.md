---
id: app-01
title: Gọi mô hình qua API
format: lecture
---

Khung chat là cách dùng mô hình bằng tay. Khi xây ứng dụng, code của bạn gọi mô hình qua API: gửi một yêu cầu HTTP, nhận về văn bản. Mọi ứng dụng LLM, từ chatbot của trường tới Claude Code, đều bắt đầu từ lời gọi này. Bài này mở một lời gọi ra xem bên trong có gì, và những chuyện bạn phải tự lo khi gọi từ code.

## Một yêu cầu trông như thế nào

Các nhà cung cấp có định dạng hơi khác nhau, nhưng hình dạng chung giống nhau:

```json
{
  "model": "ten-mo-hinh",
  "max_tokens": 500,
  "temperature": 0.2,
  "system": "Bạn là trợ lý của phòng đào tạo. Trả lời ngắn gọn, bằng tiếng Việt.",
  "messages": [
    { "role": "user", "content": "Hạn nộp học phí kỳ này là khi nào?" }
  ]
}
```

- **model:** tên mô hình cụ thể.
- **max_tokens:** giới hạn độ dài câu trả lời. Chạm giới hạn thì câu trả lời bị cắt giữa chừng.
- **temperature:** độ ngẫu nhiên, xem [Temperature và sampling](/#/lesson/llm-10).
- **system:** hướng dẫn chung cho cả cuộc trò chuyện. Có API đặt nó thành một trường riêng như trên, có API đặt nó thành một tin nhắn với vai trò riêng. Xem [System prompt và user prompt](/#/lesson/app-02).
- **messages:** các lượt hội thoại, mỗi lượt có vai trò `user` hoặc `assistant`.

Câu trả lời về gồm văn bản, **lý do dừng** (viết xong, chạm `max_tokens`, hay muốn gọi công cụ), và **số token đã dùng** cho đầu vào và đầu ra. Lưu số token lại: đó là cơ sở để tính chi phí.

## API không nhớ gì

Mỗi lời gọi độc lập. Muốn mô hình biết lượt trước, bạn phải gửi lại cả lượt trước trong `messages`. Hệ quả là chi phí đầu vào tăng dần theo độ dài hội thoại.

Tính tay: hướng dẫn hệ thống 500 token, mỗi câu hỏi 100 token, mỗi câu trả lời 200 token. Ở lượt thứ $n$, đầu vào gồm hướng dẫn, $n - 1$ cặp hỏi đáp cũ và câu hỏi mới: $500 + 300(n - 1) + 100$ token. Cộng 10 lượt:

$$
\begin{aligned}
&10 \times 600 + 300 \times (0 + 1 + \dots + 9) \\
&= 6.000 + 300 \times 45 = 19.500 \text{ token}
\end{aligned}
$$

```figure
/images/fig/app/resend-tokens.png | Token đầu vào của từng lượt trong 10 lượt hội thoại
caption: Lượt 1 gửi 600 token, lượt 10 gửi 3.300, trong đó 2.700 là các lượt cũ gửi lại. Tính theo giả định ở trên.
```

Đầu ra chỉ có $10 \times 200 = 2.000$ token. Hội thoại càng dài, phần gửi lại càng chiếm phần lớn chi phí. Đó là lý do các ứng dụng tóm tắt lịch sử cũ, xem [Context engineering](/#/lesson/app-06).

## Những chuyện code phải tự lo

**Giữ khóa API ở máy chủ.** Khóa API là tiền của bạn. Không đặt nó trong code chạy trên trình duyệt hay ứng dụng điện thoại, không commit lên git. Trình duyệt gọi máy chủ của bạn, máy chủ mới gọi API của nhà cung cấp. Lỡ lộ thì thu hồi khóa ngay.

**Xử lý giới hạn tốc độ và lỗi tạm thời.** Gửi quá nhiều yêu cầu, API trả lỗi 429. Máy chủ nhà cung cấp quá tải cũng trả lỗi. Chờ rồi thử lại với thời gian chờ tăng dần và có ngẫu nhiên, như bài [Retry, timeout và khôi phục lỗi](/#/lesson/hns-14) đã cho bạn thử.

**Đặt timeout.** Một lời gọi có thể treo. Không đặt giới hạn thời gian thì người dùng chờ mãi.

**Hiển thị dần (streaming).** Nhận và hiện từng cụm token ngay khi có, thay vì chờ cả câu trả lời. Tổng thời gian không đổi, nhưng người dùng thấy chữ đầu tiên sớm hơn nhiều.

> [!note] Học mà không tốn tiền
> Ollama chạy mô hình mở trọng số trên máy bạn và có API theo định dạng tương thích với OpenAI. Bạn có thể tập viết code gọi API, xử lý lỗi, streaming với một mô hình nhỏ trên laptop trước khi dùng API trả phí.

## Tự kiểm tra

**1.** Một sinh viên đặt khóa API trong file JavaScript của trang web để gọi thẳng mô hình từ trình duyệt. Vấn đề là gì?

> [!solution] Lời giải
> Ai mở trang web cũng xem được mã nguồn JavaScript, tức là đọc được khóa API và dùng nó tùy ý bằng tiền của bạn. Khóa phải nằm trên máy chủ, trình duyệt gọi máy chủ, máy chủ gọi API và có thể giới hạn mỗi người dùng được gọi bao nhiêu.

**2.** Câu trả lời trả về có lý do dừng là đã chạm `max_tokens`. Bạn làm gì?

> [!solution] Lời giải
> Câu trả lời bị cắt dở, không nên hiển thị như một câu trả lời hoàn chỉnh. Tùy trường hợp: tăng `max_tokens`, yêu cầu trả lời ngắn hơn trong prompt, hoặc nếu đầu ra là JSON thì coi như lỗi và gọi lại, vì JSON bị cắt sẽ không đọc được.

**3.** Với cùng giả định, lượt thứ 20 gửi bao nhiêu token đầu vào? Phần các lượt cũ chiếm bao nhiêu phần trăm?

> [!solution] Lời giải
> $500 + 300 \times 19 + 100 = 6.300$ token. Các lượt cũ là $300 \times 19 = 5.700$, khoảng 90% đầu vào của lượt đó.

> [!sources]
> - Anthropic, [Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), tài liệu trực tuyến, phần cấu trúc yêu cầu và phản hồi.
> - OpenAI, [Function calling guide](https://developers.openai.com/api/docs/guides/function-calling), tài liệu trực tuyến.
> - Marc Brooker, [Exponential Backoff And Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/), AWS Architecture Blog, 2015.
> - [Ollama](https://github.com/ollama/ollama), kho mã nguồn.
