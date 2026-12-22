---
id: app-06
title: Context engineering
format: lecture
---

Prompt engineering lo câu chữ của hướng dẫn. Nhưng trong một ứng dụng thật, hướng dẫn chỉ là một phần nhỏ của những gì gửi cho mô hình. Phần lớn là tài liệu tìm được, lịch sử hội thoại, kết quả công cụ, thông tin người dùng. Chọn đúng những thứ đó cho mỗi lần gọi gọi là **context engineering**. Anthropic mô tả nó là việc tìm ra tập token nhỏ nhất mà giàu thông tin nhất để mô hình làm đúng việc.

## Một lần gọi của chatbot học vụ

Xếp theo mức thay đổi, từ ổn định nhất:

- **Hiếm khi đổi.** Hướng dẫn hệ thống do người làm ứng dụng viết, mô tả công cụ do code khai báo.
- **Đổi theo người dùng.** Thông tin sinh viên như khoa, năm học, lấy từ hệ thống đăng nhập.
- **Đổi theo câu hỏi.** Đoạn quy chế liên quan, lấy bằng tìm kiếm, xem [RAG](/#/lesson/app-08).
- **Đổi mỗi lượt.** Lịch sử hội thoại và câu hỏi hiện tại.

Mỗi thành phần là một quyết định: đưa vào bao nhiêu, cắt chỗ nào, đặt ở đâu.

## Bốn nguyên tắc

**Ít mà đúng.** Năm đoạn quy chế liên quan tốt hơn cả cuốn quy chế. Thông tin thừa không chỉ tốn tiền mà còn làm mô hình dễ bỏ sót, như bài [Context window](/#/lesson/llm-09) đã nói.

**Lấy đúng lúc cần.** Thay vì nhồi sẵn mọi thứ có thể cần, cho mô hình công cụ để tự lấy thêm khi cần. Anthropic gọi cách này là lấy ngữ cảnh "vừa đúng lúc" (just in time).

**Dọn những gì đã cũ.** Kết quả một lần tra cứu từ mười lượt trước có thể không còn cần. Lịch sử dài có thể thay bằng bản tóm tắt những gì đã thống nhất.

**Sắp xếp có chủ đích.** Phần ổn định như hướng dẫn và mô tả công cụ đặt đầu, để tận dụng bộ nhớ đệm, xem [Caching](/#/lesson/app-10). Phần thay đổi theo lượt đặt sau. Câu hỏi đặt cuối, sau tài liệu.

## Thử một ngân sách

Cửa sổ dư dả không có nghĩa là nên dùng hết. Một cách làm: đặt ngân sách cho từng phần rồi đo xem cắt bớt có làm kết quả kém đi không.

| Phần | Ngân sách |
|---|---|
| Hướng dẫn và công cụ | 1.500 token |
| Thông tin sinh viên | 100 token |
| Đoạn quy chế, tối đa 5 đoạn | 2.500 token |
| Tóm tắt lịch sử và 3 lượt gần nhất | 1.500 token |
| Câu hỏi | 100 token |

Tổng khoảng 5.700 token mỗi lần gọi, bất kể cuộc trò chuyện dài bao nhiêu. So với gửi lại toàn bộ lịch sử như bài [Gọi mô hình qua API](/#/lesson/app-01), chi phí không còn tăng dần theo số lượt.

![Hai đường token đầu vào theo lượt: gửi lại toàn bộ tăng đều tới 11.800 ở lượt 20, có ngân sách dừng ở 5.700 từ lượt 5](/images/fig/app/budget-tokens.png "Token đầu vào mỗi lượt theo bảng ngân sách trên, giả định mỗi lượt cũ dài 400 token. Hai đường trùng nhau tới lượt 4.")

Tính tay với giả định mỗi lượt cũ, gồm câu hỏi và trả lời, dài 400 token. Các phần cố định cộng lại $1.500 + 100 + 2.500 + 100 = 4.200$ token. Ở lượt 20 có 19 lượt cũ:

- Gửi lại toàn bộ: $4.200 + 19 \times 400 = 11.800$ token.
- Có ngân sách: lịch sử bị chặn ở 1.500, còn $4.200 + 1.500 = 5.700$ token.

Ngân sách bắt đầu có tác dụng từ lượt 5, khi 4 lượt cũ dài 1.600 token, vượt 1.500. Cộng cả 20 lượt, cách thứ nhất tốn 160.000 token, cách thứ hai 110.400.

Với agent chạy nhiều bước, những kỹ thuật này phức tạp hơn: tóm tắt giữa chừng, ghi chú ra file, giao việc đọc nhiều cho agent con. Xem [Lắp prompt](/#/lesson/hns-05) và [Context và compaction](/#/lesson/hns-06).

## Tự kiểm tra

**1.** Chatbot đưa vào 20 đoạn quy chế cho mỗi câu hỏi "để chắc chắn không sót". Nêu hai vấn đề của cách này.

> [!solution] Lời giải
> Tốn tiền và chậm hơn, vì mỗi lần gọi phải trả cho cả 20 đoạn. Và mô hình dễ bị nhiễu: đoạn đúng có thể nằm lọt giữa nhiều đoạn gần giống, dễ bị bỏ sót hoặc nhầm sang quy định của trường hợp khác.

**2.** Vì sao nên đặt thông tin sinh viên sau hướng dẫn hệ thống, không đặt trước?

> [!solution] Lời giải
> Hướng dẫn hệ thống giống nhau cho mọi người dùng, còn thông tin sinh viên khác nhau. Đặt phần giống nhau ở đầu thì phần đầu prompt giống hệt nhau giữa các người dùng, tận dụng được bộ nhớ đệm của nhà cung cấp.

**3.** Nếu mỗi lượt cũ dài 600 token thay vì 400, ở lượt 20 mỗi cách tốn bao nhiêu token đầu vào?

> [!solution] Lời giải
> Gửi lại toàn bộ: $4.200 + 19 \times 600 = 15.600$ token. Có ngân sách vẫn là 5.700, vì lịch sử bị chặn ở 1.500. Lượt càng dài thì cách gửi lại toàn bộ càng đắt, còn ngân sách giữ chi phí mỗi lượt cố định. Đổi lại, bản tóm tắt phải giữ được những gì đã thống nhất.

> [!sources]
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 29/9/2025.
> - Liu và cộng sự, [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172), TACL 2024.
