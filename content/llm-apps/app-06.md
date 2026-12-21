---
id: app-06
title: Context engineering
format: lecture
---

Prompt engineering lo câu chữ của hướng dẫn. Nhưng trong một ứng dụng thật, hướng dẫn chỉ là một phần nhỏ của những gì gửi cho mô hình. Phần lớn là tài liệu tìm được, lịch sử hội thoại, kết quả công cụ, thông tin người dùng. Chọn đúng những thứ đó cho mỗi lần gọi gọi là **context engineering**. Anthropic mô tả nó là việc tìm ra tập token nhỏ nhất mà giàu thông tin nhất để mô hình làm đúng việc.

## Một lần gọi của chatbot học vụ

| Thành phần | Nguồn | Khi nào thay đổi |
|---|---|---|
| Hướng dẫn hệ thống | người làm ứng dụng viết | hiếm khi |
| Mô tả công cụ | code khai báo | hiếm khi |
| Thông tin sinh viên: khoa, năm học | hệ thống đăng nhập | mỗi người dùng |
| Đoạn quy chế liên quan | tìm kiếm, xem [RAG](/#/lesson/app-08) | mỗi câu hỏi |
| Lịch sử hội thoại | các lượt trước | mỗi lượt |
| Câu hỏi hiện tại | người dùng | mỗi lượt |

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

Với agent chạy nhiều bước, những kỹ thuật này phức tạp hơn: tóm tắt giữa chừng, ghi chú ra file, giao việc đọc nhiều cho agent con. Xem [Lắp prompt](/#/lesson/hns-05) và [Context và compaction](/#/lesson/hns-06).

## Tự kiểm tra

**1.** Chatbot đưa vào 20 đoạn quy chế cho mỗi câu hỏi "để chắc chắn không sót". Nêu hai vấn đề của cách này.

> [!solution] Lời giải
> Tốn tiền và chậm hơn, vì mỗi lần gọi phải trả cho cả 20 đoạn. Và mô hình dễ bị nhiễu: đoạn đúng có thể nằm lọt giữa nhiều đoạn gần giống, dễ bị bỏ sót hoặc nhầm sang quy định của trường hợp khác.

**2.** Vì sao nên đặt thông tin sinh viên sau hướng dẫn hệ thống, không đặt trước?

> [!solution] Lời giải
> Hướng dẫn hệ thống giống nhau cho mọi người dùng, còn thông tin sinh viên khác nhau. Đặt phần giống nhau ở đầu thì phần đầu prompt giống hệt nhau giữa các người dùng, tận dụng được bộ nhớ đệm của nhà cung cấp.

> [!sources]
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 29/9/2025.
> - Liu và cộng sự, [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172), TACL 2024.
