---
id: llm-15
title: Chatbot, ứng dụng LLM và agent
format: lecture
---

Ba sản phẩm cùng dùng một mô hình: một khung chat, một ứng dụng tóm tắt email, và Claude Code sửa code trong dự án của bạn. Chúng khác nhau ở đâu? Bài cuối của khóa LLM trả lời câu đó, và mở đường sang ba khóa tiếp theo.

## Một nhiệm vụ, ba cách làm

Nhiệm vụ: tổng hợp doanh thu tháng 11 từ ba file CSV của ba chi nhánh, viết báo cáo ngắn.

**Chatbot.** Bạn mở từng file, dán nội dung vào khung chat, hỏi "tổng doanh thu là bao nhiêu, viết giúp mình báo cáo". Mô hình cộng nhẩm và viết. Bạn tự kiểm tra con số, tự lưu báo cáo. Con người làm mọi bước, mô hình chỉ viết.

**Ứng dụng LLM.** Một chương trình đọc ba file, tính tổng bằng code, rồi gọi mô hình một lần với các con số đã tính để viết phần nhận xét theo mẫu, và lưu báo cáo vào đúng thư mục. Các bước do lập trình viên viết sẵn. Mô hình làm đúng một việc nó giỏi: viết văn bản từ dữ liệu.

**Agent.** Bạn giao việc bằng một câu. Agent tự liệt kê thư mục, tự tìm file nào là tháng 11, tự đọc, tự tính bằng công cụ chạy code, tự viết và lưu báo cáo. Nó tự quyết bước tiếp theo dựa trên những gì nhìn thấy, như trong bài [AI Agent là gì](/#/lesson/agt-01).

## So sánh

| | Chatbot | Ứng dụng LLM | Agent |
|---|---|---|---|
| Ai quyết các bước | người dùng | lập trình viên, viết sẵn | mô hình, trong lúc chạy |
| Mô hình được gọi | mỗi lượt chat | thường một vài lần, cố định | nhiều lần, trong vòng lặp |
| Dùng công cụ | tùy sản phẩm | có, do code gọi | có, do mô hình chọn |
| Độ ổn định | tùy người dùng | cao nhất | thấp hơn, cần kiểm soát |
| Hợp với | hỏi đáp, nghĩ cùng | việc lặp lại, quy trình rõ | việc nhiều bước, khó biết trước |

Ranh giới không cứng. Một chatbot có tìm web và chạy code đã mang nhiều tính chất của agent. Một ứng dụng có thể chứa một bước agent nhỏ bên trong. Câu hỏi hữu ích không phải "cái này gọi là gì", mà là **ai quyết bước tiếp theo**, và việc đó có cần như vậy không.

## Phần mô hình, phần phần mềm

Qua cả khóa, một ý lặp lại: mô hình chỉ đọc văn bản và viết tiếp văn bản. Mọi thứ khác là phần mềm bao quanh:

```stack
Agent | vòng lặp, công cụ, quyền, kiểm tra kết quả
Ứng dụng LLM | lắp prompt, gọi công cụ, kiểm tra đầu ra, lưu kết quả
*Mô hình | đọc token, viết token
caption: Mỗi tầng thêm phần mềm quanh cùng một mô hình.
```

Hiểu điều này giúp bạn biết khi một sản phẩm làm tốt hay tệ, nên hỏi "mô hình kém" hay "phần mềm bao quanh kém". Rất thường là câu thứ hai.

## Đi tiếp

- Muốn xây ứng dụng quanh mô hình: khóa Xây ứng dụng với LLM, bắt đầu từ bài [Gọi mô hình qua API](/#/lesson/app-01).
- Muốn hiểu agent từ phía người dùng và người thiết kế: khóa AI Agent, bắt đầu từ bài [AI Agent là gì](/#/lesson/agt-01).
- Muốn hiểu bên trong một agent, bộ phận nào làm gì: khóa Agent Harness, bắt đầu từ bài [Model, agent, harness và những thứ hay bị gọi lẫn](/#/lesson/hns-01).

## Tự kiểm tra

**1.** Một trang web cho sinh viên dán đoạn văn tiếng Anh và nhận bản dịch tiếng Việt kèm danh sách từ mới. Đó là chatbot, ứng dụng LLM hay agent?

> [!solution] Lời giải
> Ứng dụng LLM. Các bước cố định do lập trình viên viết: nhận văn bản, gọi mô hình với một prompt có sẵn, hiển thị kết quả theo mẫu. Mô hình không tự quyết bước nào.

**2.** Vì sao trong cách làm "ứng dụng LLM" ở trên, tổng doanh thu được tính bằng code chứ không nhờ mô hình?

> [!solution] Lời giải
> Code cộng số chính xác mọi lần, nhanh và không tốn token. Mô hình có thể cộng sai, như bài [Giới hạn của LLM](/#/lesson/llm-14) đã nói. Để mô hình làm phần nó giỏi là viết nhận xét, còn phần cần chính xác tuyệt đối giao cho code.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
> - Yao và cộng sự, [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), ICLR 2023.
