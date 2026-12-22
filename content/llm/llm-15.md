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

```sequence
actors: Code, Mô hình
Code: đọc ba file tháng 11
Code: cộng bằng code, được 79,95 triệu
Code -> Mô hình: viết nhận xét từ các con số này
Mô hình --> Code: đoạn nhận xét
Code: lưu báo cáo vào thư mục reports
caption: Ứng dụng LLM: mọi bước viết sẵn, mô hình được gọi một lần.
```

**Agent.** Bạn giao việc bằng một câu. Agent tự liệt kê thư mục, tự tìm file nào là tháng 11, tự đọc, tự tính, tự viết và lưu báo cáo. Nó tự quyết bước tiếp theo dựa trên những gì nhìn thấy, như trong bài [AI Agent là gì](/#/lesson/agt-01).

```sequence
actors: Mô hình, Harness
Mô hình -> Harness: liệt kê thư mục data
Harness --> Mô hình: bốn file, một file là tháng 10
Mô hình -> Harness: đọc từng file
Harness --> Mô hình: nội dung file
Mô hình: tự chọn bước tiếp theo, lặp lại
Mô hình -> Harness: ghi báo cáo
Harness: tự cộng lại từ dữ liệu gốc để kiểm tra
caption: Agent: sau mỗi kết quả, mô hình quyết bước tiếp theo; harness chạy công cụ và kiểm tra.
```

Trong mô phỏng ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02), agent với harness đầy đủ làm xong việc này sau 10 lượt gọi mô hình, gửi vào tổng cộng 28.480 token. Ứng dụng LLM chỉ gọi một lần. Đổi lại, agent cùng harness xử lý được những tình huống không ai viết sẵn, như một file tháng 10 lẫn trong thư mục hay một lần đọc file bị quá thời gian.

## So sánh

- **Chatbot.** Người dùng quyết các bước. Mô hình được gọi mỗi lượt chat, công cụ tùy sản phẩm, độ ổn định tùy người dùng. Hợp với hỏi đáp, nghĩ cùng.
- **Ứng dụng LLM.** Lập trình viên quyết các bước, viết sẵn. Mô hình được gọi một vài lần cố định, công cụ do code gọi. Ổn định nhất. Hợp với việc lặp lại, quy trình rõ.
- **Agent.** Mô hình quyết các bước trong lúc chạy. Mô hình được gọi nhiều lần trong vòng lặp và tự chọn công cụ. Kém ổn định hơn, cần kiểm soát. Hợp với việc nhiều bước, khó biết trước.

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

**3.** Với giá giả định của khóa, 3 USD mỗi triệu token vào, 28.480 token vào của agent tốn bao nhiêu? Nếu ứng dụng LLM gửi một prompt 1.500 token thì chênh bao nhiêu lần?

> [!solution] Lời giải
> $28.480 \times 3 / 1.000.000 \approx 0{,}085$ USD cho phần đầu vào. Ứng dụng: $1.500 \times 3 / 1.000.000 = 0{,}0045$ USD. Chênh $28.480 / 1.500 \approx 19$ lần (1.500 token là giả định của câu hỏi). Với việc quy trình rõ, chạy hằng ngày, khoản chênh đó cộng dồn; agent đáng giá khi các bước thật sự khó viết sẵn.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
> - Yao và cộng sự, [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), ICLR 2023.
