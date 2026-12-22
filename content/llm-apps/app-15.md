---
id: app-15
title: Một lần gọi, RAG hay agent
format: lecture
---

Bài cuối của khóa ghép mọi thứ lại thành một câu hỏi thiết kế: với một bài toán cụ thể, bạn cần đến mức nào? Một lần gọi mô hình, thêm tài liệu, thêm công cụ, hay cả một agent? Lời khuyên của Anthropic khi xây hệ thống agent cũng là lời khuyên ở đây: tìm giải pháp đơn giản nhất có thể, chỉ thêm phức tạp khi cần.

## Một chiếc thang

```pipeline
Một lần gọi | prompt tốt, đầu ra có cấu trúc
Thêm tài liệu | RAG hoặc đưa cả tài liệu vào
Thêm công cụ | tra cứu, tính toán, ghi dữ liệu
Workflow | các bước cố định do code điều khiển
*Agent | mô hình tự quyết bước tiếp theo
caption: Leo từng bậc. Dừng ở bậc thấp nhất giải được bài toán.
```

Mỗi bậc thêm khả năng nhưng cũng thêm chi phí, độ trễ, chỗ để hỏng và việc phải kiểm tra.

## Tính tay: chỗ để hỏng nhân lên theo số bước

Giả sử mỗi bước đúng với xác suất 95%, độc lập, không có kiểm tra hay thử lại. Một chuỗi $n$ bước đúng cả khi mọi bước đều đúng: $0{,}95^n$. Với 5 bước là $0{,}95^5 \approx 0{,}77$.

Trong mô phỏng ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02), agent làm báo cáo doanh thu tháng 11 mất 10 lượt gọi mô hình:

![Hai đường xác suất cả chuỗi đúng giảm theo số bước; ở 10 bước là 0,90 với 99% mỗi bước và 0,60 với 95% mỗi bước](/images/fig/app/chain-success.png "Xác suất cả chuỗi đúng nếu mỗi bước đúng 99% hoặc 95%, độc lập, không kiểm tra lại. Vạch đứng là 10 lượt của agent làm báo cáo doanh thu trong mô phỏng của khóa Harness.")

Ở 95% mỗi bước, 10 bước chỉ còn $0{,}95^{10} \approx 0{,}60$. Trong mô phỏng, harness đầy đủ vẫn ra báo cáo đúng 79,95 triệu nhờ kiểm tra kết quả và thử lại lần đọc bị quá thời gian. Đó chính là phần việc phải xây thêm khi leo lên bậc cao.

## Ba câu hỏi để chọn bậc

1. **Mô hình có cần thông tin nó không có không?** Có thì cần tài liệu hoặc công cụ tra cứu. Tài liệu nhỏ, ít đổi: đưa cả vào. Tài liệu lớn hoặc hay đổi: RAG.
2. **Có cần làm gì ngoài viết văn bản không?** Tính toán chính xác, đọc dữ liệu sống, ghi vào hệ thống: cần công cụ.
3. **Các bước có biết trước không?** Biết trước: workflow do code điều khiển. Chỉ biết khi đang làm: agent. Xem [Workflow hay agent](/#/lesson/agt-06).

## Sáu bài toán

- **Dịch thông báo của trường sang tiếng Anh:** một lần gọi, vì đủ thông tin trong đầu vào.
- **Phân loại email đến thành 5 loại:** một lần gọi, đầu ra có cấu trúc, vì việc một bước và cần JSON cho code.
- **Hỏi đáp quy chế 300 trang:** RAG, vì tài liệu lớn và cần trích đúng điều khoản.
- **"Còn bao nhiêu tín chỉ nữa thì em tốt nghiệp?":** công cụ, vì cần dữ liệu của chính sinh viên đó và tính chính xác.
- **Báo cáo tuần: lấy số liệu, tính, viết, gửi:** workflow, vì các bước cố định mỗi tuần.
- **Sửa một lỗi trong kho mã chưa biết nằm ở đâu:** agent, vì phải tìm, đọc, thử, sửa, và bước sau tùy bước trước.

## Những dấu hiệu bạn đang leo quá cao

- Agent luôn đi đúng một chuỗi bước giống nhau mỗi lần: nên là workflow.
- RAG cho một tài liệu 10 trang: đưa cả tài liệu vào prompt đơn giản hơn.
- Dùng mô hình để cộng số hay so ngày tháng: dùng code.

## Đi tiếp

Khóa AI Agent, bắt đầu từ bài [AI Agent là gì](/#/lesson/agt-01), đi sâu vào bậc cao nhất từ phía người dùng và người thiết kế. Khóa Agent Harness, bắt đầu từ bài [Model, agent, harness và những thứ hay bị gọi lẫn](/#/lesson/hns-01), mở phần mềm bao quanh agent ra từng bộ phận.

## Tự kiểm tra

**1.** Chọn bậc cho bài toán: "Mỗi khi có sinh viên nộp đơn phúc khảo qua form, kiểm tra đơn đủ thông tin chưa, nếu thiếu thì gửi email nhắc theo mẫu."

> [!solution] Lời giải
> Workflow, với một bước gọi mô hình có đầu ra có cấu trúc. Code nhận đơn, gọi mô hình một lần để kiểm tra các trường và trả về JSON những gì còn thiếu, rồi code gửi email theo mẫu. Các bước cố định, không cần agent. Phần kiểm tra trường bắt buộc có khi còn làm được hoàn toàn bằng code.

**2.** Một nhóm dựng agent có 15 công cụ cho chatbot hỏi đáp lịch thi. Log cho thấy agent luôn gọi đúng một công cụ `tra_lich_thi` rồi trả lời. Bạn đề xuất gì?

> [!solution] Lời giải
> Bỏ agent. Code gọi thẳng `tra_lich_thi` với thông tin sinh viên, đưa kết quả cho mô hình một lần để viết câu trả lời. Nhanh hơn, rẻ hơn, ít chỗ hỏng hơn, và 14 công cụ thừa không còn làm mô hình phân tâm.

**3.** Với cùng giả định độc lập, so một workflow 4 bước cố định với một agent trung bình 12 bước, mỗi bước đều đúng 98%. Xác suất cả chuỗi đúng của mỗi cách là bao nhiêu?

> [!solution] Lời giải
> Workflow: $0{,}98^4 \approx 0{,}92$. Agent: $0{,}98^{12} \approx 0{,}78$. Nếu bài toán làm được bằng 4 bước cố định thì workflow vừa ít chỗ hỏng hơn vừa dễ kiểm tra từng bước hơn.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
> - Lewis và cộng sự, [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), NeurIPS 2020.
