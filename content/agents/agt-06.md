---
id: agt-06
title: Workflow hay agent
format: lecture
---

Nhóm bạn được giao làm hệ thống tự động trả lời email hỏi về lịch thi của phòng đào tạo. Một bạn đề xuất làm agent: cho mô hình hộp thư, công cụ tra lịch, tự xử lý. Một bạn khác đề xuất workflow: code đọc email, mô hình phân loại câu hỏi, code tra lịch, mô hình viết thư trả lời. Cả hai đều chạy được. Câu hỏi là cái nào hợp hơn.

## Nhắc lại hai khái niệm

Theo cách phân biệt của Anthropic, trong **workflow** mô hình và công cụ được điều phối theo những đường đi viết sẵn bằng code. Trong **agent**, mô hình tự quyết đường đi và tự chọn công cụ. Bài [AI Agent là gì](/#/lesson/agt-01) dùng câu hỏi "ai quyết định bước tiếp theo?" để phân biệt hai loại.

Lời khuyên của chính Anthropic trong cùng bài viết: tìm giải pháp đơn giản nhất có thể, chỉ tăng độ phức tạp khi cần. Nhiều khi một lần gọi mô hình với prompt tốt và vài ví dụ đã đủ.

## Chọn bằng bốn câu hỏi

- **Biết trước các bước không?** Biết, lần nào cũng giống nhau: workflow. Không, phụ thuộc vào thứ chỉ thấy khi đang làm: agent.
- **Sai thì hậu quả thế nào?** Nặng, cần kiểm soát chặt: workflow. Nhẹ, dễ phát hiện và sửa: agent được.
- **Cần nhanh và rẻ không?** Cần, chạy hàng nghìn lần mỗi ngày: workflow. Chấp nhận chậm và tốn hơn để đổi lấy linh hoạt: agent.
- **Có cách kiểm tra kết quả không?** Workflow có hay không đều được. Agent nên có, vì đường đi khó đoán.

Với hệ thống trả lời lịch thi: câu hỏi chỉ có vài loại, các bước giống nhau, trả lời sai giờ thi là chuyện nghiêm trọng, số email lớn. Workflow thắng rõ. Agent chỉ đáng cân nhắc nếu câu hỏi rất đa dạng, cần tra nhiều hệ thống theo những cách không đoán trước.

## Một nhiệm vụ, hai cách làm

Nhiệm vụ doanh thu tháng 11 có thể làm theo cả hai cách:

- **Workflow**: code lọc file theo tên tháng, đọc và cộng, mô hình chỉ viết vài câu nhận xét, code ghi file và kiểm tra. Nhanh, rẻ, gần như không sai được. Nhưng nếu tháng sau file đổi tên hay đổi định dạng, code phải sửa.
- **Agent**: mô hình tự liệt kê, tự đọc, tự quyết. Linh hoạt khi dữ liệu thay đổi, nhưng có thể đọc nhầm file tháng 10, ghi nhầm chỗ, như trong mô phỏng ở bài [Agent loop](/#/lesson/agt-02).

![Hai bảng nhỏ: lượt gọi mô hình 1 so với 10, token gửi vào 1.500 so với 28.480](/images/fig/harness/workflow-agent.png "Nhiệm vụ doanh thu tháng 11 làm theo hai cách. Số của agent lấy từ lần chạy trong mô phỏng; 1.500 token của workflow là giả định.")

Tính tay với giá giả định 3 USD mỗi triệu token vào: agent tốn khoảng $28.480 \times 3 / 1.000.000 \approx 0{,}085$ USD mỗi lần, workflow $0{,}0045$ USD. Báo cáo tháng chạy 12 lần một năm thì chênh chưa tới 1 USD, chi phí không phải lý do chọn. Nhưng một việc chạy 1.000 lần mỗi ngày thì chênh khoảng 80 USD mỗi ngày.

Trong thực tế, cách hay gặp nhất là **lai**: workflow là khung chính, chỉ một vài bước giao cho mô hình tự xoay xở, ví dụ bước "xử lý file có định dạng lạ". Bài [Chia nhỏ nhiệm vụ và điều phối workflow](/#/lesson/hns-08) đi vào cách chia.

## Những ví dụ quen thuộc

| Hệ thống | Hợp với |
|---|---|
| Chatbot trả lời quy chế của trường dựa trên tài liệu | một lần gọi kèm tìm tài liệu (RAG) |
| Phân loại và chuyển email hỗ trợ tới đúng phòng | workflow |
| Báo cáo doanh thu hàng tháng, định dạng cố định | workflow, thậm chí chỉ một script |
| Sửa một lỗi trong kho mã lạ | agent |
| Nghiên cứu một chủ đề mới từ nhiều nguồn | agent |

> [!note] Không phải tiến hóa một chiều
> Workflow không phải "agent chưa đủ trình". Với nhiệm vụ có cấu trúc rõ, workflow thường tốt hơn agent về mọi mặt: chi phí, tốc độ, độ tin cậy, khả năng giải thích. Chọn agent khi sự linh hoạt thật sự cần thiết, không phải vì nó nghe hiện đại hơn.

## Tự kiểm tra

**1.** Hệ thống tạo phiếu điểm PDF cho 2.000 sinh viên mỗi học kỳ từ cơ sở dữ liệu điểm. Workflow hay agent?

> [!solution] Lời giải
> Workflow, và có lẽ không cần mô hình ngôn ngữ ở bước nào. Các bước cố định, sai là nghiêm trọng, số lượng lớn. Một script lấy dữ liệu và điền mẫu là đủ.

**2.** Bạn muốn một trợ lý giúp giảng viên tìm và tóm tắt các bài báo liên quan tới đề tài của từng sinh viên, mỗi đề tài một khác. Workflow hay agent?

> [!solution] Lời giải
> Nghiêng về agent: không biết trước cần tìm bao nhiêu lần, đọc bài nào, theo hướng nào. Hậu quả của một bản tóm tắt chưa hoàn hảo là nhẹ vì giảng viên sẽ đọc lại. Nên kèm nguồn để kiểm tra.

**3.** Vì sao "bắt đầu từ cách đơn giản nhất" là lời khuyên tốt ngay cả khi bạn nghĩ cuối cùng sẽ cần agent?

> [!solution] Lời giải
> Cách đơn giản cho bạn một mốc để so sánh và một bộ ví dụ để đánh giá. Nhiều khi nó đã đủ tốt. Nếu chưa đủ, bạn biết chính xác nó hỏng ở đâu, từ đó biết chỗ nào thật sự cần mô hình tự quyết.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
