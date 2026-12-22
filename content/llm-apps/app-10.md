---
id: app-10
title: Caching
format: lecture
---

Chatbot học vụ gửi kèm 20.000 token quy chế và hướng dẫn trong mọi lần gọi. Một trăm câu hỏi là một trăm lần trả tiền cho đúng 20.000 token giống hệt nhau. Bộ nhớ đệm (cache) là cách để không phải trả, hoặc không phải chờ, cho cùng một việc nhiều lần. Có hai loại: nhà cung cấp cache phần đầu prompt, và ứng dụng tự cache câu trả lời.

## Cache phần đầu prompt

Nhiều nhà cung cấp cho phép lưu lại kết quả xử lý phần đầu của prompt. Lần gọi sau có **phần đầu giống hệt từng ký tự** thì không phải xử lý lại phần đó, nhanh hơn và rẻ hơn.

Theo bảng giá của Anthropic tại thời điểm viết, với bộ nhớ đệm giữ trong 5 phút, ghi vào cache tốn 1,25 lần giá token vào thông thường, đọc từ cache tốn 0,1 lần. Mỗi lần đọc làm mới thời hạn mà không tốn thêm. Loại giữ 1 giờ ghi tốn 2 lần. Vài mô hình mới đọc cache còn rẻ hơn, 0,05 hoặc 0,025 lần, xem bảng giá hiện hành.

Tính tay với giá giả định 3 USD mỗi triệu token vào, phần đầu 20.000 token, 100 câu hỏi liên tiếp, mỗi câu cách nhau dưới 5 phút:

- **Không cache:** $100 \times 20.000 \times 3 / 1.000.000 = 6$ USD.
- **Có cache:** một lần ghi $20.000 \times 3{,}75 / 1.000.000 = 0{,}075$ USD, cộng 99 lần đọc $99 \times 20.000 \times 0{,}3 / 1.000.000 \approx 0{,}594$ USD. Tổng khoảng 0,67 USD.

Rẻ hơn gần 9 lần cho phần đầu prompt. Phần câu hỏi và câu trả lời vẫn tính giá thường.

![Ba đường chi phí cộng dồn theo số câu hỏi: cache hết hạn mỗi lần tới 7,50 USD, không cache 6,00 USD, cache trúng 0,67 USD](/images/fig/app/cache-cost.png "Chi phí cộng dồn của phần đầu 20.000 token với giá giả định 3 USD mỗi triệu token. Đường xanh lá là khi mỗi câu cách nhau 10 phút nên cache luôn hết hạn.")

## Điều kiện để cache trúng

- **Phần ổn định đặt trước, phần thay đổi đặt sau.** Hướng dẫn, mô tả công cụ, tài liệu cố định ở đầu. Câu hỏi, thời gian, thông tin người dùng ở cuối.
- **Không chèn thứ thay đổi vào đầu.** Một dòng "Bây giờ là 9 giờ 41" ở đầu prompt làm mọi lần gọi khác nhau từ ký tự đầu tiên, cache không bao giờ trúng.
- **Cache có hạn.** Không ai hỏi trong một khoảng thời gian thì cache hết hạn, lần sau phải ghi lại.

Mỗi nhà cung cấp có cách bật và độ dài tối thiểu riêng: có nơi tự động, có nơi phải đánh dấu chỗ muốn cache.

## Cache câu trả lời ở ứng dụng

Nếu nhiều sinh viên hỏi đúng câu "lịch thi học kỳ 1 khi nào", ứng dụng có thể lưu câu trả lời và trả lại ngay, không gọi mô hình.

- **Khóa cache** nên gồm câu hỏi đã chuẩn hóa và **phiên bản tài liệu**. Quy chế đổi thì cache cũ phải bỏ.
- **Cache theo nghĩa** (semantic cache) dùng embedding để coi các câu gần nghĩa là một. Rủi ro: "hạn nộp học phí kỳ 1" và "kỳ 2" có vector gần như trùng nhau, như bài [Embedding](/#/lesson/llm-04) đã cảnh báo. Đặt ngưỡng chặt và thử kỹ.
- **Không cache câu trả lời cá nhân.** Câu trả lời về điểm của sinh viên A không được trả cho sinh viên B.

## Tự kiểm tra

**1.** Một ứng dụng đặt câu "Hôm nay là ngày 21/12/2026" ở dòng đầu tiên của system prompt. Vì sao cache phần đầu prompt gần như không có tác dụng, và sửa thế nào?

> [!solution] Lời giải
> Cache chỉ trúng khi phần đầu prompt giống hệt. Dòng ngày tháng đổi mỗi ngày, nên mỗi ngày phần đầu khác đi, và nếu ghi cả giờ phút thì khác ở mọi lần gọi. Chuyển dòng ngày tháng xuống sau phần hướng dẫn và tài liệu cố định.

**2.** Với cùng các số như trong bài, nếu 100 câu hỏi rải rác, mỗi câu cách nhau 10 phút, cache có giúp không?

> [!solution] Lời giải
> Không, với bộ nhớ đệm 5 phút. Mỗi lần gọi cache đã hết hạn, phải ghi lại, tốn 1,25 lần giá thường thay vì 1 lần. Tổng thành $100 \times 0{,}075 = 7{,}5$ USD, đắt hơn không cache. Trường hợp này nên dùng loại cache giữ lâu hơn nếu có, hoặc không bật cache.

**3.** Vẫn 100 câu hỏi cách nhau 10 phút, nhưng dùng loại cache giữ 1 giờ, ghi tốn 2 lần, đọc 0,1 lần. Phần đầu 20.000 token tốn bao nhiêu?

> [!solution] Lời giải
> Một lần ghi: $20.000 \times 6 / 1.000.000 = 0{,}12$ USD. Mỗi lần đọc làm mới thời hạn 1 giờ, nên 99 câu sau đều trúng: $99 \times 0{,}006 \approx 0{,}594$ USD. Tổng khoảng 0,71 USD, gần bằng trường hợp câu hỏi dày và rẻ hơn hơn 8 lần so với không cache.

> [!sources]
> - Anthropic, [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), tài liệu trực tuyến, truy cập 23/12/2026.
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 29/9/2025.
