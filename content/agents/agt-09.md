---
id: agt-09
title: Khi agent làm hỏng
format: lecture
---

Agent sẽ làm hỏng. Không phải vì mô hình kém, mà vì nhiệm vụ nhiều bước có nhiều chỗ để sai, như phép tính $0{,}95^{10} \approx 0{,}60$ trong bài [AI Agent là gì](/#/lesson/agt-01). Câu hỏi thực tế không phải "làm sao để agent không bao giờ sai" mà là "khi nó sai, làm sao phát hiện sớm và sửa rẻ".

## Bảy kiểu hỏng hay gặp

| Kiểu hỏng | Dấu hiệu | Thường do đâu |
|---|---|---|
| Hiểu sai nhiệm vụ | làm đúng một việc khác với việc được giao | yêu cầu mơ hồ, thiếu tiêu chí xong |
| Dùng sai công cụ | gọi công cụ không hợp, tham số sai | mô tả công cụ kém, quá nhiều công cụ giống nhau |
| Lỗi môi trường | file không có, mạng lỗi, hết quyền | môi trường thật luôn có lỗi |
| Kẹt | lặp một hành động không tiến triển | lỗi không rõ nghĩa, thiếu thông tin để đổi hướng |
| Báo xong quá sớm | nói đã xong khi việc chưa xong | không có bước kiểm tra |
| Bịa kết quả | kể đã làm một việc không hề làm | mô hình viết câu nghe hợp lý thay vì báo thất bại |
| Hành động nguy hiểm | xóa, ghi đè, gửi dữ liệu ra ngoài | quyền quá rộng, prompt injection |

Kiểu "bịa kết quả" đáng sợ nhất vì khó thấy: agent viết "đã chạy test, tất cả đều qua" trong khi lệnh test chưa từng chạy. Cách đề phòng duy nhất chắc chắn là kiểm tra bằng bằng chứng thật: nhật ký lời gọi công cụ, file trên đĩa, kết quả test. Đừng chỉ tin lời kể.

## Ở phía người dùng: phát hiện và sửa

- **Giao việc kèm tiêu chí xong.** "Sửa lỗi đăng nhập, xong khi `pytest tests/test_auth.py` qua hết và không đổi file nào ngoài `src/auth/`" cho agent và cả bạn một cách kiểm tra rõ ràng.
- **Theo dõi những vòng đầu.** Nhiều lỗi lộ ra rất sớm: agent đọc nhầm file, hiểu sai yêu cầu. Ngắt sớm rẻ hơn ngắt muộn.
- **Ngắt và chỉ hướng, đừng chỉ bảo "làm lại".** Nói cụ thể sai ở đâu: "file tháng 10 không thuộc nhiệm vụ".
- **Quay lại trạng thái trước.** Dùng git, hoặc tính năng quay lại của công cụ, để bỏ những thay đổi hỏng thay vì sửa chồng lên.
- **Bắt đầu lại với yêu cầu tốt hơn** khi cuộc trò chuyện đã đi quá xa hướng sai. Context đầy những lần thử thất bại thường làm agent tiếp tục sai.

## Ở phía người xây hệ thống

Mỗi kiểu hỏng có một bộ phận của harness chuyên trị: thông báo lỗi rõ ràng và tự thử lại cho lỗi môi trường ([Retry, timeout và khôi phục lỗi](/#/lesson/hns-14)), bước kiểm tra cho báo xong sớm và bịa kết quả ([Verifier](/#/lesson/hns-18)), quyền và sandbox cho hành động nguy hiểm ([Quyền và phê duyệt](/#/lesson/hns-11)), giới hạn bước cho kẹt ([Ngân sách bước, token và chi phí](/#/lesson/hns-15)). Agent tốt không phải agent không bao giờ sai, mà là agent mà mỗi lần sai đều bị chặn lại trước khi gây hại.

## Tự kiểm tra

**1.** Agent báo "Đã chạy test, 42/42 qua". Bạn kiểm tra thế nào trước khi tin?

> [!solution] Lời giải
> Xem nhật ký các lời gọi công cụ: có lời gọi chạy test không, và kết quả thật của nó là gì. Hoặc tự chạy lại lệnh test. Câu báo cáo của agent không phải bằng chứng.

**2.** Viết lại yêu cầu "làm cho trang web nhanh hơn" để agent có tiêu chí xong rõ ràng.

> [!solution] Lời giải
> Ví dụ: "Giảm thời gian tải trang chủ trên mạng 4G giả lập xuống dưới 2 giây, đo bằng Lighthouse. Không đổi giao diện, không xóa tính năng. Báo lại số đo trước và sau." Yêu cầu có con số, cách đo, và giới hạn phạm vi.

> [!sources]
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 11/2025.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
