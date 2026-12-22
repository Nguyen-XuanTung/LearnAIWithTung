---
id: agt-03
title: Công cụ và quan sát
format: lecture
---

Một mô hình không có công cụ giống một người rất giỏi bị nhốt trong phòng kín: chỉ trả lời được bằng những gì đã có trong đầu. Công cụ là tay và mắt của agent. Tay để làm thay đổi thế giới, mắt để thấy thế giới đã thay đổi ra sao. Bài này nói về hai thứ đó: agent làm được gì, và nó nhìn thấy được gì.

## Năm nhóm công cụ

- **Đọc:** tìm kiếm web, đọc file, truy vấn cơ sở dữ liệu. Rủi ro thấp, trừ khi đọc phải dữ liệu nhạy cảm hoặc nội dung độc hại.
- **Ghi, tác động:** sửa file, gửi tin nhắn, tạo đơn hàng. Rủi ro cao hơn, có thể không đảo ngược được.
- **Tính toán:** chạy code Python, máy tính. Rủi ro trung bình, tùy code chạy ở đâu.
- **Tương tác giao diện:** điều khiển trình duyệt, bấm và gõ trên màn hình. Rủi ro cao, chậm, dễ nhầm.
- **Giao việc:** gọi một agent khác. Tốn kém, khó theo dõi.

## Ít công cụ tổng quát hay nhiều công cụ chuyên biệt

Claude Code cho mô hình cả một terminal (`bash`) lẫn những công cụ hẹp như đọc file, sửa file, tìm trong mã. Hai cách có ưu nhược ngược nhau:

- **Công cụ tổng quát** như `bash`: làm được gần như mọi thứ, mô hình đã quen dùng terminal từ dữ liệu huấn luyện. Nhưng khó kiểm soát: chặn được lệnh nguy hiểm nào là chuyện không đơn giản.
- **Công cụ chuyên biệt** như `read_csv(path)`: dễ kiểm tra tham số, dễ đặt quyền, kết quả gọn. Nhưng mỗi việc mới cần thêm một công cụ, và quá nhiều công cụ làm mô hình chọn nhầm.

Với nhiệm vụ có rủi ro, ưu tiên công cụ hẹp. Với nhiệm vụ khám phá trong một môi trường cách ly, công cụ tổng quát cho agent nhiều tự do hơn.

## Quan sát: agent chỉ giỏi bằng những gì nó thấy

Kết quả công cụ là *quan sát* của agent. Cùng một lỗi test, hai cách báo cho hai kết quả rất khác:

```text
Cách 1:  1 test failed.

Cách 2:  test_total_revenue FAILED
         expected 79950000, got 110950000
         report.py:42  total = sum(f.total for f in files)
```

Với cách 1, agent phải đoán. Với cách 2, nó thấy ngay con số sai và dòng code liên quan.

Hai con số đó lấy từ nhiệm vụ mẫu của khóa. Ba file tháng 11 cộng lại $28{,}5 + 13{,}5 + 37{,}95 = 79{,}95$ triệu. Code đã cộng thêm file Hà Nội tháng 10, 31 triệu, thành $79{,}95 + 31 = 110{,}95$ triệu. Nhìn theo chi nhánh, chỗ sai lộ ra ngay:

![Hai cột cho mỗi chi nhánh: báo cáo và số tính lại; Hà Nội 59,5 so với 28,5, Đà Nẵng và TP.HCM khớp](/images/fig/harness/verify-claim.png "Báo cáo sai so với số tính lại từ ba file tháng 11. Chỉ Hà Nội lệch, đúng 31 triệu của file tháng 10.")

Khi một agent làm kém, trước khi đổ cho mô hình, hãy xem nó đã được nhìn thấy gì.

Agent cũng chỉ thấy *một phần* thế giới. Nó không biết đồng nghiệp của bạn vừa sửa cùng file đó, không biết dịch vụ bên ngoài vừa đổi định dạng, trừ khi có công cụ cho nó thấy. Vì vậy agent tốt kiểm tra lại trạng thái trước những bước quan trọng thay vì tin vào những gì nó thấy từ lâu.

## Trình duyệt và màn hình

Các agent điều khiển máy tính (computer use) nhìn qua ảnh chụp màn hình, rồi bấm và gõ như người. Chúng mở ra những việc không có API, như thao tác trên một trang web cũ. Đổi lại, mỗi bước chậm, tốn nhiều token cho ảnh, và dễ bấm nhầm khi giao diện thay đổi. Nguyên tắc thực dụng: có API thì dùng API, chỉ dùng điều khiển màn hình khi không còn đường nào khác.

## Cắm công cụ theo chuẩn

Mỗi ứng dụng tự định nghĩa công cụ theo kiểu riêng thì mỗi trợ lý lại phải viết lại phần kết nối. Giao thức MCP (Model Context Protocol) chuẩn hóa việc này: một máy chủ MCP cung cấp công cụ, nhiều trợ lý khác nhau dùng được. Bài [MCP](/#/lesson/app-09) nói kỹ hơn.

> [!warn] Cần lưu ý
> Mọi thứ agent đọc được qua công cụ đều có thể chứa chữ do người khác viết, kể cả lệnh giả dạng. Một công cụ đọc email hay đọc web vừa là mắt của agent, vừa là cửa cho prompt injection. Xem [Prompt injection và quyền công cụ](/#/lesson/app-14).

## Tự kiểm tra

**1.** Bạn cần agent cập nhật số liệu trong một bảng tính trên Google Sheets. Có API chính thức và cũng có thể điều khiển trình duyệt. Chọn cách nào, vì sao?

> [!solution] Lời giải
> Dùng API. Nhanh hơn, ít lỗi hơn, kết quả có cấu trúc để kiểm tra, và đặt quyền dễ hơn. Điều khiển trình duyệt chậm, tốn token cho ảnh chụp, và dễ hỏng khi giao diện thay đổi.

**2.** Agent sửa code xong, chạy test, công cụ trả về "Build failed". Agent sửa đi sửa lại ba lần không được. Bạn sửa công cụ thế nào?

> [!solution] Lời giải
> Cho công cụ trả về phần thông báo lỗi có ích: dòng lỗi biên dịch đầu tiên, file và số dòng, vài dòng xung quanh. Cắt bớt phần log dài lặp lại. Agent cần đủ thông tin để biết sửa ở đâu.

**3.** Vì sao cho agent quyền `bash` không hạn chế lại khó đặt quyền hơn cho nó năm công cụ hẹp?

> [!solution] Lời giải
> Với `bash`, cùng một việc có vô số cách viết lệnh, nên luật theo mẫu lệnh dễ bị lách. Với công cụ hẹp, mỗi công cụ có tham số rõ ràng, kiểm tra được đường dẫn, phạm vi, và gắn được một mức quyền riêng.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024, phụ lục về thiết kế công cụ.
> - Yang và cộng sự, [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793), NeurIPS 2024.
> - [Model Context Protocol](https://modelcontextprotocol.io/), đặc tả và tài liệu.
