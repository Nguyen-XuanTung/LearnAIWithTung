---
id: agt-08
title: Human-in-the-loop
format: lecture
---

Agent tổng hợp doanh thu đang làm thì thấy trong `data/` có thêm một file tháng 10. Nó có thể tự quyết bỏ qua, tự quyết đưa vào so sánh, hoặc dừng lại hỏi bạn một câu. Chọn đúng lúc nào agent tự làm, lúc nào hỏi người, là một quyết định thiết kế quan trọng. Con người trong vòng lặp (human-in-the-loop) là cách gọi chung cho mọi chỗ mà người tham gia vào quá trình chạy của agent.

## Năm chỗ người có thể tham gia

```pipeline
Trước khi bắt đầu | làm rõ yêu cầu, đặt tiêu chí xong
Duyệt kế hoạch | xem hướng đi, như plan mode
*Duyệt hành động | gửi email, xóa file, đẩy code lên
Trả lời khi agent hỏi | thông tin agent không tự tìm được
Xem kết quả | đọc báo cáo trước khi gửi đi
caption: Năm chỗ người tham gia, theo thứ tự trong một lần chạy. Chỗ tô màu là nơi hay bị hỏi quá nhiều.
```

Ví dụ với nhiệm vụ doanh thu: trước khi bắt đầu, "báo cáo cần so sánh với tháng trước không?"; khi agent hỏi, "chi nhánh mới ở Cần Thơ có tính không?".

## Hỏi đúng lúc

**Hỏi sớm khi yêu cầu mơ hồ.** Hỏi một câu ở phút đầu rẻ hơn nhiều so với làm sai nửa tiếng rồi làm lại. "Tháng 11" là tháng 11 năm nay hay năm tài chính? Nếu hai cách hiểu cho kết quả khác nhau, nên hỏi.

**Không hỏi những gì tự tìm được.** "File dữ liệu nằm ở đâu?" là câu agent nên tự trả lời bằng cách liệt kê thư mục.

**Gom câu hỏi.** Năm câu hỏi rải rác trong một tiếng làm người dùng mệt hơn một lần hỏi năm câu.

**Hỏi kèm đủ thông tin để trả lời.** "Có nên dùng file tháng 10 không?" kém hơn "Trong `data/` có `ban_hang_2026-10_hanoi.csv` của tháng 10. Mình định bỏ qua vì nhiệm vụ chỉ nói tháng 11. Bạn có muốn thêm phần so sánh với tháng 10 không?". Câu thứ hai nói rõ đã thấy gì, định làm gì, và bạn chỉ cần trả lời có hoặc không.

## Người cũng có thể là điểm yếu

Khi bị hỏi quá nhiều, người ta bấm đồng ý theo phản xạ, không đọc nữa. Lúc đó lớp phê duyệt chỉ còn là hình thức. Vì vậy hệ thống tốt hỏi ít mà đúng chỗ: những hành động an toàn được tự động cho phép, thường nhờ chạy trong môi trường cách ly, để những lần hỏi còn lại thật sự được đọc.

Tính tay với số giả định: một buổi làm việc có 200 lời gọi công cụ, gồm 150 lần đọc, 40 lần sửa file trong dự án và 10 lệnh có tác động ra ngoài.

- Hỏi trước mọi lời gọi: 200 lần duyệt.
- Tự cho phép việc đọc: còn $40 + 10 = 50$ lần.
- Thêm tự cho phép sửa file trong dự án, vì có git để hoàn tác: còn 10 lần, ít hơn 20 lần so với ban đầu.

Mười lần hỏi thì người ta còn đọc; hai trăm lần thì không. Chi tiết về thiết kế phê duyệt nằm ở bài [Quyền và phê duyệt](/#/lesson/hns-11).

Một điểm yếu khác: người duyệt chỉ thấy lời mô tả của agent, không thấy hành động thật. "Agent muốn gửi báo cáo cho kế toán" nghe vô hại. "Gửi tới `ketoan.ngoai@example.com` kèm file dữ liệu TP.HCM" thì khác hẳn.

> [!note] Mức tự chủ là một lựa chọn
> Cùng một agent có thể chạy ở nhiều mức: hỏi trước mọi thay đổi, tự sửa file nhưng hỏi trước khi chạy lệnh, hay tự làm hết trong môi trường cách ly. Bắt đầu ở mức thấp với việc mới, nâng dần khi đã tin cách agent làm việc với loại việc đó.

## Tự kiểm tra

**1.** Agent được giao "dọn dẹp thư mục dự án". Nó thấy một thư mục `old_backup/` 2 GB. Nó nên làm gì?

> [!solution] Lời giải
> Hỏi trước khi xóa. "Dọn dẹp" là yêu cầu mơ hồ, và xóa bản sao lưu là hành động khó hoàn tác. Câu hỏi tốt nêu rõ thư mục, kích thước, ngày sửa gần nhất, và đề xuất của agent.

**2.** Một hệ thống hỏi người dùng trước mỗi lần đọc file. Sau một tuần, người dùng phàn nàn. Bạn sửa thế nào?

> [!solution] Lời giải
> Đọc file trong thư mục dự án là hành động rủi ro thấp, nên tự động cho phép. Chỉ hỏi với những hành động ghi ra ngoài thư mục, chạy lệnh có tác động, hoặc gửi dữ liệu đi. Như vậy các lần hỏi còn lại sẽ được đọc kỹ.

**3.** Với chính sách thứ ba ở trên, một buổi có 300 lời gọi, trong đó 70% là đọc, 25% là sửa file trong dự án và phần còn lại là lệnh có tác động ra ngoài. Người dùng phải duyệt bao nhiêu lần? Nếu bỏ chính sách và hỏi mọi lời gọi thì sao?

> [!solution] Lời giải
> Lệnh có tác động ra ngoài chiếm $100\% - 70\% - 25\% = 5\%$, tức $300 \times 0{,}05 = 15$ lần duyệt. Hỏi mọi lời gọi là 300 lần, gấp 20 lần. Với 300 lần hỏi, rất dễ có một lần bấm đồng ý mà không đọc đúng vào lệnh nguy hiểm.

> [!sources]
> - Anthropic, [Claude Code permissions](https://code.claude.com/docs/en/permissions), tài liệu trực tuyến, truy cập 21/12/2026.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
