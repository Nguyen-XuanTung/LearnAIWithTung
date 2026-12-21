---
id: agt-07
title: Một agent hay nhiều agent
format: lecture
---

Hãy nghĩ tới một nhóm làm đồ án. Bốn người cùng sửa một file báo cáo thì chậm hơn một người, vì mất công thống nhất và hay ghi đè lên nhau. Nhưng nếu đề tài cần đọc bốn mươi bài báo, chia mỗi người mười bài rồi gộp lại thì nhanh hơn hẳn. Agent cũng vậy: nhiều agent giúp ích với một số loại việc, và làm hỏng việc với một số loại khác.

## Nhiều agent trông như thế nào

Dạng phổ biến nhất là một agent điều phối giao việc cho các agent con. Mỗi agent con có context riêng, công cụ riêng, làm xong gửi lại một bản tóm tắt. Bạn gặp dạng này khi Claude Code tách một agent con đi dò cả kho mã, hoặc khi tính năng nghiên cứu sâu của một trợ lý cho nhiều luồng tìm kiếm chạy song song.

Một dạng khác là chuyền tay: một agent tiếp nhận yêu cầu, xác định loại việc, rồi chuyển cả cuộc trò chuyện cho một agent chuyên trách. Ví dụ tổng đài hỗ trợ chuyển câu hỏi về học phí cho agent có quyền tra học phí.

## Khi nào nhiều agent có lợi

- **Việc tách được thành phần độc lập.** Đọc và tóm tắt nhiều nguồn, kiểm tra nhiều file không liên quan nhau.
- **Mỗi phần cần đọc rất nhiều nhưng chỉ cần kết luận ngắn.** Agent con "tiêu hóa" hàng chục nghìn token, agent điều phối chỉ nhận vài nghìn.
- **Các phần cần quyền khác nhau.** Agent rà soát chỉ được đọc, agent sửa mới được ghi.

## Khi nào một agent tốt hơn

- **Các phần phụ thuộc chặt vào nhau.** Hai agent làm hai nửa giao diện, mỗi bên tự chọn một phong cách, ghép lại không khớp. Mỗi hành động đều chứa những quyết định ngầm mà agent kia không biết.
- **Ngân sách hạn chế.** Anthropic cho biết hệ nhiều agent của họ tốn khoảng 15 lần token so với chat thông thường.
- **Cần dễ theo dõi, dễ gỡ lỗi.** Một chuỗi hành động tuần tự dễ đọc lại hơn nhiều chuỗi chạy song song đan vào nhau.

Một quy tắc dễ nhớ: bắt đầu bằng một agent. Chỉ tách ra khi bạn thấy rõ phần nào độc lập và việc tách đáng với chi phí. Chi tiết về cách điều phối, viết đề bài cho agent con và tránh xung đột nằm ở bài [Điều phối nhiều agent](/#/lesson/hns-09).

## Tự kiểm tra

**1.** Với mỗi việc, một agent hay nhiều agent hợp hơn: (a) dịch một cuốn sách 20 chương, mỗi chương độc lập; (b) tái cấu trúc một module mà các hàm gọi lẫn nhau.

> [!solution] Lời giải
> (a) Nhiều agent: các chương dịch song song được, chỉ cần thống nhất trước bảng thuật ngữ. (b) Một agent: các thay đổi phụ thuộc nhau, cần nhất quán, chia ra dễ sinh xung đột.

**2.** Vì sao agent con nên gửi lại bản tóm tắt chứ không phải toàn bộ những gì nó đã đọc?

> [!solution] Lời giải
> Nếu gửi lại toàn bộ, context của agent điều phối sẽ đầy như khi nó tự đọc, mất đi lợi ích chính của việc tách. Bản tóm tắt giữ kết luận và bằng chứng cần thiết, phần còn lại ở lại trong context của agent con.

> [!sources]
> - Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system), 13/6/2025.
> - Walden Yan, Cognition, [Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents), 12/6/2025.
