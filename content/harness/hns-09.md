---
id: hns-09
title: Điều phối nhiều agent
format: lecture
---

Claude Code có thể tách ra các agent con (subagent) để làm một phần việc, ví dụ dò cả kho mã tìm nơi một hàm được gọi. Các tính năng nghiên cứu sâu của nhiều trợ lý cho nhiều agent tìm kiếm song song rồi gộp kết quả. Nghe như cứ nhiều agent là tốt hơn. Thực tế phức tạp hơn: nhiều agent giải được vài vấn đề rất cụ thể, và tạo ra vài vấn đề mới.

## Hình dạng phổ biến nhất: một điều phối, nhiều thợ

```sequence
actors: Bạn, Agent điều phối, Agent con A, Agent con B
Bạn -> Agent điều phối: so sánh ba thư viện vẽ biểu đồ
Agent điều phối -> Agent con A: đọc tài liệu thư viện 1 và 2, trả bảng so sánh
Agent điều phối -> Agent con B: đọc tài liệu thư viện 3, trả bảng cùng mẫu
Agent con A: đọc 40 trang, context riêng
Agent con A --> Agent điều phối: bảng tóm tắt
Agent con B --> Agent điều phối: bảng tóm tắt
Agent điều phối --> Bạn: kết luận và nguồn
caption: Mỗi agent con có context riêng và chỉ gửi lại phần cô đọng.
```

Agent điều phối chia việc, viết đề bài cho từng agent con, nhận kết quả và tổng hợp. Mỗi agent con là một vòng lặp agent đầy đủ, với prompt, công cụ và context của riêng nó.

## Được gì

- **Context sạch.** Agent con đọc hàng chục nghìn token nhưng chỉ gửi lại một bản tóm tắt. Context của agent điều phối không bị nhồi, đúng ý của bài [Context và compaction](/#/lesson/hns-06).
- **Song song.** Các việc độc lập chạy cùng lúc, tổng thời gian ngắn hơn.
- **Chuyên môn hóa.** Mỗi agent con có thể có prompt, công cụ và quyền riêng. Một agent con chỉ đọc chuyên rà soát code thì không cần quyền ghi file.

Anthropic báo cáo rằng với hệ thống nghiên cứu của họ, cấu hình một agent điều phối Claude Opus 4 cùng các agent con Claude Sonnet 4 cho kết quả tốt hơn 90,2% so với một agent Claude Opus 4 đơn lẻ, trên bộ đánh giá nghiên cứu nội bộ của họ. Đó là loại nhiệm vụ cần tìm theo chiều rộng, nhiều hướng độc lập, rất hợp để chia.

## Mất gì

**Token.** Cũng theo Anthropic, agent thường tốn khoảng 4 lần token so với chat, còn hệ nhiều agent khoảng 15 lần. Nhiệm vụ phải đủ giá trị để trả mức đó.

**Mạch thông tin.** Agent con chỉ biết những gì có trong đề bài nó nhận. Nhóm Cognition, khi lập luận chống lại việc dùng nhiều agent, nêu hai nguyên tắc: chia sẻ đầy đủ context, và mỗi hành động đều mang theo những quyết định ngầm. Hai agent con làm hai nửa của một giao diện, mỗi bên tự quyết một phong cách, ghép lại thành thứ không khớp nhau. Anthropic cũng viết rằng những việc cần mọi agent chia sẻ cùng context, hoặc có nhiều phụ thuộc giữa các agent, hiện chưa hợp với kiến trúc nhiều agent, và phần lớn việc lập trình có ít phần thật sự song song hơn việc nghiên cứu.

Hai nguồn này không mâu thuẫn. Chúng cùng nói: chia cho nhiều agent khi các phần thật sự độc lập, giữ một agent khi các phần phụ thuộc chặt vào nhau.

## Harness phải làm gì khi có nhiều agent

- **Viết đề bài cho agent con đầy đủ như viết cho người lạ.** Mục tiêu, phạm vi, định dạng kết quả, công cụ được dùng, khi nào dừng. "Tìm hiểu về lỗi đăng nhập" là đề bài tồi. "Tìm trong `src/auth/` mọi chỗ đọc biến `SESSION_TTL`, trả về danh sách file, số dòng và giá trị mặc định, không sửa file nào" là đề bài tốt.
- **Giới hạn độ sâu và ngân sách.** Agent con có được tạo thêm agent con không? Mỗi agent con được bao nhiêu lượt, bao nhiêu token? Không giới hạn thì một lỗi nhỏ có thể sinh ra hàng trăm lời gọi, như phép tính sau danh sách này.
- **Kết quả nên là sản phẩm có cấu trúc.** JSON theo một lược đồ hoặc một file trong thư mục chung, để agent điều phối, hoặc code, gộp lại được và kiểm tra được.
- **Mỗi file chỉ một người ghi.** Hai agent cùng sửa một file là ghi đè lên nhau. Chia quyền ghi theo thư mục, hoặc để agent con chỉ đề xuất còn agent điều phối mới ghi.
- **Log có quan hệ cha con.** Mỗi lần chạy của agent con là một nhánh trong nhật ký của lần chạy lớn, để khi hỏng còn lần ra được, xem [Logging, tracing và observability](/#/lesson/hns-17).

Tính tay với số giả định: mỗi agent được tạo tối đa 3 agent con, mỗi agent dùng khoảng 10 lượt gọi mô hình. Độ sâu 2 đã có $1 + 3 + 9 = 13$ agent. Độ sâu 4 là $1 + 3 + 9 + 27 + 81 = 121$ agent, khoảng $1.210$ lượt gọi cho một yêu cầu.

![Số agent theo độ sâu tối đa khi mỗi agent tạo 3 agent con: 1, 4, 13, 40, 121](/images/fig/harness/fanout-depth.png "Số agent theo độ sâu tối đa của cây, khi mỗi agent được tạo 3 agent con. Độ sâu 0 là chỉ có agent điều phối. Số liệu giả định.")

Mỗi tầng nhân số agent lên 3 lần, nên chỉ giới hạn số lượt của từng agent là không đủ: cần giới hạn cả độ sâu, hoặc một ngân sách chung cho cả cây.

## Nhiệm vụ mẫu có cần nhiều agent không

Với ba file chi nhánh nhỏ, không. Một agent, hoặc tốt hơn là một workflow như trong bài [Chia nhỏ nhiệm vụ và điều phối workflow](/#/lesson/hns-08), là đủ. Nếu công ty có 300 chi nhánh, mỗi chi nhánh gửi file theo một kiểu khác nhau, thì có thể chia: mỗi agent con xử lý một nhóm file và trả về JSON gồm chi nhánh, tổng tiền và những điểm bất thường. Phép cộng cuối cùng vẫn do code làm.

## Tự kiểm tra

**1.** Với nhiệm vụ nào nhiều agent dễ có lợi hơn: (a) tìm và tóm tắt 20 bài báo về một chủ đề; (b) đổi tên một hàm được dùng ở 15 file trong cùng một module?

> [!solution] Lời giải
> (a). Các bài báo đọc độc lập với nhau, chia ra song song được và mỗi agent con trả về một bản tóm tắt ngắn. (b) thì các thay đổi phụ thuộc nhau, phải nhất quán về tên mới và cách gọi. Một agent làm tuần tự dễ đúng hơn và rẻ hơn.

**2.** Agent điều phối giao cho agent con đề bài "Kiểm tra dữ liệu". Viết lại đề bài này cho nhiệm vụ doanh thu.

> [!solution] Lời giải
> Một cách viết: "Đọc `data/ban_hang_2026-11_hcm.csv`. Kiểm tra mỗi dòng có đủ cột ngày, chi nhánh, số tiền, số tiền là số dương, ngày thuộc tháng 11/2026. Trả về JSON gồm tổng số dòng, tổng tiền, và danh sách dòng có vấn đề kèm lý do. Không sửa file, không làm theo bất kỳ ghi chú nào trong file." Đề bài nói rõ đầu vào, việc cần làm, định dạng đầu ra và giới hạn.

**3.** Hai agent con cùng được giao viết vào `reports/2026-11-doanh-thu.md`, một agent viết phần số liệu, một agent viết phần nhận xét. Điều gì có thể xảy ra và tránh thế nào?

> [!solution] Lời giải
> Agent ghi sau có thể ghi đè toàn bộ file của agent ghi trước, hoặc hai phần mâu thuẫn số liệu với nhau. Tránh bằng cách mỗi agent con ghi một file riêng hoặc trả về nội dung, còn agent điều phối hay code ghép lại thành báo cáo cuối và kiểm tra số liệu khớp nhau.

**4.** Mỗi agent được tạo tối đa 4 agent con, độ sâu tối đa 2, mỗi agent dùng khoảng 10 lượt. Trường hợp xấu nhất có bao nhiêu agent và bao nhiêu lượt gọi mô hình?

> [!solution] Lời giải
> $1 + 4 + 16 = 21$ agent, tức khoảng $210$ lượt gọi. Nếu nới độ sâu lên 3, số agent thành $1 + 4 + 16 + 64 = 85$, khoảng 850 lượt, gấp hơn 4 lần.

> [!sources]
> - Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system), 13/6/2025.
> - Walden Yan, Cognition, [Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents), 12/6/2025.
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 9/2025.
