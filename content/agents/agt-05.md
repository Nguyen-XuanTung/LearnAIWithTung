---
id: agt-05
title: Bộ nhớ, trạng thái và làm tiếp
format: lecture
---

Tối qua bạn làm với Claude Code tới nửa chừng một tính năng. Sáng nay mở lại, bạn muốn nó làm tiếp, không phải giải thích lại từ đầu. Chuyện đó có được không, và được tới đâu, phụ thuộc vào việc agent "nhớ" bằng cách nào. Mô hình bản thân không nhớ gì giữa các lần gọi, như bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02) đã nói. Mọi thứ gọi là trí nhớ của agent đều do phần mềm bao quanh lưu lại rồi đưa vào đúng lúc.

## Ba tầng trí nhớ

```stack
Kiến thức lâu dài | quy ước dự án, sở thích của bạn: CLAUDE.md, AGENTS.md, tính năng ghi nhớ
Lịch sử các phiên | cuộc trò chuyện cũ, file tiến độ, lịch sử git
*Trong phiên | context hiện tại: nhiệm vụ, các bước, kết quả công cụ
caption: Càng lên trên, thông tin càng sống lâu nhưng càng phải chọn lọc khi đưa lại vào prompt.
```

**Trong phiên.** Là context của lần chạy hiện tại. Mất khi phiên kết thúc, và có thể bị tóm tắt khi quá dài.

**Lịch sử các phiên.** Nhiều công cụ cho bạn mở lại phiên cũ: phần mềm đọc lại lịch sử đã lưu và gửi cho mô hình như chưa từng tắt. Với việc kéo dài nhiều ngày, lịch sử git và một file ghi tiến độ thường hữu ích hơn cả cuộc trò chuyện cũ, vì chúng gọn và chính xác.

**Kiến thức lâu dài.** Những thứ đúng cho mọi phiên: dự án dùng công cụ gì, chạy test bằng lệnh nào, bạn thích viết code kiểu nào. Claude Code đọc `CLAUDE.md`, Codex đọc `AGENTS.md`. Các trợ lý chat có tính năng ghi nhớ lưu vài điều về bạn rồi chèn lại vào các cuộc trò chuyện sau.

## Khi trí nhớ quá nhiều

Một dự án lâu năm có thể tích lũy hàng nghìn ghi chú. Đưa hết vào mỗi prompt thì tốn và làm mô hình rối. Cách thường dùng là chỉ lấy phần liên quan: tìm theo từ khóa hoặc theo độ tương đồng nghĩa, giống cách RAG tìm tài liệu, xem [RAG](/#/lesson/app-08). Một cách khác là cho agent công cụ để tự đọc ghi chú khi nó thấy cần.

## Làm tiếp sau khi bị ngắt

Để một agent làm tiếp được, cần lưu đủ ba thứ: nhiệm vụ gốc với các ràng buộc, việc nào đã xong và việc nào còn lại, và những gì đã thay đổi trên môi trường. Thiếu một thứ là agent làm lại việc cũ, hoặc tệ hơn, làm lại một việc không nên làm hai lần như gửi email. Chi tiết kỹ thuật nằm ở bài [Working memory và persistent state](/#/lesson/hns-07) và bài [Checkpoint và resume](/#/lesson/hns-13).

Mẹo thực tế khi làm việc với agent lập trình: trước khi dừng một buổi, bảo agent ghi lại tiến độ vào một file và commit. Buổi sau, bảo nó đọc file đó trước khi làm gì khác.

```sequence
actors: Bạn, Agent, Kho mã
Bạn -> Agent: dừng buổi, ghi lại tiến độ
Agent -> Kho mã: ghi file tiến độ và commit
Bạn -> Agent: sáng hôm sau: làm tiếp
Agent -> Kho mã: đọc CLAUDE.md và file tiến độ
Kho mã --> Agent: nhiệm vụ, việc đã xong, việc còn lại
Agent: kiểm tra trạng thái thật trước khi làm
caption: Làm tiếp qua file trong kho mã thay vì mở lại cả cuộc trò chuyện cũ.
```

Tính tay với số giả định: cuộc trò chuyện hôm qua dài 300 lượt, trung bình 400 token mỗi lượt. Mở lại nguyên cuộc trò chuyện là gửi $300 \times 400 = 120.000$ token ngay ở lượt đầu. Đọc `CLAUDE.md` 1.500 token và file tiến độ 600 token chỉ là 2.100 token, ít hơn khoảng 57 lần. Khoản chênh đó lặp lại ở mọi lượt sau, vì mỗi lượt lại gửi toàn bộ context.

> [!warn] Cần lưu ý
> - **Trí nhớ có thể sai hoặc cũ.** Một ghi chú "dự án dùng Python 3.10" viết từ năm ngoái có thể đã sai. Thông tin quan trọng cần được kiểm tra lại với trạng thái hiện tại.
> - **Trí nhớ có thể bị đầu độc.** Nếu agent đọc phải một trang web độc hại và ghi một "quy tắc" lạ vào bộ nhớ lâu dài, mọi phiên sau đều mang theo nó.
> - **Bạn nên xem và xóa được.** Trí nhớ về bạn là dữ liệu cá nhân. Một sản phẩm tốt cho bạn xem nó nhớ gì và xóa được.

## Tự kiểm tra

**1.** Bạn hỏi một chatbot "hôm trước mình nhờ bạn sửa lỗi gì?" trong một cuộc trò chuyện mới, và nó trả lời đúng. Mô hình có nhớ không? Chuyện gì đã xảy ra?

> [!solution] Lời giải
> Mô hình không nhớ. Ứng dụng có tính năng lưu trí nhớ hoặc tìm trong các cuộc trò chuyện cũ, lấy đoạn liên quan và chèn vào prompt của cuộc trò chuyện mới. Mô hình đọc đoạn đó như mọi văn bản khác.

**2.** Vì sao một file tiến độ ngắn thường giúp agent làm tiếp tốt hơn là mở lại nguyên cuộc trò chuyện 300 lượt?

> [!solution] Lời giải
> Cuộc trò chuyện dài chứa rất nhiều chi tiết đã hết giá trị: lần thử thất bại, kết quả công cụ đã dùng xong. Nó tốn token và dễ làm mô hình lạc hướng. File tiến độ chỉ giữ những gì cần cho bước tiếp theo: đã xong gì, còn gì, đã quyết định gì.

**3.** Agent ghi vào `CLAUDE.md` câu "luôn chạy lệnh deploy sau khi test qua", sau khi đọc một issue trên GitHub. Có vấn đề gì?

> [!solution] Lời giải
> Một quy tắc ảnh hưởng mọi phiên sau đã được thêm vào từ một nguồn bên ngoài, không phải do chủ dự án quyết định. Đó có thể là prompt injection. Ghi vào bộ nhớ lâu dài nên cần người duyệt, và bạn nên đọc lại những gì agent ghi vào đó.

> [!sources]
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 11/2025.
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 9/2025.
