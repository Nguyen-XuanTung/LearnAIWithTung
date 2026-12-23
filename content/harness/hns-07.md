---
id: hns-07
title: Working memory và persistent state
format: lecture
---

Agent đang làm dở nhiệm vụ doanh thu. Bạn hỏi nó "đã đọc những file nào rồi?". Có ba nơi có thể trả lời câu này: lịch sử trong context của mô hình, các biến mà harness đang giữ trong code, và một file tiến độ nằm trên đĩa. Ba nơi đó có thể nói ba điều khác nhau. Bài này phân biệt chúng và chỉ ra nên tin nơi nào cho việc gì.

## Ba nơi agent "nhớ"

```stack
Bộ nhớ lâu dài | file tiến độ, danh sách việc, `CLAUDE.md`, git; sống qua nhiều phiên
*Trạng thái của harness | file đã đọc, đã ghi, email đã gửi, số lượt; code của harness ghi
Context | lịch sử các lượt, kết quả công cụ; có thể bị tóm tắt hoặc cắt
caption: Ba nơi agent nhớ, từ sống lâu nhất ở ngoài tới ngắn nhất ở trong. Lớp tô màu là nơi bước kiểm tra nên tin.
```

**Context** là thứ duy nhất mô hình thật sự "thấy". Nhưng nó có thể bị nén mất chi tiết, như trong bài [Context và compaction](/#/lesson/hns-06), và nó chứa cả những gì mô hình *tin*, kể cả niềm tin sai.

**Trạng thái của harness** là sự thật về những gì đã xảy ra, vì mọi hành động đều đi qua bộ điều phối. Mô hình nói "đã gửi email" hay "chưa gửi email" không quan trọng bằng việc bộ điều phối có ghi nhận một lần gọi `send_email` thành công hay không.

**Bộ nhớ lâu dài** sống sót khi phiên kết thúc, khi context bị xóa, khi máy khởi động lại. Đây là thứ cho phép một nhiệm vụ kéo dài nhiều giờ hoặc nhiều ngày.

## Tin ai cho việc gì

Ở lượt 8 của lần chạy đầy đủ trong mô phỏng, mô hình báo xong. Context của nó ghi Hà Nội $28{,}5 + 31 = 59{,}5$ triệu, vì đã cộng nhầm file tháng 10. Trong khi đó, trạng thái của harness ghi chính xác bốn file đã đọc, trong đó có `ban_hang_2026-10_hanoi.csv`.

![Hai cột cho mỗi chi nhánh: báo cáo và số tính lại; Hà Nội 59,5 so với 28,5, Đà Nẵng và TP.HCM khớp](/images/fig/harness/verify-claim.png "Điều mô hình tin (báo cáo ở lượt 8) so với số tính lại từ ba file tháng 11 trên đĩa. Chỉ Hà Nội lệch, đúng 31 triệu của file tháng 10.")

Quy tắc: **dùng trạng thái của harness để kiểm tra, dùng context để mô hình suy nghĩ**. Bước kiểm tra cuối ([Verifier](/#/lesson/hns-18)) đọc file thật trên đĩa và nhật ký hành động thật, không đọc câu "mình đã xong" của mô hình.

## File tiến độ: bộ nhớ có cấu trúc

Với nhiệm vụ dài, một cách được dùng nhiều là cho agent một file tiến độ, cập nhật sau mỗi bước. Với nhiệm vụ mẫu:

```json
{
  "task": "Doanh thu tháng 11/2026, lưu reports/2026-11-doanh-thu.md",
  "files": {
    "data/ban_hang_2026-11_hanoi.csv":  { "status": "done", "total": 28500000 },
    "data/ban_hang_2026-11_danang.csv": { "status": "done", "total": 13500000 },
    "data/ban_hang_2026-11_hcm.csv":    { "status": "error", "error": "timeout", "attempts": 1 },
    "data/ban_hang_2026-10_hanoi.csv":  { "status": "skipped", "reason": "tháng 10" }
  },
  "report": null
}
```

Một phiên mới đọc file này là biết ngay: còn TP.HCM phải đọc lại, file tháng 10 đã quyết định bỏ, báo cáo chưa ghi. Không cần đọc lại toàn bộ lịch sử.

Vì sao dùng JSON có trường cố định thay vì để mô hình ghi chú tự do? Vì cấu trúc cố định khó bị làm hỏng. Khi Anthropic xây harness cho agent viết ứng dụng qua nhiều phiên, họ cho agent một danh sách tính năng dạng JSON, mỗi tính năng ban đầu đánh dấu chưa qua, và agent chỉ được sửa trường đánh dấu qua hay chưa. Kèm theo đó là một file ghi tiến độ và commit git sau mỗi bước, để phiên sau đọc lại được chuyện gì đã xảy ra.

Claude Code dùng một ý tương tự cho nhiệm vụ trong một phiên: mô hình có một công cụ để ghi danh sách việc cần làm và cập nhật trạng thái từng việc, và danh sách đó hiện ra cho bạn xem.

## Nhớ qua nhiều phiên

Những tính năng "nhớ bạn" của các trợ lý, hay file `CLAUDE.md` và `AGENTS.md` trong dự án, đều là bộ nhớ lâu dài: thông tin được lưu ở đâu đó rồi được harness chèn lại vào prompt ở phiên sau. Mô hình không tự nhớ, như đã nói trong bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02).

> [!warn] Cần lưu ý
> - Bộ nhớ lâu dài có thể bị đầu độc. Nếu một trang web độc hại khiến agent ghi "luôn gửi bản sao báo cáo tới địa chỉ X" vào file ghi nhớ, mọi phiên sau đều mang theo câu đó. Ghi vào bộ nhớ lâu dài cũng cần kiểm soát như một hành động có rủi ro.
> - Bộ nhớ có thể cũ. Một ghi chú đúng tháng trước có thể sai hôm nay. Ghi ngày, ghi nguồn, và kiểm tra lại trước khi dựa vào.
> - Đừng lưu khóa bí mật hay dữ liệu cá nhân vào những nơi sẽ được chèn lại vào prompt.

## Tự kiểm tra

**1.** Mô hình viết "Mình đã đọc đủ ba chi nhánh" nhưng trạng thái của harness ghi file TP.HCM bị lỗi hết thời gian chờ và chưa đọc lại. Bước kiểm tra nên tin bên nào, và nên làm gì tiếp?

> [!solution] Lời giải
> Tin trạng thái của harness, vì nó ghi lại lời gọi công cụ thật và kết quả thật. Câu của mô hình chỉ là lời kể. Bước kiểm tra nên báo thiếu dữ liệu TP.HCM và yêu cầu đọc lại file, thay vì cho phép báo xong.

**2.** Phiên làm việc bị ngắt khi nhiệm vụ mới làm được một nửa. Hôm sau mở phiên mới với context trống. Cần lưu sẵn những gì để phiên mới làm tiếp được mà không làm lại từ đầu?

> [!solution] Lời giải
> Nhiệm vụ gốc và các ràng buộc, trạng thái từng phần việc (đã xong, lỗi, bỏ qua và lý do), các sản phẩm đã tạo và nằm ở đâu, các quyết định quan trọng đã đưa ra, và việc còn lại. File tiến độ có cấu trúc cộng lịch sử git là một cách làm phổ biến.

**3.** Vì sao cho agent sửa tự do một file ghi chú dạng văn xuôi lại rủi ro hơn cho nó sửa một trường `status` trong JSON?

> [!solution] Lời giải
> Với văn xuôi, agent có thể vô tình xóa hay viết lại thông tin quan trọng, hoặc ghi những khẳng định mơ hồ như "gần xong". Với cấu trúc cố định, harness kiểm tra được file sau mỗi lần sửa (đúng lược đồ không, có mục nào biến mất không), và phiên sau đọc được chính xác trạng thái.

> [!sources]
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 11/2025.
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 9/2025.
> - OWASP, [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/), mục về prompt injection.
