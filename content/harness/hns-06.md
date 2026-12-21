---
id: hns-06
title: Context và compaction
format: lecture
---

Mở mô phỏng gỡ lỗi harness ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02) và nhìn biểu đồ "Token gửi vào mỗi lượt": cột sau luôn cao hơn cột trước. Mỗi lượt, lịch sử dài thêm một yêu cầu gọi công cụ và một kết quả. Với nhiệm vụ 10 lượt thì không sao. Với nhiệm vụ 200 lượt, như sửa một lỗi khó trong kho mã lớn, context sẽ chạm trần.

Bài này nói về hai chuyện: context có giới hạn cứng, và trước khi chạm giới hạn đó thì chất lượng đã giảm. Sau đó là các cách harness xử lý.

## Ngân sách của một lần gọi

Mọi thứ gửi cho mô hình trong một lần gọi, cộng với phần nó sẽ viết ra, phải nằm gọn trong cửa sổ ngữ cảnh (context window). Bài [Context window](/#/lesson/llm-09) giải thích vì sao có giới hạn này. Với harness, nó thành một bài toán chia ngân sách:

$$\text{cửa sổ} \ge \text{phần cố định} + \text{lịch sử} + \text{phần chừa cho câu trả lời}$$

Tính tay với số trong mô phỏng bên dưới. Cửa sổ 8.000 token. Phần cố định là 900 token hướng dẫn và 600 token mô tả công cụ, chừa 1.000 token cho câu trả lời, cộng lại 2.500. Còn 5.500 token cho lịch sử. Hai lượt hỏi đáp mỗi lượt 600 token, thêm hai lần đọc nguyên file CSV mỗi lần 2.500 token, là 6.200 token. Tràn 700 token.

```sim
context-window
```

Chọn "Không xử lý", bấm thêm hai kết quả công cụ lớn để thấy tràn. Rồi đổi sang hai cách xử lý còn lại và để ý mục nào biến mất.

## Chưa tràn cũng đã có vấn đề

Cửa sổ của các mô hình hiện nay lên tới hàng trăm nghìn token, nên tràn hẳn không xảy ra thường xuyên. Nhưng mô hình không dùng mọi phần của context tốt như nhau. Nhóm của Liu (2024) cho thấy khi thông tin cần tìm nằm ở giữa một context dài, mô hình trả lời đúng ít hơn hẳn so với khi nó nằm ở đầu hoặc cuối. Anthropic gọi hiện tượng chất lượng giảm dần khi context dài ra là context rot. Vì vậy, giữ context gọn là chuyện chất lượng chứ không chỉ chuyện tiền.

## Năm cách giữ context gọn

**1. Giảm từ nguồn.** Kết quả công cụ ngắn gọn ngay từ đầu, như trong bài [Tool registry, dispatcher và tool result](/#/lesson/hns-04). Đây là cách rẻ nhất và nên làm trước tiên.

**2. Bỏ mục cũ nhất.** Đơn giản, nhưng mất hẳn thông tin. Trong mô phỏng, để vừa 8.000 token phải bỏ cả hai lượt hỏi đáp đầu, còn 7.500 token. Nếu lượt đầu chứa yêu cầu gốc của người dùng, agent mất luôn nhiệm vụ.

**3. Tóm tắt (compaction).** Thay các lượt cũ bằng một bản tóm tắt ngắn, thường nhờ chính mô hình viết. Trong mô phỏng, hai lượt 1.200 token được gộp thành bản tóm tắt 240 token, tổng còn 7.740 token. Claude Code có lệnh `/compact` và tự tóm tắt khi context gần đầy. Cái giá: chi tiết nhỏ trong phần bị tóm tắt có thể mất.

**4. Ghi ra ngoài, đọc lại khi cần.** Agent ghi ghi chú, danh sách việc, kết quả trung gian vào file. Context chỉ giữ đường dẫn, khi cần thì đọc lại. Cách này giữ được nhiều thông tin nhất, bài [Working memory và persistent state](/#/lesson/hns-07) nói kỹ.

**5. Giao cho agent con.** Một việc cần đọc rất nhiều, ví dụ dò cả thư mục log, giao cho một agent con với context riêng. Agent con có thể đã đọc hàng chục nghìn token, nhưng chỉ gửi lại một bản tóm tắt cô đọng. Anthropic cho biết bản tóm tắt kiểu này thường cỡ 1.000 đến 2.000 token. Xem [Điều phối nhiều agent](/#/lesson/hns-09).

| Cách | Giữ được | Mất gì | Hợp khi |
|---|---|---|---|
| Giảm từ nguồn | gần như mọi thứ | chi tiết thừa | luôn luôn |
| Bỏ mục cũ | phần gần đây | toàn bộ phần cũ | hội thoại mà phần cũ không còn liên quan |
| Tóm tắt | ý chính | chi tiết nhỏ | phiên dài, cần giữ mạch |
| Ghi ra ngoài | tất cả, trong file | phải tốn lượt để đọc lại | nhiệm vụ nhiều giờ, nhiều phiên |
| Agent con | kết luận | quá trình tìm | việc đọc nhiều, kết quả ngắn |

## Khi tóm tắt, giữ cái gì

Bản tóm tắt tốt cho agent khác với tóm tắt một bài báo. Nó cần giữ: nhiệm vụ gốc và mọi ràng buộc (đường dẫn lưu, quyền, định dạng), những quyết định đã đưa ra và lý do, lỗi chưa giải quyết, file đã thay đổi, việc còn lại. Nó có thể bỏ: nội dung thô của kết quả công cụ đã dùng xong, những lần thử đã thất bại và đã rõ nguyên nhân.

> [!warn] Cần lưu ý
> Ràng buộc quan trọng không nên chỉ nằm trong phần có thể bị tóm tắt. Đặt chúng trong phần cố định của prompt hoặc nhắc lại ở cuối mỗi lượt, để không có cách nén nào làm mất chúng.

> [!deep] Đào sâu: xóa kết quả công cụ cũ
> Một cách nén rất nhẹ là thay nội dung các kết quả công cụ cũ bằng một dòng giữ chỗ, ví dụ `[đã đọc data/ban_hang_2026-11_hanoi.csv: 4 dòng, 28,5 triệu đồng]`. Mô hình vẫn biết mình đã làm gì và được gì, chỉ không còn thấy dữ liệu thô. Vì phần lớn token của agent nằm ở kết quả công cụ, cách này thường đã đủ trước khi phải tóm tắt cả hội thoại. Lưu ý là mọi thay đổi ở phần giữa prompt làm mất lưu đệm prompt từ chỗ đó trở đi, nên nên xóa theo đợt chứ không xóa lắt nhắt mỗi lượt.

## Tự kiểm tra

**1.** Trong mô phỏng, chọn cửa sổ 16.000 token và bắt đầu từ hai lượt hỏi đáp. Thêm được bao nhiêu kết quả công cụ 2.500 token trước khi tràn?

> [!solution] Lời giải
> Phần dành cho lịch sử là 16.000 trừ 2.500, còn 13.500 token. Hai lượt hỏi đáp chiếm 1.200, còn 12.300. Bốn kết quả là 10.000 token, vẫn vừa. Kết quả thứ năm làm lịch sử thành 13.700, tràn 200 token. Vậy thêm được 4.

**2.** Sau một lần tóm tắt tự động, agent bắt đầu ghi báo cáo ra thư mục gốc thay vì `reports/`. Chuyện gì có thể đã xảy ra, và sửa thế nào?

> [!solution] Lời giải
> Ràng buộc "lưu vào `reports/`" nằm trong tin nhắn đầu của người dùng và đã bị gộp vào bản tóm tắt mà không giữ lại. Sửa bằng cách đặt ràng buộc vào phần cố định hoặc phần nhắc nhở cuối prompt, dặn bước tóm tắt luôn giữ nhiệm vụ gốc và ràng buộc, và chặn bằng quyền ghi ở bộ điều phối.

**3.** Vì sao với agent, giảm kích thước kết quả công cụ thường hiệu quả hơn rút ngắn hướng dẫn hệ thống?

> [!solution] Lời giải
> Hướng dẫn hệ thống chỉ có một bản, cỡ vài nghìn token, và thường được lưu đệm. Kết quả công cụ cộng dồn qua hàng chục, hàng trăm lượt và thường chiếm phần lớn context. Cắt một kết quả 2.500 token xuống 300 token ở mỗi lần đọc file tiết kiệm nhiều hơn nhiều so với rút gọn vài trăm token hướng dẫn.

> [!sources]
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 9/2025.
> - Liu và cộng sự, [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172), TACL 2024.
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 11/2025.
