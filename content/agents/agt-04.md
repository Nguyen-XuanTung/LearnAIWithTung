---
id: agt-04
title: Lập kế hoạch
format: lecture
---

Bạn giao cho agent: "Thêm chức năng đăng nhập bằng Google cho website của câu lạc bộ". Một agent vội vàng sẽ mở file đầu tiên và bắt đầu sửa. Một agent tốt sẽ đọc cấu trúc dự án, tìm chỗ xử lý đăng nhập hiện tại, viết ra một kế hoạch vài bước, rồi mới làm, và sửa kế hoạch khi gặp điều bất ngờ. Bài này nói về chuyện lập kế hoạch: vì sao nó giúp, các cách làm, và lúc nào kế hoạch lại thành gánh nặng.

## Vì sao viết ra các bước lại giúp

Nhớ lại bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02): mô hình sinh từng token, và mỗi token dựa trên mọi thứ đứng trước nó. Khi mô hình viết ra các bước trung gian, những bước đó trở thành văn bản mà phần sau dựa vào. Wei và cộng sự (2022) cho thấy chỉ cần cho mô hình xem vài ví dụ có lời giải từng bước (chain-of-thought), mô hình đủ lớn làm các bài toán nhiều bước tốt hơn rõ rệt. Kế hoạch của agent là cùng ý đó ở quy mô lớn hơn: viết ra hướng đi trước khi hành động.

Các mô hình suy luận (reasoning model) hiện nay được huấn luyện để tự viết phần suy nghĩ dài trước khi trả lời, xem [Mô hình suy luận](/#/lesson/llm-11). Nhưng kế hoạch cho một nhiệm vụ nhiều giờ vẫn cần được ghi ra ngoài, để không mất khi context bị cắt.

## Bốn cách lập kế hoạch

- **Không kế hoạch, từng bước.** Mỗi vòng chỉ quyết bước tiếp theo. Hợp với nhiệm vụ ngắn, bước sau phụ thuộc nhiều vào bước trước.
- **Lập rồi làm.** Viết đủ kế hoạch, làm theo tới hết. Hợp với nhiệm vụ quen thuộc, ít bất ngờ.
- **Lập và sửa dần.** Danh sách việc, đánh dấu từng việc, sửa khi có thông tin mới. Hợp với đa số nhiệm vụ thực tế.
- **Chia tầng.** Kế hoạch lớn chia thành việc con, giao cho agent con. Hợp với nhiệm vụ rất lớn, phần việc độc lập.

Với nhiệm vụ doanh thu tháng 11, kế hoạch ban đầu có thể là: liệt kê `data/`, đọc ba file chi nhánh, cộng, ghi báo cáo. Khi liệt kê xong và thấy có thêm file tháng 10, kế hoạch nên được sửa: "bỏ qua file tháng 10, ghi chú điều này trong báo cáo". Một kế hoạch tốt không phải kế hoạch không bao giờ đổi, mà là kế hoạch được cập nhật khi có thông tin mới.

```pipeline
Liệt kê data/ | xong: 4 file CSV
Đọc ba file tháng 11 | Hà Nội, Đà Nẵng, TP.HCM
*Bỏ file tháng 10 | ghi chú lý do trong báo cáo
Cộng và ghi báo cáo | reports/2026-11-doanh-thu.md
Kiểm tra lại tổng | 79,95 triệu
caption: Kế hoạch sau khi liệt kê thư mục. Bước tô màu được thêm khi thấy file tháng 10.
```

## Người duyệt kế hoạch

Với việc lớn, xem kế hoạch trước khi agent làm rẻ hơn nhiều so với sửa hậu quả. Claude Code có chế độ lập kế hoạch (plan mode): agent chỉ đọc và đề xuất kế hoạch, bạn duyệt xong mới được sửa file. Đọc một kế hoạch năm dòng mất một phút. Đọc lại hai mươi file đã bị sửa sai mất một buổi.

Tính tay với số giả định. Duyệt kế hoạch tốn 1 phút. Cứ 5 lần thì có 1 lần kế hoạch dựa trên giả định sai, và nếu để agent làm theo thì mất 3 giờ, tức 180 phút, để gỡ. Trung bình mỗi lần duyệt tránh được $0{,}2 \times 180 = 36$ phút, đổi lấy 1 phút đọc. Quy tắc chung: duyệt đáng công khi xác suất bắt được lỗi nhân chi phí gỡ lớn hơn thời gian duyệt.

Khi duyệt, hãy để ý:

- Kế hoạch có dựa trên giả định sai không? "Dự án dùng Flask" trong khi thực ra dùng Django.
- Có bước nào chạm vào thứ không nên chạm không? Sửa file cấu hình chung, xóa dữ liệu.
- Có bước kiểm tra không? Một kế hoạch tốt kết thúc bằng việc chạy test hay kiểm tra kết quả.

> [!warn] Cần lưu ý
> - Kế hoạch là lời hứa của mô hình, không phải sự bảo đảm. Agent có thể viết kế hoạch rất hay rồi làm khác. Theo dõi việc đánh dấu từng bước và kiểm tra kết quả thật.
> - Kế hoạch quá chi tiết ngay từ đầu dễ sai, vì lúc đó agent chưa biết đủ. Khám phá trước, lập kế hoạch sau.

## Tự kiểm tra

**1.** Vì sao agent nên đọc cấu trúc dự án trước khi lập kế hoạch thêm chức năng đăng nhập?

> [!solution] Lời giải
> Kế hoạch dựa trên giả định. Chưa biết dự án dùng framework nào, đăng nhập hiện tại nằm ở đâu, thì các bước trong kế hoạch có thể sai từ đầu. Đọc trước rẻ hơn sửa một kế hoạch sai đã làm được một nửa.

**2.** Đang làm, agent phát hiện thư viện đăng nhập cũ đã ngừng hỗ trợ. Nó nên làm gì với kế hoạch?

> [!solution] Lời giải
> Dừng lại, cập nhật kế hoạch: thêm bước chọn và thay thư viện, hoặc hỏi người dùng nếu việc thay thư viện vượt phạm vi được giao. Không nên lặng lẽ làm tiếp theo kế hoạch cũ, cũng không nên tự mở rộng phạm vi mà không báo.

**3.** Với nhiệm vụ "đổi màu nút Gửi thành xanh lá", có cần plan mode không?

> [!solution] Lời giải
> Thường là không. Việc nhỏ, rõ, dễ kiểm tra, dễ hoàn tác. Theo quy tắc ở trên: nếu làm sai chỉ mất 2 phút để gỡ và hiếm khi sai, xác suất nhân 2 phút nhỏ hơn 1 phút duyệt. Plan mode đáng giá khi việc lớn, chạm nhiều file, hoặc khó hoàn tác.

> [!sources]
> - Wei và cộng sự, [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903), NeurIPS 2022.
> - Yao và cộng sự, [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), ICLR 2023.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
