---
id: llm-09
title: Context window
format: lecture
---

Bạn dán cả một giáo trình 300 trang vào khung chat và hỏi một câu ở chương 7. Hoặc ứng dụng báo lỗi "quá độ dài cho phép", hoặc mô hình trả lời nhưng bỏ sót đúng đoạn bạn cần. Cả hai đều liên quan tới **cửa sổ ngữ cảnh** (context window): số token tối đa mô hình xử lý được trong một lần gọi.

## Cái gì nằm trong cửa sổ

Mô hình không nhớ gì giữa các lần gọi. Mỗi lần gọi, ứng dụng gửi lại **mọi thứ** mô hình cần thấy, và tất cả phải vừa trong cửa sổ:

- hướng dẫn hệ thống (system prompt);
- mô tả các công cụ, nếu có;
- toàn bộ hội thoại từ đầu tới giờ;
- tài liệu, kết quả tìm kiếm, nội dung file được đưa vào;
- và cả **câu trả lời mô hình sắp viết**.

Mục cuối hay bị quên. Nếu prompt đã chiếm gần hết cửa sổ, mô hình không còn chỗ để trả lời.

## Tính tay một ngân sách

Cửa sổ 8.000 token. Hướng dẫn hệ thống 900, mô tả công cụ 600, chừa 1.000 cho câu trả lời. Phần cố định là $900 + 600 + 1.000 = 2.500$, còn $8.000 - 2.500 = 5.500$ cho hội thoại và dữ liệu.

Hai lượt hỏi đáp, mỗi lượt 600 token, cộng hai file CSV, mỗi file 2.500 token: $1.200 + 5.000 = 6.200$. Vượt $6.200 - 5.500 = 700$ token. Thử trong mô phỏng: chọn cửa sổ 8.000, bấm nút đọc nguyên file CSV hai lần, rồi đổi cách xử lý khi tràn.

```sim
context-window
```

Mô phỏng có hai cách xử lý khi tràn. Hình dưới là kết quả của cả hai với đúng ngân sách trên:

```figure
/images/fig/llm/context-fit.png | Ba cột token: không xử lý, bỏ mục cũ và tóm tắt, so với cửa sổ 8.000
caption: Không xử lý thì tràn 700 token và lời gọi bị từ chối. Bỏ mục cũ phải bỏ cả hai lượt hỏi đáp. Tóm tắt gộp hai lượt thành 240 token. Số tính bằng đúng hàm của mô phỏng.
```

Bỏ mục cũ nhất thì bỏ lượt 1 còn 8.100, vẫn tràn, nên phải bỏ cả lượt 2: mô hình mất luôn câu hỏi về đề bài và về dữ liệu, chỉ còn hai file CSV. Tóm tắt thay 1.200 token của hai lượt bằng một bản 240 token, tức một phần năm, tổng còn 7.740: giữ được ý chính nhưng chi tiết nhỏ có thể mất. Đây là việc của phần mềm bao quanh mô hình, được bàn kỹ trong bài [Context và compaction](/#/lesson/hns-06).

## Vì sao có giới hạn

- **Chi phí attention tăng nhanh theo độ dài.** Mỗi token nhìn lại mọi token trước nó, nên số phép so tăng theo bình phương độ dài, xem [Attention và Transformer](/#/lesson/llm-05).
- **Bộ nhớ.** KV cache lớn dần theo số token, xem [Inference](/#/lesson/llm-08).
- **Huấn luyện.** Mô hình chỉ dùng tốt độ dài mà nó đã được huấn luyện để xử lý.

Cửa sổ của các mô hình hiện nay từ vài chục nghìn tới hàng trăm nghìn token, một số tới hàng triệu. Con số cụ thể thay đổi theo từng mô hình, xem tài liệu của nhà cung cấp.

## Vừa cửa sổ chưa có nghĩa là đọc kỹ

Liu và cộng sự (2024) đặt thông tin cần tìm ở các vị trí khác nhau trong một prompt dài, và thấy các mô hình họ thử dùng thông tin ở đầu hoặc cuối tốt hơn hẳn thông tin nằm giữa. Họ gọi hiện tượng này là "lạc ở giữa" (lost in the middle). Anthropic cũng mô tả hiện tượng "context rot": càng nhồi nhiều token, khả năng nhớ chính xác từng chi tiết càng giảm.

Bài học thực tế:

- **Ít mà đúng tốt hơn nhiều mà loãng.** Đưa đúng đoạn cần thiết thay vì cả cuốn giáo trình. Đó là lý do có RAG, xem [RAG](/#/lesson/app-08).
- **Đặt thứ quan trọng ở đầu hoặc cuối.** Câu hỏi thường đặt sau tài liệu.
- **Cửa sổ lớn tốn tiền.** Mỗi lần gọi trả tiền cho mọi token gửi đi, kể cả những token lặp lại từ lượt trước.

## Tự kiểm tra

**1.** Cửa sổ 16.000 token, phần cố định 2.500 như ví dụ trên. Có hai lượt hỏi đáp 600 token. Thêm được bao nhiêu file 2.500 token mà không tràn?

> [!solution] Lời giải
> Còn $16.000 - 2.500 - 1.200 = 12.300$ token. Mỗi file 2.500, nên 4 file dùng 10.000, còn dư 2.300. File thứ 5 làm tổng thành 12.500, vượt 200 token. Thêm được 4 file.

**2.** Một chatbot hỗ trợ sinh viên trả lời tốt ở đầu cuộc trò chuyện nhưng sau 50 lượt thì hay quên điều đã thống nhất ở lượt 3. Vì sao, và nên làm gì?

> [!solution] Lời giải
> Hội thoại dài làm prompt phình to: thông tin ở lượt 3 nằm lọt giữa một chuỗi rất dài, hoặc đã bị cắt bỏ để vừa cửa sổ. Nên tóm tắt những điều đã thống nhất thành một mục ngắn đặt ở đầu prompt, thay vì gửi lại toàn bộ lịch sử.

**3.** Trong mô phỏng, bản tóm tắt dài bằng một phần năm các mục bị gộp, nhưng không ngắn hơn 150 token. Với ngân sách ở hình, nếu chỉ gộp lượt 1 thì có vừa cửa sổ 8.000 không?

> [!solution] Lời giải
> Một phần năm của 600 là 120, nhỏ hơn 150, nên bản tóm tắt dài 150. Tổng là $2.500 + 150 + 600 + 5.000 = 8.250$, vẫn vượt 250 token. Phải gộp cả hai lượt: $1.200 / 5 = 240$, tổng $2.500 + 240 + 5.000 = 7.740$, vừa.

> [!sources]
> - Liu và cộng sự, [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172), TACL 2024.
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 29/9/2025.
> - Vaswani và cộng sự, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS 2017.
