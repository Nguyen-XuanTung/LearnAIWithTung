# Vietnamese Style Guide (Quy chuẩn biên soạn tiếng Việt)

Tài liệu này quy định giọng văn và quy chuẩn biên tập cho toàn bộ nội dung bài giảng, câu hỏi trắc nghiệm, bài tập và giao diện của **Học AI cùng Tùng**.

## 1. Giọng văn giảng dạy

- Viết như một người giảng viên có kinh nghiệm đang giải thích trực tiếp cho sinh viên năm 3 ngành Công nghệ thông tin.
- Câu ngắn, rõ nghĩa, mạch lạc. Giải thích trực giác trước khi đưa ra công thức.
- Không lạm dụng danh sách gạch đầu dòng khi một đoạn văn 3 đến 4 câu diễn đạt tự nhiên hơn.
- Không in đậm cả đoạn văn. Chỉ nhấn mạnh từ khóa thật sự cần thiết.
- Không dùng emoji trong nội dung bài giảng.
- Không dùng dấu chấm than liên tiếp hay văn phong quảng cáo.

## 2. Quy tắc dấu câu và tiêu đề

- **Cấm em dash (`—`, U+2014) và en dash (`–`, U+2013)** làm dấu ngắt câu trong toàn bộ văn xuôi, JSON bài tập và chuỗi giao diện. Thay bằng dấu phẩy, dấu chấm, dấu hai chấm hoặc tách thành hai câu.
- **Tiêu đề tiếng Việt tự nhiên**: Chỉ viết hoa chữ cái đầu câu và danh từ riêng hoặc tên thuật ngữ chuẩn (ví dụ: `## Ý tưởng cốt lõi`, `## Hàm mất mát Binary Cross-Entropy`), tuyệt đối không viết hoa chữ cái đầu của mọi từ (`## Ý Tưởng Cốt Lõi`).
- **Không dùng dấu ba chấm (`...`)** để thay cho phần giải thích dang dở trong văn xuôi.

## 3. Thuật ngữ và ngoặc đơn

- Không lặp đi lặp lại kiểu `khái niệm A (concept A) dùng để B (to B) trong C (in C)`.
- Khi giới thiệu thuật ngữ tiếng Anh lần đầu, viết tự nhiên: `Hồi quy tuyến tính, tiếng Anh là Linear Regression, dùng để dự đoán biến liên tục.` Sau đó dùng nhất quán một tên gọi xuyên suốt bài.
- Không lồng nhiều cặp ngoặc đơn trong cùng một câu văn.

## 4. Cụm từ sáo rỗng bị cấm

Tuyệt đối tránh các mẫu câu mang tính máy móc hoặc quảng cáo:
- `trong bối cảnh trí tuệ nhân tạo đang phát triển mạnh mẽ`
- `thế giới kỳ diệu`
- `cuộc cách mạng`
- `kỷ nguyên số`
- `chìa khóa mở ra`
- `đóng vai trò vô cùng quan trọng`
- `có thể nói rằng`
- `không thể phủ nhận rằng`
- `nhìn chung, qua bài viết này`
- `hãy tưởng tượng bạn đang bước vào`
- `bước tiến vượt bậc`
- `vô cùng mạnh mẽ`

## 5. Công thức toán trong Markdown

- Dùng `$...$` cho công thức cùng dòng và `$$...$$` trên dòng riêng cho công thức khối.
- Trong công thức cùng dòng, luôn viết `\mid` thay cho ký tự `|` (ví dụ: `$P(y \mid x)$`) để trình phân tích bảng Markdown không bị lỗi.
- Sau mỗi công thức trọng tâm, giải thích đầy đủ từng ký hiệu, kích thước vector hoặc ma trận, đầu vào, đầu ra, ý nghĩa và giả định.
