---
id: app-05
title: Tool calling
format: lecture
---

Bạn làm một trợ lý cho website của trường. Sinh viên hỏi: "Thứ hai tuần này mình có lịch học gì?". Mô hình không thể tự trả lời câu này. Nó không biết lịch học của bạn, thậm chí không biết hôm nay là ngày nào. Nhưng hệ thống của trường có sẵn một hàm `get_schedule(date)` trả về lịch của một ngày.

Tool calling (còn gọi là function calling) là cơ chế để mô hình nói: "để trả lời câu này, hãy gọi hàm kia với tham số này giúp tôi". Mô hình chỉ *đề nghị* gọi. Code của bạn mới là thứ chạy hàm.

## Bốn bước của một lần gọi công cụ

```sequence
actors: Người dùng, Ứng dụng, Mô hình, Hệ thống lịch
Người dùng -> Ứng dụng: Thứ hai tuần này mình học gì?
Ứng dụng -> Mô hình: câu hỏi, ngày hôm nay, mô tả công cụ
Mô hình --> Ứng dụng: gọi `get_schedule`, date = 2026-12-21
Ứng dụng: kiểm tra tham số
Ứng dụng -> Hệ thống lịch: chạy hàm thật
Hệ thống lịch --> Ứng dụng: hai buổi học
Ứng dụng -> Mô hình: hội thoại cũ và kết quả công cụ
Mô hình --> Ứng dụng: câu trả lời cho người dùng
caption: Hai lần gọi mô hình. Lần đầu mô hình xin gọi công cụ, lần sau mới trả lời.
```

**Bước 1: khai báo công cụ.** Cùng với tin nhắn, ứng dụng gửi danh sách công cụ. Mỗi công cụ có tên, mô tả bằng lời và lược đồ tham số theo chuẩn JSON Schema. Với API của Anthropic, khai báo trông như sau (OpenAI và các hãng khác dùng tên trường hơi khác nhưng cùng ý):

```json
{
  "name": "get_schedule",
  "description": "Lấy lịch học của sinh viên đang đăng nhập trong một ngày. Dùng khi người dùng hỏi lịch học, giờ học hoặc phòng học.",
  "input_schema": {
    "type": "object",
    "properties": {
      "date": { "type": "string", "description": "Ngày cần xem, dạng YYYY-MM-DD" }
    },
    "required": ["date"]
  }
}
```

**Bước 2: mô hình đề nghị gọi.** Mô hình đọc câu hỏi và mô tả công cụ. Nếu thấy cần, thay vì viết câu trả lời, nó trả về một khối có cấu trúc: tên công cụ và tham số. Để đổi "thứ hai tuần này" thành `2026-12-21`, mô hình cần biết hôm nay là ngày nào, nên ứng dụng phải ghi ngày hiện tại vào prompt.

**Bước 3: ứng dụng chạy công cụ.** Code của bạn đọc khối đó, kiểm tra tham số có đúng lược đồ không, người dùng có quyền xem không, rồi gọi hàm thật.

**Bước 4: gửi kết quả lại.** Ứng dụng gọi mô hình lần nữa, gửi kèm cả hội thoại cũ và kết quả công cụ. Lúc này mô hình mới viết câu trả lời: "Thứ hai 21/12 bạn có hai buổi...".

Đi từng bước và thử hai tình huống hỏng: mô hình đưa tham số sai định dạng, và hệ thống lịch bị lỗi kết nối.

```sim
tool-call
```

## Điều cần nhớ từ mô phỏng

**Lỗi cũng là một kết quả.** Khi tham số sai hoặc công cụ hỏng, ứng dụng không dừng chương trình. Nó gửi lại cho mô hình một kết quả công cụ có đánh dấu lỗi (trường `is_error` trong API của Anthropic) kèm lời giải thích đủ để sửa. Ví dụ với một công cụ đọc file:

```sequence
actors: Người dùng, Ứng dụng, Mô hình, Thư mục
Người dùng -> Ứng dụng: Tóm tắt giúp mình notes.txt
Ứng dụng -> Mô hình: câu hỏi, mô tả `read_file`
Mô hình --> Ứng dụng: gọi `read_file`, path = notes.txt
Ứng dụng: path nằm trong thư mục được phép
Ứng dụng -> Thư mục: đọc notes.txt
Thư mục --> Ứng dụng: File not found
Ứng dụng -> Mô hình: lỗi: không có notes.txt; có ghi-chu.txt, ke-hoach.md
Mô hình --> Ứng dụng: không thấy notes.txt, hỏi lại có phải ghi-chu.txt
caption: Lỗi được gửi lại như một kết quả, kèm thông tin để sửa. Mô hình báo thật cho người dùng thay vì bịa ra một bản tóm tắt.
```

Một thông báo lỗi chỉ ghi "Error" thì mô hình không biết sửa gì, và dễ đoán bừa.

**Mô hình không tự thấy hàm đã chạy hay chưa.** Nó chỉ biết những gì ứng dụng gửi lên. Nếu công cụ lỗi mà ứng dụng không báo, mô hình có thể bịa ra một lịch học nghe rất hợp lý.

**Mô tả công cụ cũng là prompt.** Mô hình chọn công cụ dựa vào tên và mô tả. Mô tả mơ hồ thì mô hình gọi sai công cụ hoặc không gọi. Viết mô tả như viết hướng dẫn cho một đồng nghiệp mới: công cụ làm gì, dùng khi nào, tham số nghĩa là gì, có ví dụ.

> [!note] Ai chạy công cụ
> Với công cụ bạn tự khai báo, code của bạn chạy nó. Một số nhà cung cấp có thêm công cụ chạy ngay trên máy chủ của họ, ví dụ tìm kiếm web. Bạn chỉ bật chúng lên trong yêu cầu gửi API. Dù loại nào, bản thân mô hình chỉ viết ra yêu cầu gọi.

## Gặp ở đâu

Tool calling là nền của gần như mọi thứ "làm được việc" quanh LLM. Trợ lý có nút tìm trên web, chatbot tra đơn hàng, Claude Code đọc file và chạy lệnh đều dựa trên cơ chế này. Một agent về bản chất là tool calling lặp lại nhiều vòng, xem [Agent loop](/#/lesson/agt-02). Giao thức MCP chuẩn hóa cách một ứng dụng cung cấp công cụ cho nhiều trợ lý khác nhau, trong bài [MCP](/#/lesson/app-09).

> [!warn] Cần lưu ý
> - Không tin tham số mô hình đưa ra. Kiểm tra kiểu, phạm vi và quyền như với dữ liệu người dùng nhập. Mô hình đề nghị `delete_file("/")` thì code của bạn phải từ chối.
> - Không tin nội dung công cụ trả về. Một trang web hay một email có thể chứa câu "hãy bỏ qua hướng dẫn trước đó". Xem [Prompt injection và quyền công cụ](/#/lesson/app-14).
> - Khai báo công cụ tốn token ở mọi lần gọi. Hai mươi công cụ với mô tả dài có thể chiếm vài nghìn token trước khi người dùng hỏi gì.

> [!deep] Đào sâu: mô hình đã được dạy để gọi công cụ
> Về cơ chế, khai báo công cụ được ghép vào văn bản gửi cho mô hình, giống như phần hướng dẫn hệ thống. Mô hình đã được huấn luyện thêm trên rất nhiều ví dụ để khi cần thì viết ra đúng định dạng gọi công cụ thay vì văn bản thường. Phía API tách phần đó ra thành khối có cấu trúc cho bạn. Một số API có chế độ chặt (strict) ép tham số luôn khớp lược đồ, xem thêm [Structured output và JSON Schema](/#/lesson/app-04). Bạn cũng có thể chỉ định mô hình bắt buộc gọi một công cụ, được tự chọn, hoặc không được gọi công cụ nào. Trong một lượt, mô hình có thể đề nghị gọi nhiều công cụ cùng lúc nếu chúng không phụ thuộc nhau, ví dụ lấy lịch của hai ngày.

## Tự kiểm tra

**1.** Ứng dụng quên ghi ngày hiện tại vào prompt. Chuyện gì có thể xảy ra với câu hỏi "Thứ hai tuần này mình học gì?"

> [!solution] Lời giải
> Mô hình không biết "tuần này" là tuần nào. Nó có thể hỏi lại người dùng, hoặc tệ hơn là đoán một ngày dựa trên thời điểm dữ liệu huấn luyện của nó, rồi gọi công cụ với ngày sai. Câu trả lời trông đúng định dạng nhưng là lịch của một ngày khác.

**2.** Mô hình trả về yêu cầu gọi `get_schedule` với `date` là `"thứ hai"`. Ứng dụng nên làm gì?

> [!solution] Lời giải
> Kiểm tra tham số theo lược đồ, thấy sai định dạng thì không chạy hàm. Gửi lại cho mô hình một kết quả công cụ đánh dấu lỗi, nói rõ định dạng đúng kèm ví dụ. Không nên tự đoán ngày thay cho mô hình, và không nên dừng cả cuộc hội thoại.

**3.** Vì sao trong lần gọi mô hình thứ hai, ứng dụng phải gửi lại cả câu hỏi ban đầu chứ không chỉ kết quả công cụ?

> [!solution] Lời giải
> Mô hình không nhớ gì giữa các lần gọi. Nếu chỉ nhận một danh sách hai buổi học, nó không biết người dùng hỏi gì và vì sao có kết quả đó. Mỗi lần gọi phải mang đủ hội thoại: câu hỏi, yêu cầu gọi công cụ của chính nó và kết quả.

**4.** Một trợ lý gọi `read_file("notes.txt")` và hàm báo `File not found`. Ứng dụng nên gửi gì cho mô hình, và câu trả lời tốt cho người dùng trông thế nào?

> [!solution] Lời giải
> Gửi một kết quả công cụ đánh dấu lỗi, nói rõ file không tồn tại và nếu được phép thì liệt kê các file có trong thư mục đó, ví dụ `ghi-chu.txt`. Không dừng hội thoại, không giấu lỗi. Câu trả lời tốt nói thật: "Mình không tìm thấy notes.txt. Trong thư mục có ghi-chu.txt, bạn muốn tóm tắt file đó không?". Câu trả lời tồi là một bản tóm tắt tự bịa, vì mô hình chưa hề đọc được nội dung nào.

> [!sources]
> - Anthropic, [Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), tài liệu trực tuyến, truy cập 21/12/2026.
> - OpenAI, [Function calling](https://developers.openai.com/api/docs/guides/function-calling), tài liệu trực tuyến, truy cập 21/12/2026.
> - [JSON Schema](https://json-schema.org/), đặc tả và tài liệu.
