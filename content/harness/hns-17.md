---
id: hns-17
title: Logging, tracing và observability
format: lecture
---

Agent nộp một báo cáo sai. Câu hỏi đầu tiên luôn là: sai từ lượt nào, và lúc đó mô hình đã nhìn thấy gì? Nếu harness không ghi lại, bạn chỉ còn cách chạy lại và hy vọng lỗi xuất hiện lần nữa. Với agent, mỗi lần chạy có thể đi một đường khác, nên "chạy lại xem sao" thường không tái hiện được lỗi. Nhật ký đầy đủ là thứ duy nhất cho bạn nhìn lại đúng lần chạy đã hỏng.

## Ghi lại những gì

Mỗi sự kiện trong vòng lặp là một dòng nhật ký:

- **Gọi mô hình**: lượt thứ mấy, mô hình nào, token vào và ra, độ trễ, lý do kết thúc phản hồi.
- **Mô hình xin gọi công cụ**: tên công cụ, tham số đầy đủ, lý do mô hình nêu.
- **Kiểm tra quyền**: quyết định cho phép, hỏi hay chặn, và luật nào quyết định.
- **Chạy công cụ**: thời gian chạy, số lần thử lại, kết quả tóm tắt, lỗi nếu có.
- **Người duyệt**: ai duyệt, đồng ý hay từ chối, lúc nào.
- **Kiểm tra kết quả**: các vấn đề tìm thấy.
- **Kết thúc**: lý do dừng, tổng token, tổng chi phí.

Ngoài nhật ký sự kiện, nên lưu riêng toàn bộ prompt đã gửi ở mỗi lượt, để khi cần biết vì sao mô hình quyết định một điều gì đó, bạn đọc được đúng thứ nó đã đọc.

## Trace và span

Cách tổ chức phổ biến lấy từ hệ thống phân tán: cả lần chạy là một **trace**, mỗi lần gọi mô hình hay gọi công cụ là một **span** nằm trong đó, có thời điểm bắt đầu, kết thúc và thuộc tính. Agent con là một nhánh con. Với lần chạy thô của nhiệm vụ mẫu:

```stack
Trace: lần chạy thô | 7 lượt, dừng vì mô hình báo xong
Lượt 4 | một span gọi mô hình, một span công cụ
Span gọi mô hình | xin read_csv file TP.HCM
*Span công cụ read_csv | lỗi, chi tiết chỉ có chữ Error
caption: Từ trên xuống: trace chứa các lượt, mỗi lượt chứa các span. Span tô màu là chỗ lỗi bắt đầu.
```

OpenTelemetry, bộ chuẩn mở cho log, trace và số đo, có các quy ước đặt tên riêng cho ứng dụng AI tạo sinh, ví dụ `gen_ai.request.model` cho tên mô hình, `gen_ai.usage.input_tokens` và `gen_ai.usage.output_tokens` cho số token, và một loại span `execute_tool` cho lời gọi công cụ. Dùng tên chuẩn thì dữ liệu đưa được vào nhiều công cụ theo dõi khác nhau. Các quy ước này vẫn ở trạng thái đang phát triển (development) và đã chuyển sang một kho riêng, nên kiểm tra phiên bản khi dùng.

## Đọc nhật ký để tìm lỗi

Mô phỏng dưới đây là mô phỏng gỡ lỗi harness của khóa học; "mô hình" trong đó là một kịch bản viết sẵn, nên nhật ký cho thấy cách đọc lỗi chứ không đo một mô hình thật. Chọn "Harness thô", bấm vào từng dòng trong nhật ký để xem chi tiết, trạng thái tại thời điểm đó và số token của lượt đó.

```sim
harness-debugger
```

Một quy trình tìm lỗi đi ngược từ kết quả:

1. **Bắt đầu từ kiểm tra hỏng.** "Có đủ ba chi nhánh: hỏng, báo cáo chỉ có Hà Nội, Đà Nẵng".
2. **Tìm sự kiện làm thiếu dữ liệu.** Lượt 4, đọc file TP.HCM, harness trả `Lỗi` với chi tiết chỉ có chữ `Error`.
3. **Xem mô hình đã thấy gì ngay sau đó.** Lượt 5, mô hình viết "Không đọc được file TP.HCM, dùng các file còn lại".
4. **Phân loại nguyên nhân.** Mô hình quyết định hợp lý với thông tin nó có. Lỗi nằm ở harness: thông báo lỗi vô nghĩa và không tự thử lại.

Bước 4 là lý do phải ghi đủ. Không có nhật ký, bạn sẽ đổ cho mô hình và đi sửa prompt, trong khi chỗ cần sửa là bộ điều phối.

Nhật ký cũng giải thích con số. Kiểm tra tổng báo hỏng: báo cáo ghi 73 triệu. Cộng các kết quả công cụ trong nhật ký: 28,5 triệu ở lượt 2, 13,5 triệu ở lượt 3, 31 triệu ở lượt 5. 28,5 + 13,5 + 31 = 73. Lượt 5 đọc `ban_hang_2026-10_hanoi.csv`, file tháng 10. Một lỗi thiếu chi nhánh và một lỗi lẫn tháng cùng tạo ra con số 73, và chỉ nhật ký tách được hai lỗi đó.

## Từ một lần chạy tới hàng nghìn lần chạy

Khi agent chạy thật, bạn không đọc từng nhật ký. Bạn tổng hợp thành số đo: tỉ lệ thành công, số lượt trung bình, token và chi phí mỗi lần, độ trễ, tần suất mỗi loại lỗi, công cụ nào lỗi nhiều nhất. Một thay đổi ở harness được đánh giá bằng việc các số này thay đổi ra sao, và đó là chủ đề của bài [Đánh giá agent bằng trạng thái cuối](/#/lesson/hns-19).

> [!deep] Đào sâu: lưu prompt từng lượt tốn bao nhiêu
> Lần chạy đầy đủ trong mô phỏng gửi tổng cộng 28.480 token qua 10 lượt. Nếu lưu nguyên prompt của từng lượt, nhật ký chứa 28.480 token văn bản cho mỗi lần chạy. Nhưng prompt lượt sau chỉ là prompt lượt trước cộng thêm phần mới, nên lưu mỗi tin nhắn một lần là đủ dựng lại prompt của mọi lượt: 3.730 token, đúng bằng prompt của lượt cuối. Cách này chỉ đúng khi harness không sửa lịch sử; nếu có nén context hay xóa kết quả cũ, ghi luôn sự kiện sửa đó vào nhật ký.

> [!warn] Cần lưu ý
> - Nhật ký chứa dữ liệu thật: nội dung file, câu hỏi của người dùng, có thể cả thông tin cá nhân. Che khóa bí mật trước khi ghi, giới hạn ai được đọc, đặt thời hạn xóa.
> - Đừng chỉ ghi phần mô hình viết. Lỗi của harness, như một lần chặn quyền với lời nhắn tệ, chỉ thấy được nếu bạn ghi cả quyết định của harness.

## Tự kiểm tra

**1.** Trong lần chạy thô, sự kiện nào là gốc của việc báo cáo thiếu TP.HCM, và bộ phận nào của harness cần sửa?

> [!solution] Lời giải
> Sự kiện ở lượt 4: đọc file TP.HCM bị lỗi, harness chỉ trả về `Error`. Cần sửa bộ điều phối: trả lỗi rõ nghĩa nói đây là lỗi tạm thời, và tự thử lại có lùi thời gian trước khi báo cho mô hình.

**2.** Bạn muốn biết mỗi lần chạy tốn bao nhiêu tiền và công cụ nào làm tốn nhiều token nhất. Nhật ký cần những trường nào?

> [!solution] Lời giải
> Với mỗi lần gọi mô hình: tên mô hình, token vào, token ra, có dùng lưu đệm prompt không. Với mỗi lần gọi công cụ: tên công cụ và kích thước kết quả tính bằng token, vì kết quả đó sẽ nằm trong các lượt sau. Kết hợp với bảng giá là tính được chi phí theo lần chạy và theo công cụ.

**3.** Vì sao nên ghi cả quyết định kiểm tra quyền và luật đã quyết định, chứ không chỉ ghi lời gọi công cụ?

> [!solution] Lời giải
> Khi agent làm hỏng, cần biết hành động đó được phép theo luật nào, hay bị chặn theo luật nào. Nếu một lệnh nguy hiểm được chạy, nhật ký chỉ ra luật quá rộng để sửa. Nếu agent bị kẹt vì liên tục bị chặn, nhật ký chỉ ra luật quá chặt hoặc lời nhắn khi chặn không đủ rõ.

**4.** Báo cáo của lần chạy thô ghi 73 triệu, trong khi tổng đúng là 79,95 triệu. Dùng các con số trong nhật ký, tách phần chênh lệch thành hai lỗi.

> [!solution] Lời giải
> Báo cáo thiếu TP.HCM, 37,95 triệu, và thừa file tháng 10 của Hà Nội, 31 triệu. 79,95 − 37,95 + 31 = 73. Phần chênh 79,95 − 73 = 6,95 triệu là hiệu của hai lỗi, 37,95 − 31. Chỉ nhìn con số tổng thì tưởng chỉ lệch nhỏ, nhưng thật ra có hai lỗi lớn bù trừ cho nhau.

> [!sources]
> - OpenTelemetry, [Semantic conventions for generative AI](https://github.com/open-telemetry/semantic-conventions-genai), kho đặc tả, truy cập 23/12/2026.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
