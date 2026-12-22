---
id: hns-17
title: Logging, tracing và observability
format: lecture
---

Agent nộp một báo cáo sai. Câu hỏi đầu tiên luôn là: sai từ lượt nào, và lúc đó mô hình đã nhìn thấy gì? Nếu harness không ghi lại, bạn chỉ còn cách chạy lại và hy vọng lỗi xuất hiện lần nữa. Với agent, mỗi lần chạy có thể đi một đường khác, nên "chạy lại xem sao" thường không tái hiện được lỗi. Nhật ký đầy đủ là thứ duy nhất cho bạn nhìn lại đúng lần chạy đã hỏng.

## Ghi lại những gì

Mỗi sự kiện trong vòng lặp là một dòng nhật ký:

| Sự kiện | Nên ghi |
|---|---|
| Gọi mô hình | lượt thứ mấy, mô hình nào, token vào và ra, độ trễ, lý do kết thúc phản hồi |
| Mô hình xin gọi công cụ | tên công cụ, tham số đầy đủ, lý do mô hình nêu |
| Kiểm tra quyền | quyết định cho phép, hỏi hay chặn, và luật nào quyết định |
| Chạy công cụ | thời gian chạy, số lần thử lại, kết quả tóm tắt, lỗi nếu có |
| Người duyệt | ai duyệt, đồng ý hay từ chối, lúc nào |
| Kiểm tra kết quả | các vấn đề tìm thấy |
| Kết thúc | lý do dừng, tổng token, tổng chi phí |

Ngoài nhật ký sự kiện, nên lưu riêng toàn bộ prompt đã gửi ở mỗi lượt, để khi cần biết vì sao mô hình quyết định một điều gì đó, bạn đọc được đúng thứ nó đã đọc.

## Trace và span

Cách tổ chức phổ biến lấy từ hệ thống phân tán: cả lần chạy là một **trace**, mỗi lần gọi mô hình hay gọi công cụ là một **span** nằm trong đó, có thời điểm bắt đầu, kết thúc và thuộc tính. Agent con là một nhánh con. Nhìn trace như nhìn một cây: lần chạy, các lượt, trong mỗi lượt là lời gọi mô hình và các công cụ.

OpenTelemetry, bộ chuẩn mở cho log, trace và số đo, có các quy ước đặt tên riêng cho ứng dụng AI tạo sinh, ví dụ `gen_ai.request.model` cho tên mô hình, `gen_ai.usage.input_tokens` và `gen_ai.usage.output_tokens` cho số token. Dùng tên chuẩn thì dữ liệu đưa được vào nhiều công cụ theo dõi khác nhau. Các quy ước này vẫn đang được phát triển, nên kiểm tra phiên bản khi dùng.

## Đọc nhật ký để tìm lỗi

Mô phỏng dưới đây là mô phỏng gỡ lỗi harness của khóa học. Chọn "Harness thô", bấm vào từng dòng trong nhật ký để xem chi tiết, trạng thái tại thời điểm đó và số token của lượt đó.

```sim
harness-debugger
```

Một quy trình tìm lỗi đi ngược từ kết quả:

1. **Bắt đầu từ kiểm tra hỏng.** "Có đủ ba chi nhánh: hỏng, báo cáo chỉ có Hà Nội, Đà Nẵng".
2. **Tìm sự kiện làm thiếu dữ liệu.** Lượt 4, đọc file TP.HCM, harness trả `Lỗi` với chi tiết chỉ có chữ `Error`.
3. **Xem mô hình đã thấy gì ngay sau đó.** Lượt 5, mô hình viết "Không đọc được file TP.HCM, dùng các file còn lại".
4. **Phân loại nguyên nhân.** Mô hình quyết định hợp lý với thông tin nó có. Lỗi nằm ở harness: thông báo lỗi vô nghĩa và không tự thử lại.

Bước 4 là lý do phải ghi đủ. Không có nhật ký, bạn sẽ đổ cho mô hình và đi sửa prompt, trong khi chỗ cần sửa là bộ điều phối.

## Từ một lần chạy tới hàng nghìn lần chạy

Khi agent chạy thật, bạn không đọc từng nhật ký. Bạn tổng hợp thành số đo: tỉ lệ thành công, số lượt trung bình, token và chi phí mỗi lần, độ trễ, tần suất mỗi loại lỗi, công cụ nào lỗi nhiều nhất. Một thay đổi ở harness được đánh giá bằng việc các số này thay đổi ra sao, và đó là chủ đề của bài [Đánh giá agent bằng trạng thái cuối](/#/lesson/hns-19).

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

> [!sources]
> - OpenTelemetry, [Semantic conventions for generative AI systems](https://opentelemetry.io/docs/specs/semconv/gen-ai/), tài liệu trực tuyến, truy cập 21/12/2026.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
