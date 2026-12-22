---
id: app-11
title: Chi phí và độ trễ
format: lecture
---

Bản demo chatbot học vụ chạy tốt, mỗi câu hỏi tốn chưa tới hai xu. Rồi trường muốn mở cho 20.000 sinh viên. Hóa đơn tháng sẽ là bao nhiêu? Và khi 500 người hỏi cùng lúc lúc 8 giờ sáng ngày đăng ký học phần, mỗi người chờ bao lâu? Hai câu hỏi này quyết định ứng dụng có sống được hay không.

## Ước lượng chi phí

Chi phí một lần gọi là số token vào nhân giá token vào, cộng số token ra nhân giá token ra. Với giá giả định 3 USD mỗi triệu token vào và 15 USD mỗi triệu token ra, một câu hỏi gửi 3.000 token, gồm hướng dẫn và đoạn quy chế, nhận về 300 token:

$$
\begin{aligned}
&3.000 \times \frac{3}{1.000.000} + 300 \times \frac{15}{1.000.000} \\
&= 0{,}009 + 0{,}0045 = 0{,}0135 \text{ USD}
\end{aligned}
$$

Với 2.000 câu hỏi mỗi ngày: 27 USD mỗi ngày, khoảng 810 USD mỗi tháng 30 ngày. Giá thật tùy mô hình, xem bảng giá hiện hành.

Token ra đắt gấp 5 lần token vào, nhưng mỗi câu gửi vào nhiều gấp 10 lần số nhận về. Phần token vào là $0{,}009 / 0{,}0135 \approx 67\%$ hóa đơn.

Những thứ làm con số này phình ra mà bản demo không cho thấy:

- **Hội thoại nhiều lượt:** mỗi lượt gửi lại lịch sử, xem [Gọi mô hình qua API](/#/lesson/app-01).
- **Gọi lại khi lỗi:** mỗi lần thử lại là một lần trả tiền.
- **Agent:** một nhiệm vụ là nhiều lần gọi, mỗi lần mang theo context ngày càng dài, xem [Ngân sách bước, token và chi phí](/#/lesson/hns-15).
- **Phần suy nghĩ của mô hình suy luận:** tính như token ra, xem [Mô hình suy luận](/#/lesson/llm-11).

## Các núm để giảm chi phí

- **Cache phần đầu prompt**, như hướng dẫn và tài liệu cố định. Đổi lại phải sắp xếp prompt cẩn thận, xem [Caching](/#/lesson/app-10).
- **Gửi ít tài liệu hơn**, như top-k từ 5 xuống 3. Có thể sót thông tin.
- **Giới hạn độ dài câu trả lời**, như tối đa 5 câu. Câu trả lời phức tạp bị cắt ngắn.
- **Mô hình nhỏ cho câu dễ**, xem [Model routing](/#/lesson/app-12). Cần phân loại đúng câu nào dễ.
- **Xử lý theo lô cho việc không gấp**, như phân loại email cũ qua đêm. Phải chờ: OpenAI cho biết kết quả trong vòng 24 giờ, giảm 50% giá.

Tính thử hai núm gửi ít tài liệu hơn và giới hạn độ dài câu trả lời, với cùng giá và lượng câu hỏi:

![Bốn cột hóa đơn tháng tách token vào và token ra: hiện tại 810, gửi 2.000 token vào 630, trả lời 150 token 675, cả hai 495 USD](/images/fig/app/monthly-bill.png "Hóa đơn tháng với giá giả định 3 USD và 15 USD mỗi triệu token vào và ra, 2.000 câu hỏi mỗi ngày.")

Cắt 1.000 token vào bớt 180 USD, cắt 150 token ra bớt 135 USD. Ở đây cắt phần vào lợi hơn, dù mỗi token ra đắt hơn.

## Độ trễ

Bài [Inference](/#/lesson/llm-08) đã tách thời gian chờ thành hai phần: chờ token đầu tiên và thời gian viết ra. Ở mức ứng dụng, thêm vài nguồn nữa:

- **Các bước nối tiếp nhau.** Gọi mô hình viết lại câu hỏi 1 giây, tìm tài liệu 0,3 giây, gọi mô hình trả lời 4 giây: tổng 5,3 giây. Bước nào chạy song song được thì cho chạy song song.
- **Hàng đợi và giới hạn tốc độ** lúc đông người. Cần thử tải trước ngày đăng ký học phần.
- **Streaming** không làm tổng thời gian ngắn lại, nhưng người dùng thấy chữ sau chưa tới một giây thay vì nhìn màn hình trống.

> [!note] Đo trước khi tối ưu
> Ghi lại cho mỗi lần gọi: số token vào, số token ra, số token trúng cache, thời gian tới token đầu tiên, tổng thời gian. Không có số liệu thì không biết nên vặn núm nào. Xem [Logging, tracing và observability](/#/lesson/hns-17).

## Tự kiểm tra

**1.** Với số liệu trong bài, nếu cắt đoạn quy chế để mỗi câu hỏi chỉ gửi 2.000 token vào, chi phí mỗi tháng giảm bao nhiêu?

> [!solution] Lời giải
> Mỗi câu: $2.000 \times 3 / 1.000.000 + 0{,}0045 = 0{,}006 + 0{,}0045 = 0{,}0105$ USD. Mỗi ngày 2.000 câu: 21 USD. Mỗi tháng 630 USD, giảm 180 USD so với 810 USD.

**2.** Mỗi đêm trường cần phân loại 50.000 email tồn trong ngày. Bạn chọn gọi API thông thường hay xử lý theo lô? Vì sao?

> [!solution] Lời giải
> Xử lý theo lô, nếu nhà cung cấp có. Việc này không cần kết quả ngay, chờ vài giờ không sao, mà giá có thể giảm một nửa và ít lo giới hạn tốc độ hơn.

**3.** Bước viết lại câu hỏi trong mục độ trễ là một lần gọi mô hình nữa, giả sử 500 token vào và 50 token ra. Với giá và lượng câu hỏi trong bài, mỗi tháng tốn thêm bao nhiêu?

> [!solution] Lời giải
> Mỗi câu: $500 \times 3 / 1.000.000 + 50 \times 15 / 1.000.000 = 0{,}0015 + 0{,}00075 = 0{,}00225$ USD. Mỗi tháng $0{,}00225 \times 2.000 \times 30 = 135$ USD, và mỗi câu chờ thêm khoảng 1 giây. Bước này chỉ đáng giữ nếu nó làm bước tìm trúng hơn rõ rệt.

> [!sources]
> - OpenAI, [Batch API guide](https://developers.openai.com/api/docs/guides/batch), tài liệu trực tuyến, truy cập 23/12/2026.
> - Anthropic, [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), tài liệu trực tuyến, truy cập 23/12/2026.
> - Kwon và cộng sự, [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023.
