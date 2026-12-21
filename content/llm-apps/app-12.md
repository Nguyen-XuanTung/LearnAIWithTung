---
id: app-12
title: Model routing
format: lecture
---

Phần lớn câu hỏi gửi tới chatbot học vụ là câu dễ: "thư viện chủ nhật có mở không". Một số ít là câu khó: "em học song ngành, rớt một môn chung của hai ngành, thì tính điểm ngành nào?". Dùng mô hình lớn nhất cho mọi câu là trả giá cao cho những câu không cần. **Model routing** là chọn mô hình cho từng yêu cầu: câu dễ cho mô hình nhỏ, rẻ, nhanh; câu khó cho mô hình lớn.

## Tính tay số tiền tiết kiệm

Giá giả định: mô hình lớn 3 USD vào và 15 USD ra mỗi triệu token, mô hình nhỏ 0,25 USD vào và 1,25 USD ra. Mỗi yêu cầu 1.000 token vào, 200 token ra.

- Mô hình lớn: $0{,}003 + 0{,}003 = 0{,}006$ USD mỗi yêu cầu.
- Mô hình nhỏ: $0{,}00025 + 0{,}00025 = 0{,}0005$ USD mỗi yêu cầu.

Với 10.000 yêu cầu mỗi ngày, dùng toàn mô hình lớn hết 60 USD. Chuyển 70% sang mô hình nhỏ: $7.000 \times 0{,}0005 + 3.000 \times 0{,}006 = 3{,}5 + 18 = 21{,}5$ USD. Giảm khoảng 64%, chưa tính chi phí của chính bộ định tuyến.

## Ba cách định tuyến

**Theo quy tắc.** Code quyết định dựa trên loại việc: phân loại email dùng mô hình nhỏ, viết phản hồi khiếu nại dùng mô hình lớn. Đơn giản, dễ hiểu, nhưng không nhìn vào độ khó của từng câu.

**Bằng một bộ phân loại.** Một mô hình nhỏ, hoặc một bộ phân loại huấn luyện riêng, đọc câu hỏi và đoán nên gửi cho mô hình nào. RouteLLM (Ong và cộng sự, 2024) học bộ định tuyến từ dữ liệu người dùng so sánh câu trả lời của các mô hình, và báo cáo tiết kiệm hơn 2 lần chi phí trong một số trường hợp mà chất lượng không giảm đáng kể.

**Theo bậc thang.** Thử mô hình nhỏ trước, kiểm tra kết quả, không đạt thì chuyển lên mô hình lớn. Cần một cách kiểm tra đáng tin: JSON đúng schema, code chạy qua test, câu trả lời có trích dẫn thật. Câu nào phải lên mô hình lớn thì tốn cả hai lần gọi.

## Định tuyến để chạy bền

Routing không chỉ để tiết kiệm. Khi nhà cung cấp chính bị lỗi hoặc quá tải, chuyển sang một mô hình dự phòng giúp ứng dụng không chết hẳn. Nhưng mô hình dự phòng cũng phải được thử trên bộ đánh giá: cùng một prompt có thể cho kết quả khác nhau đáng kể trên hai mô hình.

> [!warn] Cần lưu ý
> - Định tuyến sai một câu khó sang mô hình nhỏ là trả lời sai, và người dùng không biết vì sao lúc này tốt lúc kia tệ.
> - Mỗi nhánh cần được đánh giá riêng. Tỉ lệ đúng trung bình cao có thể che một nhánh rất tệ.
> - Prompt viết cho mô hình này chưa chắc hợp với mô hình kia.

## Tự kiểm tra

**1.** Với số liệu trong bài, nếu chỉ chuyển được 40% yêu cầu sang mô hình nhỏ, chi phí mỗi ngày là bao nhiêu?

> [!solution] Lời giải
> $4.000 \times 0{,}0005 + 6.000 \times 0{,}006 = 2 + 36 = 38$ USD, giảm khoảng 37% so với 60 USD.

**2.** Theo cách bậc thang, 70% yêu cầu đạt ngay ở mô hình nhỏ, 30% phải lên mô hình lớn. Tính chi phí mỗi ngày cho 10.000 yêu cầu, và so với định tuyến bằng bộ phân loại hoàn hảo ở phần tính tay.

> [!solution] Lời giải
> Mọi yêu cầu đều qua mô hình nhỏ: $10.000 \times 0{,}0005 = 5$ USD. 3.000 yêu cầu lên mô hình lớn: $3.000 \times 0{,}006 = 18$ USD. Tổng 23 USD, đắt hơn 21,5 USD một chút vì các câu khó tốn cả hai lần gọi, đổi lại không cần bộ phân loại và có bước kiểm tra kết quả.

> [!sources]
> - Ong và cộng sự, [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665), 2024.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024, phần về định tuyến (routing).
