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

![Hai đường chi phí mỗi ngày giảm dần theo phần trăm yêu cầu xong ở mô hình nhỏ; ở 70%, bộ phân loại hoàn hảo 21,5 USD, bậc thang 23 USD](/images/fig/app/routing-cost.png "Chi phí mỗi ngày cho 10.000 yêu cầu với giá giả định ở trên. Hai đường gặp nhau ở 100%, khi không câu nào phải lên mô hình lớn.")

Ở 70%, bậc thang tốn 23 USD, hơn bộ phân loại hoàn hảo 1,5 USD. Khoản chênh là 3.000 lần gọi mô hình nhỏ bị bỏ đi: $3.000 \times 0{,}0005 = 1{,}5$ USD. Đổi lại, bậc thang không cần bộ phân loại và có bước kiểm tra kết quả.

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

**2.** Theo cách bậc thang, 80% yêu cầu đạt ngay ở mô hình nhỏ. Tính chi phí mỗi ngày cho 10.000 yêu cầu, và so với bộ phân loại hoàn hảo cũng chuyển 80% sang mô hình nhỏ.

> [!solution] Lời giải
> Bậc thang: mọi yêu cầu qua mô hình nhỏ, $10.000 \times 0{,}0005 = 5$ USD, cộng 2.000 yêu cầu lên mô hình lớn, $2.000 \times 0{,}006 = 12$ USD. Tổng 17 USD. Bộ phân loại hoàn hảo: $8.000 \times 0{,}0005 + 12 = 4 + 12 = 16$ USD. Chênh 1 USD, đúng bằng 2.000 lần gọi nhỏ bị bỏ đi.

**3.** Phần tính tay chưa tính chi phí của chính bộ định tuyến. Giả sử bộ phân loại là một lần gọi mô hình nhỏ với 400 token vào và 4 token ra cho mỗi yêu cầu. Chi phí mỗi ngày ở mức 70% thành bao nhiêu, và còn rẻ hơn bậc thang không?

> [!solution] Lời giải
> Mỗi lần phân loại: $400 \times 0{,}25 / 1.000.000 + 4 \times 1{,}25 / 1.000.000 = 0{,}0001 + 0{,}000005 = 0{,}000105$ USD. Với 10.000 yêu cầu: khoảng 1,05 USD. Tổng $21{,}5 + 1{,}05 \approx 22{,}55$ USD, vẫn rẻ hơn 23 USD của bậc thang một chút, nếu bộ phân loại không chọn sai.

> [!sources]
> - Ong và cộng sự, [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665), 2024.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024, phần về định tuyến (routing).
