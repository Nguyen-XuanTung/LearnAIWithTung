---
id: llm-06
title: Pretraining và post-training
format: lecture
---

Gõ "Thủ đô của Pháp là gì?" cho một mô hình vừa học xong từ dữ liệu web, nó có thể viết tiếp "Thủ đô của Đức là gì? Thủ đô của Ý là gì?", vì trên web câu hỏi như vậy hay nằm trong một danh sách câu hỏi. Mô hình không sai: nó đang viết tiếp văn bản, đúng như được dạy. Để thành một trợ lý biết trả lời, mô hình cần thêm một giai đoạn huấn luyện nữa. LLM được làm ra qua hai giai đoạn lớn: **pretraining** và **post-training**.

## Giai đoạn 1: pretraining

Mô hình đọc hàng nghìn tỉ token văn bản và học một việc: đoán token tiếp theo. Mỗi lần đoán sai, các tham số được chỉnh một chút để lần sau đoán tốt hơn. Không ai phải gán nhãn dữ liệu, vì token tiếp theo đã có sẵn trong văn bản.

Kết quả là một **mô hình nền** (base model): biết rất nhiều về ngôn ngữ, sự kiện, code, nhưng chỉ biết viết tiếp. Đây là giai đoạn tốn kém nhất, cần hàng nghìn GPU chạy nhiều tuần hoặc nhiều tháng. Vì vậy chỉ một số ít tổ chức tự pretrain mô hình lớn.

## Giai đoạn 2: post-training

Post-training dạy mô hình nền cách cư xử như một trợ lý. Thường có ba bước, và các phòng thí nghiệm kết hợp chúng theo cách riêng:

- **Tinh chỉnh có giám sát (SFT).** Dữ liệu là từ vài nghìn tới hàng chục nghìn cặp yêu cầu và câu trả lời mẫu do người viết. Mô hình học định dạng hội thoại và cách làm theo yêu cầu.
- **Học từ đánh giá của người (RLHF).** Người xếp hạng vài câu trả lời cho cùng một yêu cầu. Mô hình học trả lời hữu ích hơn và từ chối việc có hại.
- **Học tăng cường với phần thưởng kiểm chứng được.** Dữ liệu là bài toán, bài code có đáp án hoặc có test. Mô hình học suy luận nhiều bước và tự sửa lỗi.

InstructGPT (Ouyang và cộng sự, 2022) mô tả công khai hai bước đầu, kèm số liệu. Bước RLHF của nó gồm hai phần: huấn luyện một mô hình chấm điểm, rồi học tăng cường theo điểm đó.

```pipeline
Pretraining | GPT-3, 300 tỉ token văn bản
Mô hình nền | chỉ biết viết tiếp
SFT | 12.725 yêu cầu có câu trả lời mẫu do người viết
Mô hình chấm điểm | 33.207 yêu cầu, người xếp hạng các câu trả lời
*Học tăng cường | 31.144 yêu cầu, chỉnh mô hình cho điểm cao
caption: Số yêu cầu huấn luyện lấy từ bảng 6 của bài báo InstructGPT; 300 tỉ token là của GPT-3 theo Brown và cộng sự. Khoảng 40 người được thuê để viết và chấm.
```

Kết quả cho thấy sức mạnh của post-training: người đánh giá thích câu trả lời của mô hình 1,3 tỉ tham số đã qua post-training hơn câu trả lời của GPT-3 175 tỉ tham số chưa qua giai đoạn này. Ở cùng 175 tỉ tham số, bản đã post-training được chọn trong 85% số lần so với GPT-3 gốc, sai số khoảng 3 điểm phần trăm. Kích thước không phải là tất cả.

Tính tay xem post-training nhỏ cỡ nào. Giả định mỗi yêu cầu SFT kèm câu trả lời dài 1.000 token (con số giả định, bài báo đếm theo yêu cầu). 12.725 yêu cầu là khoảng 12,7 triệu token. Chia 300 tỉ cho 12,7 triệu được khoảng 23.600: dữ liệu pretraining lớn hơn chừng đó lần.

Bước thứ ba là cách các mô hình suy luận được huấn luyện, xem [Mô hình suy luận](/#/lesson/llm-11). DeepSeek-R1 (2025) là một ví dụ được mô tả công khai: mô hình được thưởng khi lời giải toán đúng hoặc code chạy qua test, và tự học ra cách viết phần suy nghĩ dài.

## Hai giai đoạn, hai loại khả năng

Một cách nghĩ hữu ích: pretraining cho mô hình **kiến thức và năng lực**, post-training dạy nó **cách dùng** những thứ đó. Phép tính ở trên cho thấy vì sao: so với pretraining, dữ liệu post-training quá nhỏ để nạp nhiều kiến thức mới. Nếu một sự kiện không có trong dữ liệu pretraining, dạy mô hình trả lời theo định dạng đẹp hơn cũng không làm nó biết sự kiện đó.

> [!deep] Đào sâu: RLHF làm gì cụ thể
> Theo cách InstructGPT mô tả, người ta cho mô hình viết vài câu trả lời cho cùng một yêu cầu, rồi nhờ người xếp hạng. Từ các xếp hạng đó, huấn luyện một **mô hình chấm điểm** (reward model) đoán xem người sẽ thích câu trả lời nào. Sau đó dùng học tăng cường để chỉnh mô hình chính sao cho được điểm cao, kèm một ràng buộc không cho nó đi quá xa mô hình ban đầu. Ràng buộc này cần thiết vì nếu không, mô hình dễ học cách "lách" mô hình chấm điểm thay vì thật sự tốt hơn.

> [!warn] Cần lưu ý
> Post-training cũng tạo ra thói quen xấu. Mô hình được thưởng khi người đánh giá hài lòng có thể học cách nói điều người dùng muốn nghe, kể cả khi điều đó sai. Hiện tượng này gọi là xu nịnh (sycophancy), xem [Giới hạn của LLM](/#/lesson/llm-14).

## Tự kiểm tra

**1.** Vì sao pretraining không cần người gán nhãn, còn bước SFT thì cần?

> [!solution] Lời giải
> Trong pretraining, đáp án của mỗi lần đoán là token tiếp theo, có sẵn trong văn bản. Trong SFT, mô hình cần học câu trả lời *tốt* cho một yêu cầu, và chỉ người, hoặc một mô hình khác được người hướng dẫn, mới viết được những câu trả lời mẫu đó.

**2.** Một công ty muốn mô hình biết các sản phẩm mới ra tháng trước. Họ định làm post-training với vài trăm ví dụ hỏi đáp. Bạn góp ý gì?

> [!solution] Lời giải
> Vài trăm ví dụ dạy được cách trả lời, nhưng khó nạp vững kiến thức mới, và mô hình có thể bịa chi tiết cho những câu hỏi không có trong ví dụ. Với thông tin hay thay đổi, đưa tài liệu sản phẩm vào lúc hỏi bằng RAG thường hợp hơn, xem [RAG](/#/lesson/app-08).

**3.** Mô hình InstructGPT 1,3 tỉ tham số nhỏ hơn GPT-3 175 tỉ tham số bao nhiêu lần? Kết quả đánh giá của nó nói gì về việc chọn mô hình to nhất?

> [!solution] Lời giải
> 175 chia 1,3 được khoảng 135 lần; bài báo nói gọn là hơn 100 lần. Dù nhỏ hơn chừng đó, mô hình đã qua post-training vẫn được người đánh giá thích hơn. Với một việc cụ thể, mô hình nhỏ đã được dạy đúng cách dùng có thể tốt hơn mô hình lớn chưa được dạy, nên cần thử trên chính việc của mình trước khi chọn theo kích thước.

> [!sources]
> - Ouyang và cộng sự, [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), NeurIPS 2022.
> - DeepSeek-AI, [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), 2025.
> - Brown và cộng sự, [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), NeurIPS 2020.
