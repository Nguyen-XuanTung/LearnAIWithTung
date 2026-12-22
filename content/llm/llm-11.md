---
id: llm-11
title: Mô hình suy luận
format: lecture
---

Hỏi một mô hình thông thường bài toán "Một lớp có 40 sinh viên, 60% là nữ, một phần tư số nữ học thêm tiếng Nhật. Có bao nhiêu nữ học tiếng Nhật?", nó viết đáp án ngay. Hỏi một **mô hình suy luận** (reasoning model), nó "nghĩ" vài giây, có khi vài phút, rồi mới trả lời. Phần nghĩ đó là gì, và khi nào đáng để chờ?

## Nghĩ bằng cách viết ra

Mô hình sinh từng token, và mỗi token dựa trên mọi token trước nó. Nếu mô hình viết ra các bước trung gian, "40 nhân 60% là 24 nữ, một phần tư của 24 là 6", thì mỗi bước sau được tính dựa trên kết quả đã viết của bước trước. Viết ra là cách mô hình có thêm "chỗ nháp" để tính.

Wei và cộng sự (2022) cho thấy chỉ cần đưa vào prompt vài ví dụ có lời giải từng bước, gọi là chain of thought, mô hình lớn đã giải bài toán nhiều bước tốt hơn hẳn. Mô hình suy luận đi xa hơn: chúng được **huấn luyện** để tự viết phần suy nghĩ dài trước khi trả lời, không cần ai nhắc.

## Huấn luyện thế nào

Cách được mô tả công khai rõ nhất là của DeepSeek-R1 (2025). Bản đầu tiên, DeepSeek-R1-Zero, bỏ qua hẳn bước tinh chỉnh có giám sát và chỉ học bằng học tăng cường:

```pipeline
Bài có đáp án | toán, lập trình, máy kiểm tra được
*Mô hình viết | phần suy nghĩ rồi đáp án
Chấm bằng luật | đáp án đúng không, đúng định dạng không
Cập nhật | tăng xác suất những gì dẫn tới điểm cao
loop: lặp với rất nhiều bài
caption: Vòng học tăng cường với phần thưởng theo luật, như bài báo DeepSeek-R1 mô tả: thưởng độ chính xác và thưởng định dạng, cộng với trọng số bằng nhau.
```

Không ai dạy mô hình cách suy nghĩ cụ thể. Theo báo cáo của nhóm, những hành vi như kiểm tra lại, thử cách khác khi bế tắc, tự xuất hiện trong quá trình huấn luyện.

OpenAI, khi giới thiệu o1 vào tháng 9/2024, báo cáo rằng chất lượng tăng theo cả lượng tính toán lúc huấn luyện lẫn **lượng tính toán lúc trả lời** (test-time compute): cho mô hình nghĩ lâu hơn thì đúng nhiều hơn. Số họ báo cáo trên đề thi toán AIME 2024:

```figure
/images/fig/llm/aime-compute.png | Số bài AIME 2024 giải đúng trên 15 của GPT-4o và o1 với số lần thử khác nhau
caption: Số do OpenAI báo cáo ngày 12/9/2024, khóa học không tự đo. Hai cột dưới tốn thêm tính toán lúc trả lời: nhiều lần thử rồi lấy đáp án chung, hoặc chấm và chọn.
```

Từ 1,8 lên 11,1 bài là khác biệt giữa hai mô hình. Từ 11,1 lên 13,9 bài là cùng mô hình o1, chỉ tốn thêm tính toán lúc trả lời: 1.000 lần thử thay vì 1, tức gấp khoảng 1.000 lần token cho mỗi bài.

## Đáng chờ khi nào

| Hợp với mô hình suy luận | Không cần |
|---|---|
| Toán, bài tập nhiều bước | Tra cứu một sự kiện |
| Gỡ lỗi code, thiết kế thuật toán | Dịch, tóm tắt, viết lại |
| Lập kế hoạch cho việc phức tạp | Phân loại, trích xuất thông tin |
| Phân tích có nhiều ràng buộc | Trò chuyện nhanh, cần trả lời ngay |

## Cái giá của việc nghĩ

Phần suy nghĩ cũng là token được sinh ra, và các nhà cung cấp lớn thường tính tiền nó như token đầu ra. Tính tay: câu trả lời 200 token, phần nghĩ 5.000 token. Bạn trả tiền cho $5.200$ token đầu ra thay vì 200, gấp 26 lần, và chờ lâu hơn tương ứng. Nhiều API cho đặt ngân sách nghĩ hoặc mức độ nghĩ, nên đặt theo độ khó của việc.

> [!warn] Phần nghĩ không phải lời khai trung thực
> Đọc phần suy nghĩ giúp hiểu mô hình đã đi hướng nào, nhưng đừng coi nó là bản ghi chính xác của những gì thật sự diễn ra bên trong. Nhóm nghiên cứu của Anthropic (2025) cài gợi ý vào câu hỏi và thấy mô hình dùng gợi ý để trả lời nhưng thường không nhắc tới gợi ý đó trong phần suy nghĩ: ở hầu hết các thiết lập họ thử, tỉ lệ nhắc tới thường dưới 20%. Một số sản phẩm cũng chỉ hiện bản tóm tắt của phần nghĩ chứ không hiện nguyên văn.

## Tự kiểm tra

**1.** Bài toán ở đầu bài có đáp án bao nhiêu? Vì sao viết ra bước trung gian giúp mô hình?

> [!solution] Lời giải
> $40 \times 0{,}6 = 24$ nữ, $24 / 4 = 6$ nữ học tiếng Nhật. Khi bước "24 nữ" đã được viết ra, mô hình chỉ cần tính tiếp một bước nhỏ dựa trên con số nằm ngay trong văn bản, thay vì phải gộp hai phép tính vào việc đoán một token đáp án.

**2.** Một ứng dụng phân loại 100.000 email mỗi ngày thành ba nhóm. Có nên dùng mô hình suy luận với ngân sách nghĩ lớn không?

> [!solution] Lời giải
> Thường không. Phân loại là việc một bước, mô hình thường làm tốt mà không cần nghĩ dài. Phần nghĩ làm chi phí và độ trễ tăng nhiều lần trên 100.000 email. Nên thử mô hình thường hoặc mô hình nhỏ trước, đo độ chính xác trên một tập có nhãn, chỉ nâng cấp nếu không đạt.

**3.** Theo hình, o1 với một lần thử giải trung bình 11,1 trên 15 bài. Nếu phần suy nghĩ trung bình 5.000 token mỗi lần thử, cách "chấm và chọn trong 1.000 lần" sinh bao nhiêu token cho một bài, và đổi lại được thêm bao nhiêu bài trên 15?

> [!solution] Lời giải
> $1.000 \times 5.000 = 5.000.000$ token cho một bài, so với 5.000 token khi thử một lần (con số 5.000 là giả định của câu hỏi). Đổi lại số bài đúng tăng từ 11,1 lên 13,9, thêm 2,8 bài trên 15. Thêm tính toán lúc trả lời giúp thật, nhưng mỗi phần tăng thêm đắt dần.

> [!sources]
> - Wei và cộng sự, [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903), NeurIPS 2022.
> - DeepSeek-AI, [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), 2025.
> - OpenAI, [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/), 12/9/2024.
> - Chen và cộng sự, Anthropic, [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410), 2025.
