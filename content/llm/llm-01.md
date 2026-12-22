---
id: llm-01
title: LLM là gì
format: lecture
---

ChatGPT, Claude, Gemini, Copilot. Bạn đã dùng ít nhất một trong số đó. Nhưng khi ai đó nói "LLM", họ đang nói về thứ nằm *bên trong* những sản phẩm này: một mô hình ngôn ngữ lớn (large language model). Bài mở đầu của khóa trả lời ba câu: LLM là gì, nó học từ đâu, và nó khác gì với cái chatbot bạn đang dùng.

## Một câu định nghĩa

Một LLM là một chương trình được huấn luyện trên một lượng văn bản khổng lồ để làm đúng một việc: đọc một đoạn văn bản và đoán phần tiếp theo. Bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02) cho bạn tự tay chạy cơ chế đó trên một mô hình đồ chơi.

Nghe đơn giản, nhưng để đoán tốt phần tiếp theo của hàng nghìn tỉ câu đủ loại, mô hình buộc phải nắm được rất nhiều thứ: ngữ pháp, sự kiện về thế giới, cách lập luận, cách viết code. Câu trả lời cho câu hỏi của bạn chỉ là một kiểu "phần tiếp theo" mà mô hình đã được dạy thêm để viết cho tốt.

## "Lớn" là lớn cỡ nào

Chữ "lớn" nói về hai thứ:

- **Số tham số.** Tham số là các con số bên trong mô hình được điều chỉnh khi huấn luyện. GPT-3, công bố năm 2020, có 175 tỉ tham số. Các mô hình hiện nay có từ vài tỉ tới hàng trăm tỉ, hoặc hơn.
- **Lượng dữ liệu huấn luyện.** Hàng nghìn tỉ token văn bản: trang web, sách, code, bài báo khoa học.

```figure
/images/fig/llm/scale.png | Số tham số và lượng văn bản huấn luyện của một Transformer nhỏ trong khóa học so với GPT-3, trên trục log
caption: Trục chia theo log, mỗi vạch gấp 10.000 lần vạch trước. Số của Transformer nhỏ đọc từ ví dụ đã chạy của bài BERT và Transformer cho NLP ứng dụng; số của GPT-3 theo bài báo của Brown và cộng sự.
```

Transformer nhỏ trong bài [BERT và Transformer cho NLP ứng dụng](/#/lesson/nlp-10) có 23.490 tham số. Dữ liệu của nó là 28 câu đánh giá khác nhau, tổng cộng 341 từ. Tính tay: $175 \cdot 10^9 / 23\,490 \approx 7{,}45$ triệu, tức GPT-3 lớn gấp khoảng 7,45 triệu lần. Token là các mẩu văn bản mà mô hình đọc: một từ, một phần của từ hay một dấu câu; bài [Token và tokenizer](/#/lesson/llm-03) nói kỹ hơn.

## Mô hình khác sản phẩm

```stack
Sản phẩm | ChatGPT, Claude.ai, Gemini: giao diện, lịch sử, tìm web, đọc file, ghi nhớ
Ứng dụng quanh mô hình | ghép hội thoại, gọi công cụ, lọc nội dung
*Mô hình | đọc văn bản, viết tiếp văn bản
caption: Khi bạn chat, bạn dùng một sản phẩm. Mô hình chỉ là lõi bên trong.
```

Nhiều thứ bạn tưởng là "AI biết làm" thật ra là tính năng của sản phẩm:

- **Tìm trên web**: ứng dụng gọi công cụ tìm kiếm rồi đưa kết quả vào cho mô hình đọc.
- **Nhớ bạn qua nhiều cuộc trò chuyện**: ứng dụng lưu thông tin rồi chèn lại vào prompt.
- **Đọc file PDF**: ứng dụng trích chữ và hình từ file rồi đưa cho mô hình.

Phân biệt được mô hình và sản phẩm giúp bạn hiểu vì sao cùng một mô hình lại cư xử khác nhau ở hai ứng dụng, và vì sao khi gọi API trực tiếp bạn không có sẵn những tính năng đó. Bài [Chatbot, ứng dụng LLM và agent](/#/lesson/llm-15) quay lại chuyện này ở cuối khóa.

## Mô hình đóng và mô hình mở

- **Mô hình đóng** như GPT, Claude, Gemini: bạn dùng qua sản phẩm hoặc API của hãng, không tải được trọng số về máy.
- **Mô hình mở trọng số** như Llama, Qwen, Gemma, DeepSeek: tải được trọng số, chạy trên máy mình hoặc máy chủ riêng, tinh chỉnh được. Điều khoản sử dụng khác nhau tùy mô hình, cần đọc giấy phép.

Với sinh viên, mô hình mở nhỏ chạy trên laptop là cách học và thử nghiệm không tốn tiền API.

> [!warn] Cần lưu ý
> - LLM học từ dữ liệu tới một thời điểm nào đó (mốc dữ liệu, knowledge cutoff). Sự kiện sau mốc đó nó không biết, trừ khi ứng dụng tìm và đưa thông tin mới vào.
> - LLM viết ra văn bản nghe hợp lý, không phải tra cứu sự thật. Nó có thể sai một cách rất tự tin, xem [Hallucination](/#/lesson/llm-13).

## Tự kiểm tra

**1.** Bạn hỏi ChatGPT về một sự kiện hôm qua và nó trả lời đúng, kèm đường dẫn nguồn. Điều đó có nghĩa là mô hình đã học được sự kiện đó không?

> [!solution] Lời giải
> Không. Nhiều khả năng ứng dụng đã tìm trên web, lấy nội dung các trang liên quan và đưa vào cho mô hình đọc. Mô hình tóm tắt từ những gì được đưa vào, còn kiến thức trong tham số của nó vẫn dừng ở mốc dữ liệu.

**2.** Vì sao một nhóm có thể chọn mô hình mở trọng số dù nó kém hơn mô hình đóng tốt nhất?

> [!solution] Lời giải
> Vài lý do: dữ liệu nhạy cảm không được gửi ra ngoài, nên phải chạy trên máy chủ riêng; muốn tinh chỉnh sâu; muốn chi phí cố định thay vì trả theo token; cần chạy không có mạng. Đổi lại, nhóm phải tự lo hạ tầng.

**3.** GPT-3 có 175 tỉ tham số và học trên 300 tỉ token. Trung bình mỗi token huấn luyện ứng với bao nhiêu tham số?

> [!solution] Lời giải
> $175 / 300 \approx 0{,}58$ tham số cho mỗi token. Transformer nhỏ có 23.490 tham số cho 341 từ, khoảng 69 tham số mỗi từ: mô hình nhỏ có quá nhiều tham số so với dữ liệu. Trong bài đó, nó đúng hết câu học ở cả 28 lần, nhưng đoán câu bỏ ra chỉ đúng 18/28, gần mức luôn đoán khen (16/28).

> [!sources]
> - Brown và cộng sự, [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), NeurIPS 2020.
> - Jurafsky và Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), bản thảo lần 3, chương về mô hình ngôn ngữ lớn.
