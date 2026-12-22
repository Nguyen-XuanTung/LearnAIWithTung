---
id: llm-02
title: Mô hình tạo câu trả lời như thế nào
format: lecture
---

Bạn hỏi ChatGPT "Thủ đô của Pháp là gì?" và chữ hiện ra từng cụm một, như có người đang gõ. Hiệu ứng đó không phải để trang trí. Mô hình thật sự tạo câu trả lời từng mẩu một, và mỗi mẩu được chọn dựa trên mọi thứ đứng trước nó.

## Một việc duy nhất: đoán mẩu tiếp theo

Bỏ hết giao diện đi, một mô hình ngôn ngữ lớn chỉ làm một phép tính: nhận một đoạn văn bản, trả về **xác suất** cho từng mẩu có thể đứng ngay sau đoạn đó. Mẩu ở đây gọi là token: có thể là một từ, một phần của từ hay một dấu câu. Bài [Token và tokenizer](/#/lesson/llm-03) nói kỹ về token. Ở bài này bạn cứ hình dung mỗi token là một chữ.

Sau "Thủ đô của Pháp là", mô hình có thể cho "Paris" xác suất rất cao, "một" xác suất thấp hơn nhiều (cho những câu kiểu "là một thành phố lớn"), còn hầu hết các token khác có xác suất gần bằng không. Danh sách mọi token mô hình biết gọi là bộ từ vựng (vocabulary), thường có từ vài chục nghìn tới vài trăm nghìn token.

Muốn có cả câu trả lời thì lặp lại phép tính đó:

```pipeline
Văn bản hiện tại | câu hỏi và phần đã viết
*Mô hình | xác suất cho mọi token
Chọn một token | dựa theo xác suất
Nối vào cuối | văn bản dài thêm một token
loop: lặp tới khi gặp token kết thúc hoặc chạm giới hạn độ dài
caption: Vòng sinh văn bản. Token vừa chọn trở thành một phần đầu vào của lượt sau.
```

Cách sinh này gọi là tự hồi quy (autoregressive). Một câu trả lời dài 300 token nghĩa là vòng trên đã chạy 300 lần.

## Tính tay với một mô hình đồ chơi

Mô hình thật học xác suất từ hàng nghìn tỉ token bằng một mạng nơ-ron rất lớn. Để nhìn rõ cơ chế, ta dùng một mô hình đồ chơi chỉ biết đếm. Nó đọc 22 câu tiếng Việt ngắn. Để đoán chữ tiếp theo, nó nhìn hai chữ cuối và đếm xem trong dữ liệu, sau hai chữ đó thường là chữ gì.

Sau "tôi học", dữ liệu có 12 lần xuất hiện: "ai" 5 lần, "python" 3 lần, "toán" 2 lần, "bơi" và "tiếng" mỗi chữ 1 lần. Xác suất là số lần chia cho 12:

| Token | Số lần | Xác suất |
|---|---|---|
| ai | 5 | 5/12 ≈ 41,7% |
| python | 3 | 3/12 = 25% |
| toán | 2 | 2/12 ≈ 16,7% |
| bơi | 1 | 1/12 ≈ 8,3% |
| tiếng | 1 | 1/12 ≈ 8,3% |

Năm xác suất cộng lại bằng 1. Đến bước chọn, có hai cách đơn giản. Luôn lấy token cao nhất thì lần nào cũng ra "tôi học ai". Bốc thăm theo xác suất thì khoảng 5 trên 12 lần ra "ai", nhưng thỉnh thoảng sẽ ra "bơi".

Lặp ba vòng từ "hôm nay tôi học", lần nào cũng lấy token cao nhất:

```figure
/images/fig/llm/greedy-steps.png | Ba vòng sinh chữ của mô hình đồ chơi, mỗi vòng là xác suất của chữ tiếp theo sau hai chữ cuối, cột đậm là chữ được chọn. Vòng 1 đếm được 12 lần, vòng 2 là 6 lần, vòng 3 là 2 lần
caption: Mỗi vòng chỉ nhìn hai chữ cuối, nên chữ vừa chọn quyết định bảng xác suất của vòng sau. Đếm từ 22 câu mẫu của mô phỏng bên dưới.
```

Dấu chấm cũng là một token: chọn nó thì câu kết thúc. Ở vòng 3, "ai" và "tôi" hòa nhau, mỗi chữ 1 lần. Luôn lấy cao nhất thì phải có luật phá hòa; mô phỏng chọn theo thứ tự chữ cái, nên câu thành "hôm nay tôi học ai vì ai". Vì chỉ nhìn hai chữ cuối, câu nhanh chóng mất nghĩa.

Hãy tự làm. Chọn câu mở đầu, bấm bốc thăm hoặc lấy token cao nhất, và xem câu được ghép dần thế nào:

```sim
next-token
```

Thử chọn "hôm nay tôi học" rồi bấm "Làm lại" và bốc thăm vài lần. Cùng một câu mở đầu mà ra những câu khác nhau. Đó là lý do bạn hỏi chatbot cùng một câu hai lần có thể nhận hai câu trả lời khác nhau.

## Mô hình thật khác mô hình đồ chơi ở đâu

Vòng lặp "tính xác suất, chọn, nối" là giống hệt. Phần khác nằm ở cách tính xác suất:

- Mô hình đồ chơi chỉ nhìn hai chữ cuối. Mô hình thật nhìn toàn bộ văn bản phía trước, có thể dài hàng trăm nghìn token, và tự học được chữ nào cần chú ý tới chữ nào. Cơ chế đó là attention, trong bài [Attention và Transformer](/#/lesson/llm-05).
- Mô hình đồ chơi tra bảng đếm, nên gặp hai chữ chưa từng thấy là chịu. Mô hình thật tính xác suất bằng hàng tỉ tham số học từ dữ liệu, nên với câu chưa từng xuất hiện vẫn cho ra xác suất hợp lý.
- Bước chọn token ở mô hình thật có thêm các núm như temperature và top-p, trong bài [Temperature và sampling](/#/lesson/llm-10).

## Hội thoại cũng chỉ là một đoạn văn bản dài

Mô hình không có khái niệm "cuộc trò chuyện". Khi bạn chat, ứng dụng ghép mọi thứ thành một đoạn văn bản dài, đánh dấu ai nói câu nào bằng các token đặc biệt, rồi để mô hình viết tiếp sau chỗ đánh dấu lượt của trợ lý. Hình dung đại khái:

```text
[hệ thống] Bạn là trợ lý học tập, trả lời ngắn gọn.
[người dùng] Mình tên Minh, đang học năm hai.
[trợ lý] Chào Minh, mình giúp gì được cho bạn?
[người dùng] Mình tên gì?
[trợ lý]
```

Mỗi mô hình dùng ký hiệu đánh dấu riêng, ở đây chỉ minh họa. Điều quan trọng là mô hình trả lời được "Bạn tên Minh" vì câu giới thiệu nằm ngay trong đoạn văn bản được gửi lên, không phải vì nó nhớ bạn. Sau mỗi lượt, mô hình không giữ lại gì. Ứng dụng phải gửi lại cả lịch sử mỗi lần gọi.

> [!note] Mô hình làm gì, ứng dụng làm gì
> Mô hình: nhận văn bản, trả về xác suất cho token tiếp theo. Ứng dụng quanh nó: ghép lịch sử hội thoại, thêm hướng dẫn hệ thống, chạy vòng sinh token, dừng đúng lúc, hiển thị từng chữ ra màn hình. Những tính năng "nhớ bạn qua nhiều cuộc trò chuyện" là ứng dụng lưu thông tin rồi chèn lại vào văn bản gửi đi.

## Những hệ quả bạn sẽ gặp

- **Nghe hợp lý chưa chắc đã đúng.** Mô hình không tra cứu đáp án, nó viết ra chuỗi có xác suất cao. Một câu sai nhưng nghe trôi chảy vẫn có thể có xác suất cao. Bài [Hallucination](/#/lesson/llm-13) nói vì sao.
- **Không quay lại sửa.** Token đã viết thì nằm đó. Nếu mấy chữ đầu đi sai hướng, phần sau thường đi tiếp theo hướng sai. Đây cũng là lý do để mô hình viết các bước trung gian trước khi kết luận thường giúp ích: các bước đó trở thành văn bản mà những token sau dựa vào.
- **Trả lời dài thì lâu và tốn.** Mỗi token là một lượt tính. Các dịch vụ API tính tiền theo số token vào và ra, xem bài [Inference](/#/lesson/llm-08).

> [!deep] Đào sâu: từ điểm số tới xác suất
> Mô hình thật không đếm. Ở lượt cuối, nó tính cho mỗi token trong bộ từ vựng một điểm số $z_i$ (gọi là logit), có thể âm hoặc dương. Hàm softmax biến điểm số thành xác suất:
>
> $$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$
>
> Ví dụ ba token có điểm 2, 1 và 0. Ta có $e^2 \approx 7{,}389$, $e^1 \approx 2{,}718$, $e^0 = 1$, tổng là $11{,}107$. Xác suất lần lượt khoảng 0,665, 0,245 và 0,090. Điểm cao hơn 1 đơn vị nghĩa là xác suất gấp khoảng 2,7 lần. Temperature trong bài [Temperature và sampling](/#/lesson/llm-10) chính là chia mọi điểm số cho một số trước khi đưa vào softmax.

## Tự kiểm tra

**1.** Với mô hình đồ chơi ở trên, bốc thăm theo xác suất sau "tôi học", khả năng ra "python" là bao nhiêu? Nếu luôn lấy token cao nhất thì sao? Bốc thăm hai vòng liền, khả năng ra đúng "tôi học ai vì" là bao nhiêu?

> [!solution] Lời giải
> "python" xuất hiện 3 trong 12 lần nên xác suất là 3/12 = 25%. Nếu luôn lấy token cao nhất thì lần nào cũng ra "ai" (5/12), không bao giờ ra "python". Hai vòng liền phải ra "ai" ở vòng 1 rồi "vì" ở vòng 2, nên nhân hai xác suất: 5/12 × 2/6 = 10/72, khoảng 13,9%. Câu càng dài, xác suất của đúng một câu cụ thể càng nhỏ.

**2.** Bạn giới thiệu tên ở đầu cuộc trò chuyện, mười câu sau hỏi lại thì chatbot vẫn trả lời đúng. Mở một cuộc trò chuyện mới và hỏi, nó không biết. Giải thích bằng cơ chế trong bài.

> [!solution] Lời giải
> Trong cùng cuộc trò chuyện, ứng dụng gửi lại toàn bộ lịch sử mỗi lần gọi, nên câu giới thiệu tên nằm trong văn bản mô hình nhận được. Cuộc trò chuyện mới bắt đầu với văn bản trống, mô hình không giữ gì từ lần gọi trước. Nếu một ứng dụng có tính năng ghi nhớ, nó lưu tên bạn ở đâu đó rồi tự chèn lại vào văn bản.

**3.** Cùng một câu hỏi, câu trả lời dài 1.000 token thường mất thời gian gấp nhiều lần câu trả lời 100 token. Vì sao?

> [!solution] Lời giải
> Mô hình sinh từng token một, mỗi token cần một lượt tính dựa trên toàn bộ văn bản trước đó. 1.000 token là 1.000 lượt, so với 100 lượt. Thời gian đọc câu hỏi ban đầu thì gần như nhau, phần chênh lệch nằm ở số token phải sinh.

> [!sources]
> - Brown và cộng sự, [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), NeurIPS 2020.
> - Jurafsky và Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), bản thảo lần 3, chương về mô hình n-gram và mô hình ngôn ngữ lớn.
> - Vaswani và cộng sự, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS 2017.
