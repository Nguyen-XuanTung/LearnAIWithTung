---
id: llm-07
title: Fine-tuning
format: lecture
---

Nhóm bạn làm chatbot tư vấn tuyển sinh. Mô hình trả lời đúng nhưng văn phong cứng, hay trả lời dài, và không theo mẫu câu trả lời của phòng đào tạo. Có ba cách sửa: viết prompt kỹ hơn, đưa tài liệu vào lúc hỏi, hoặc huấn luyện thêm mô hình trên dữ liệu của mình. Cách cuối là **fine-tuning**: lấy một mô hình đã có, huấn luyện thêm một chút trên dữ liệu riêng.

## Fine-tuning hợp với việc gì

Fine-tuning giỏi thay đổi **cách** mô hình làm, kém trong việc dạy mô hình **biết** thêm:

- **Theo một định dạng, văn phong cố định.** Thử trước prompt có ví dụ. Fine-tuning hợp nếu prompt không đủ ổn định.
- **Một việc hẹp lặp lại rất nhiều lần.** Thử trước prompt với mô hình lớn. Fine-tuning hợp: mô hình nhỏ đã fine-tune có thể rẻ và nhanh hơn.
- **Biết thông tin của tổ chức, hay thay đổi.** Dùng RAG. Fine-tuning thường không hợp: khó cập nhật, dễ bịa.
- **Ngôn ngữ hoặc lĩnh vực chuyên sâu ít dữ liệu.** Thử prompt và RAG trước. Fine-tuning có thể giúp, nhưng cần nhiều dữ liệu tốt.

Thứ tự hợp lý là: prompt trước, RAG nếu cần thông tin, fine-tuning sau cùng khi đã có bộ đánh giá cho thấy hai cách kia không đủ.

## LoRA: chỉ huấn luyện một phần rất nhỏ

Fine-tuning toàn bộ một mô hình hàng tỉ tham số tốn nhiều bộ nhớ GPU. **LoRA** (low-rank adaptation, Hu và cộng sự, 2021) giữ nguyên các trọng số gốc và chỉ học thêm hai ma trận nhỏ cho mỗi ma trận lớn.

Tính tay với một ma trận trọng số $4096 \times 4096$:

- Huấn luyện toàn bộ: $4096 \times 4096 = 16.777.216$ tham số.
- LoRA hạng 8: thêm ma trận $4096 \times 8$ và $8 \times 4096$, tổng $2 \times 4096 \times 8 = 65.536$ tham số.

Tỉ lệ là $65.536 / 16.777.216 \approx 0{,}39\%$. Bài báo LoRA báo cáo với GPT-3 175 tỉ tham số, số tham số cần huấn luyện giảm khoảng 10.000 lần và bộ nhớ GPU giảm khoảng 3 lần, chất lượng tương đương fine-tuning toàn bộ trên các bài họ thử.

$$
W' = W + BA, \quad B \in \mathbb{R}^{4096 \times 8},\ A \in \mathbb{R}^{8 \times 4096}
$$

Trọng số gốc $W$ đứng yên, chỉ $A$ và $B$ được học. Phần thêm vào này nhỏ, lưu được thành một file riêng, và nhiều bản LoRA khác nhau có thể dùng chung một mô hình gốc.

Cái giá: $BA$ có hạng không quá hạng $r$ của LoRA, ở đây là 8, nên LoRA chỉ đủ khi phần thay đổi cần học có hạng thấp. Bài [Fine-tuning LLM, LoRA và PEFT thực hành nhẹ](/#/lesson/gen-06) đo điều này trên một lớp $64 \times 64$:

```figure
/images/fig/gen/gen-lora-rank.png | Sai số trên tập kiểm tra của LoRA ở các hạng r
caption: Khi phần thay đổi có hạng 4, LoRA r = 4 với 512 tham số đạt mức của tinh chỉnh toàn bộ 4.096 tham số. Khi phần thay đổi có hạng 64, r = 16 vẫn còn xa. Số liệu từ ví dụ của bài Fine-tuning LLM, LoRA và PEFT thực hành nhẹ.
```

Với phần thay đổi hạng 4, sai số giảm từ 0,390 ở r = 1 xuống 0,003 ở r = 4, bằng tinh chỉnh toàn bộ. Với phần thay đổi hạng 64, r = 16 vẫn còn 0,145. Bài báo LoRA giả thuyết rằng phần thay đổi khi tinh chỉnh mô hình ngôn ngữ thường có hạng thấp, và kiểm chứng trên các bài họ thử. Với việc của bạn, chỉ đo trên tập kiểm tra mới biết.

## Dữ liệu quyết định kết quả

- **Chất lượng hơn số lượng.** Ví dụ mâu thuẫn nhau dạy mô hình những cách trả lời mâu thuẫn. Một bộ nhỏ nhưng sạch và nhất quán đáng giá hơn một bộ lớn lộn xộn.
- **Giữ riêng một tập kiểm tra** để biết fine-tuning có thật sự giúp không, như mọi bài toán học máy.
- **Đề phòng quên.** Huấn luyện quá kỹ trên việc hẹp có thể làm mô hình kém đi ở những việc khác.
- **Dữ liệu cá nhân.** Thông tin đưa vào huấn luyện có thể bị mô hình nhắc lại. Không fine-tune trên dữ liệu nhạy cảm chưa được làm sạch.

> [!note] Thực hành không tốn tiền
> Với mô hình mở trọng số cỡ nhỏ và thư viện PEFT của Hugging Face, bạn có thể thử LoRA trên GPU miễn phí mà một số dịch vụ notebook cung cấp, tùy chính sách của họ ở từng thời điểm. Đây là cách tốt để hiểu quy trình trước khi bàn chuyện làm thật.

## Tự kiểm tra

**1.** Với ma trận $1024 \times 1024$ và LoRA hạng 4, số tham số cần huấn luyện là bao nhiêu, chiếm bao nhiêu phần trăm?

> [!solution] Lời giải
> $2 \times 1024 \times 4 = 8.192$ tham số. Ma trận gốc có $1024^2 = 1.048.576$ tham số. Tỉ lệ $8.192 / 1.048.576 \approx 0{,}78\%$.

**2.** Phòng đào tạo đổi quy chế mỗi học kỳ. Có nên fine-tune chatbot trên quy chế không?

> [!solution] Lời giải
> Không nên dùng fine-tuning để nạp quy chế. Mỗi lần đổi lại phải huấn luyện lại, và mô hình có thể trộn quy chế cũ với mới. Dùng RAG để đưa đúng văn bản quy chế hiện hành vào lúc hỏi. Fine-tuning, nếu cần, chỉ để chỉnh văn phong trả lời.

> [!sources]
> - Hu và cộng sự, [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.
> - Hugging Face, [PEFT](https://huggingface.co/docs/peft/), tài liệu thư viện.
> - Ouyang và cộng sự, [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), NeurIPS 2022.
