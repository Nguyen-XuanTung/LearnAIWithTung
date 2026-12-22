---
id: llm-08
title: Inference
format: lecture
---

Bạn gửi một câu hỏi, chờ một giây mới thấy chữ đầu tiên, rồi chữ hiện ra đều đều từng cụm. Câu hỏi dài thì chờ lâu hơn một chút, câu trả lời dài thì chạy lâu hơn hẳn. Đằng sau trải nghiệm đó là **inference**: quá trình chạy mô hình đã huấn luyện để tạo ra câu trả lời. Hiểu inference giúp bạn đoán được độ trễ và chi phí của một ứng dụng.

## Hai pha: đọc và viết

**Prefill (đọc).** Mô hình đọc toàn bộ prompt một lượt. Các token của prompt được tính song song trên GPU nên nhanh, nhưng prompt càng dài càng mất thời gian. Pha này quyết định **thời gian tới token đầu tiên** (time to first token).

**Decode (viết).** Mô hình viết từng token một, mỗi token phải đợi token trước nó, như bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02) đã mô tả. Pha này quyết định **tốc độ ra chữ**, đo bằng token mỗi giây.

Ví dụ với số giả định: prompt 2.000 token đọc mất 0,4 giây, viết 500 token với tốc độ 50 token mỗi giây mất 10 giây. Tổng khoảng 10,4 giây, và phần lớn nằm ở pha viết. Muốn nhanh hơn, cắt độ dài câu trả lời thường hiệu quả hơn cắt prompt.

## Vì sao token ra đắt hơn token vào

Các API tính tiền riêng cho token vào và token ra, và token ra thường đắt hơn vài lần. Lý do nằm ở hai pha trên: token vào được tính song song, token ra phải tính tuần tự, chiếm GPU lâu hơn cho mỗi token.

Với giá giả định 3 USD mỗi triệu token vào và 15 USD mỗi triệu token ra, giống bài [Ngân sách bước, token và chi phí](/#/lesson/hns-15), một câu hỏi 2.000 token và câu trả lời 500 token tốn:

$$
\begin{aligned}
&2.000 \times \frac{3}{1.000.000} + 500 \times \frac{15}{1.000.000} \\
&= 0{,}006 + 0{,}0075 = 0{,}0135 \text{ USD}
\end{aligned}
$$

Giá thật khác nhau rất nhiều giữa các mô hình và thay đổi theo thời gian. Xem bảng giá hiện hành của nhà cung cấp trước khi ước lượng.

## Bộ nhớ: mô hình cần bao nhiêu chỗ

Để chạy, mọi tham số phải nằm trong bộ nhớ GPU, hoặc RAM nếu chạy trên CPU. Tính tay cho mô hình 7 tỉ tham số:

| Kiểu số | Byte mỗi số | Trọng số |
|---|---|---|
| 16 bit | 2 | 14 GB |
| 8 bit | 1 | 7 GB |
| 4 bit | 0,5 | 3,5 GB |

Lượng tử hóa (quantization) là lưu tham số bằng ít bit hơn. Mô hình 4 bit thường chạy được trên laptop có 8 GB RAM, đổi lại chất lượng giảm một chút.

## Bộ nhớ đệm KV

Khi viết token thứ 501, mô hình cần key và value của 500 token trước, như trong bài [Attention và Transformer](/#/lesson/llm-05). Tính lại từ đầu mỗi lần thì rất phí, nên các giá trị đó được giữ lại trong **bộ nhớ đệm KV** (KV cache). Cache lớn dần theo độ dài văn bản.

Tính tay với mô hình 7 tỉ tham số có cấu hình như LLaMA 7B: 32 lớp, mỗi token ở mỗi lớp là một vector 4.096 số, và mô hình này giữ key và value riêng cho từng đầu attention. Mỗi token cần lưu một key và một value ở mỗi lớp, mỗi số 2 byte:

$$
2 \times 32 \times 4.096 \times 2 = 524.288 \text{ byte} \approx 0{,}5 \text{ MB}
$$

Một yêu cầu dùng hết cửa sổ 4.096 token của Llama 2 7B cần $524.288 \times 4.096 \approx 2{,}15$ GB. Máy chủ phục vụ nhiều người cùng lúc thì mỗi yêu cầu có cache riêng:

```figure
/images/fig/llm/kv-cache.png | Bộ nhớ KV cache theo số yêu cầu chạy cùng lúc, so với bộ nhớ của trọng số
caption: Từ yêu cầu thứ 7, cache của các yêu cầu chiếm nhiều chỗ hơn cả trọng số 16 bit. Cấu hình theo bảng 2 của bài báo LLaMA và bảng 1 của bài báo Llama 2; phép tính ở trên, không đo trên máy.
```

Ở hai bản lớn, 34B và 70B, Llama 2 cho nhiều đầu attention dùng chung key và value (grouped-query attention), theo bài báo là để phục vụ được nhiều hơn. Bản 7B và 13B thì không.

> [!deep] Đào sâu: phục vụ nhiều người
> Máy chủ gom các yêu cầu thành lô (batching) để dùng GPU hiệu quả, và như hình trên, cache của các yêu cầu có thể chiếm nhiều chỗ hơn chính trọng số. vLLM (Kwon và cộng sự, 2023) quản lý KV cache theo từng trang nhỏ như bộ nhớ ảo của hệ điều hành, và báo cáo thông lượng tăng 2 đến 4 lần so với các hệ thống trước đó ở cùng độ trễ.

> [!note] Chạy mô hình trên máy mình
> Các công cụ như Ollama cho phép tải về và chạy mô hình mở trọng số đã lượng tử hóa trên laptop; tải xong thì không cần mạng và không tốn tiền API. Mô hình nhỏ kém hơn mô hình lớn của các hãng, nhưng đủ để học và thử nghiệm.

## Tự kiểm tra

**1.** Một ứng dụng trả lời trung bình 800 token với tốc độ 40 token mỗi giây. Người dùng phàn nàn chậm. Có hai đề xuất: rút prompt từ 3.000 xuống 1.500 token, hoặc yêu cầu câu trả lời dưới 300 token. Đề xuất nào giúp nhiều hơn?

> [!solution] Lời giải
> Viết 800 token mất 20 giây. Giảm xuống 300 token còn 7,5 giây, tiết kiệm 12,5 giây. Rút prompt chỉ giảm thời gian đọc, thường dưới một giây. Rút câu trả lời giúp nhiều hơn hẳn. Hiển thị dần từng token (streaming) cũng làm người dùng thấy đỡ chờ.

**2.** Mô hình 13 tỉ tham số ở 4 bit cần khoảng bao nhiêu GB cho trọng số?

> [!solution] Lời giải
> $13 \times 10^9 \times 0{,}5$ byte $= 6{,}5$ GB, chưa kể KV cache và phần chạy kèm.

**3.** Với cấu hình LLaMA 7B ở trên, một cuộc trò chuyện dài 2.000 token cần bao nhiêu bộ nhớ cho KV cache? Nếu lượng tử hóa trọng số xuống 4 bit nhưng cache vẫn 2 byte mỗi số thì sao?

> [!solution] Lời giải
> $524.288 \times 2.000 \approx 1{,}05$ GB. Lượng tử hóa trọng số không làm cache nhỏ đi: trọng số còn 3,5 GB nhưng cache vẫn 1,05 GB cho mỗi cuộc trò chuyện như vậy, nên khi phục vụ nhiều người, phần cache càng nặng so với trọng số.

> [!sources]
> - Touvron và cộng sự, [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971), 2023, bảng 2.
> - Touvron và cộng sự, [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288), 2023, bảng 1.
> - Kwon và cộng sự, [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023.
> - Hugging Face, [Transformers documentation](https://huggingface.co/docs/transformers/), phần về sinh văn bản và lượng tử hóa.
> - [Ollama](https://github.com/ollama/ollama), kho mã nguồn.
