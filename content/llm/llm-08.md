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

| Độ chính xác | Byte mỗi tham số | Bộ nhớ cho trọng số |
|---|---|---|
| 16 bit | 2 | 14 GB |
| 8 bit | 1 | 7 GB |
| 4 bit | 0,5 | 3,5 GB |

Lượng tử hóa (quantization) là lưu tham số bằng ít bit hơn. Mô hình 4 bit chạy được trên laptop có 8 GB RAM, đổi lại chất lượng giảm một chút. Ngoài trọng số còn cần chỗ cho bộ nhớ đệm KV (KV cache) bên dưới, nên con số thật cao hơn bảng.

> [!deep] Đào sâu: KV cache và phục vụ nhiều người
> Khi viết token thứ 501, mô hình cần key và value của 500 token trước, như trong bài [Attention và Transformer](/#/lesson/llm-05). Tính lại từ đầu mỗi lần thì rất phí, nên các giá trị đó được giữ lại trong **KV cache**. Cache lớn dần theo độ dài văn bản, và với cửa sổ ngữ cảnh dài nó có thể chiếm nhiều bộ nhớ hơn cả trọng số. Máy chủ phục vụ nhiều người cùng lúc gom các yêu cầu thành lô (batching) để dùng GPU hiệu quả. vLLM (Kwon và cộng sự, 2023) quản lý KV cache theo từng trang nhỏ như bộ nhớ ảo của hệ điều hành, và báo cáo thông lượng tăng 2 đến 4 lần so với các hệ thống trước đó ở cùng độ trễ.

> [!note] Chạy mô hình trên máy mình
> Các công cụ như Ollama cho phép tải và chạy mô hình mở trọng số đã lượng tử hóa trên laptop, không cần mạng và không tốn tiền API. Mô hình nhỏ kém hơn mô hình lớn của các hãng, nhưng đủ để học và thử nghiệm.

## Tự kiểm tra

**1.** Một ứng dụng trả lời trung bình 800 token với tốc độ 40 token mỗi giây. Người dùng phàn nàn chậm. Có hai đề xuất: rút prompt từ 3.000 xuống 1.500 token, hoặc yêu cầu câu trả lời dưới 300 token. Đề xuất nào giúp nhiều hơn?

> [!solution] Lời giải
> Viết 800 token mất 20 giây. Giảm xuống 300 token còn 7,5 giây, tiết kiệm 12,5 giây. Rút prompt chỉ giảm thời gian đọc, thường dưới một giây. Rút câu trả lời giúp nhiều hơn hẳn. Hiển thị dần từng token (streaming) cũng làm người dùng thấy đỡ chờ.

**2.** Mô hình 13 tỉ tham số ở 4 bit cần khoảng bao nhiêu GB cho trọng số?

> [!solution] Lời giải
> $13 \times 10^9 \times 0{,}5$ byte $= 6{,}5$ GB, chưa kể KV cache và phần chạy kèm.

> [!sources]
> - Kwon và cộng sự, [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023.
> - Hugging Face, [Transformers documentation](https://huggingface.co/docs/transformers/), phần về sinh văn bản và lượng tử hóa.
> - [Ollama](https://github.com/ollama/ollama), kho mã nguồn.
