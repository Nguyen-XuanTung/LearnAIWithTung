---
id: llm-05
title: Attention và Transformer
format: lecture
---

Đọc hai câu: "Con mèo không ăn cá vì nó no" và "Con mèo không ăn cá vì nó ươn". Bạn biết ngay "nó" ở câu đầu là con mèo, ở câu sau là con cá. Bạn biết vì chữ cuối câu. Để làm được điều tương tự, mô hình cần một cơ chế cho mỗi chữ "nhìn lại" các chữ khác và quyết định chữ nào quan trọng với nó. Cơ chế đó là **attention**, và kiến trúc xây quanh nó là **Transformer**.

## Mỗi token hỏi, các token khác trả lời

Ý tưởng, ở mức trực giác:

- Mỗi token tạo ra một **câu hỏi** (query): "mình đang tìm thông tin gì?"
- Mỗi token cũng có một **nhãn** (key): "mình chứa loại thông tin gì?"
- Token đang xét so câu hỏi của nó với nhãn của từng token trước nó. Khớp càng nhiều, trọng số càng lớn.
- Trọng số được chuẩn hóa để cộng lại bằng 1, rồi token đang xét lấy thông tin của các token khác theo đúng tỉ lệ đó.

Trong mô hình sinh văn bản, mỗi token chỉ được nhìn các token *đứng trước nó*, không nhìn trước tương lai. Đó là attention nhân quả (causal attention), hợp với việc sinh từng token một như bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02) đã mô tả.

## Xem trọng số

Mô phỏng dùng vector đặt tay bốn chiều cho mỗi chữ. Hình dưới là trọng số của chữ cuối câu, trong hai câu chỉ khác nhau chữ đó:

```figure
/images/fig/llm/attention-last.png | Trọng số attention của chữ cuối câu tới tám chữ, cột xanh là mèo, cột cam là cá
caption: Chữ "no" dồn 48% vào "mèo", chỉ 11% vào "cá". Đổi thành "ươn", 36% vào "cá", 8% vào "mèo". Tính bằng đúng phép tính của mô phỏng bên dưới.
```

Chọn đuôi câu, rồi bấm từng chữ để xem nó chú ý tới đâu:

```sim
attention
```

Đọc các con số:

| Chữ đang xét | mèo | cá | Ghi chú |
|---|---|---|---|
| "nó" | 30% | 32% | chưa biết là mèo hay cá |
| "no" (câu đầu) | 48% | 11% | nghiêng hẳn về mèo |
| "ươn" (câu sau) | 8% | 36% | nghiêng về cá |

Ở chữ "nó", trọng số chia gần đều cho mèo và cá: chỉ với các chữ đứng trước, chưa thể biết "nó" là ai. Chữ cuối câu mới quyết định. Mô hình thật cũng vậy: attention nhân quả không cho "nó" nhìn về sau, nên chỉ những chữ đứng sau mới có đủ ngữ cảnh để phân biệt.

## Tính tay một hàng

Lấy chữ "no". Query của nó là $(2;\ -0{,}5;\ 0{,}3;\ 0{,}5)$. Key của "mèo" là $(2;\ 0{,}2;\ 0;\ 1)$, key của "cá" là $(0{,}9;\ 1{,}6;\ 0;\ 1)$. Điểm khớp là tích vô hướng:

$$
\begin{aligned}
\text{mèo:}\ & 2 \cdot 2 - 0{,}5 \cdot 0{,}2 + 0 + 0{,}5 \cdot 1 = 4{,}4 \\
\text{cá:}\ & 2 \cdot 0{,}9 - 0{,}5 \cdot 1{,}6 + 0 + 0{,}5 \cdot 1 = 1{,}5
\end{aligned}
$$

Chia cho $\sqrt{4} = 2$ được 2,2 và 0,75. Softmax lấy $e$ mũ từng điểm rồi chia cho tổng, nên tỉ lệ giữa hai trọng số chỉ phụ thuộc hiệu hai điểm: $e^{2{,}2 - 0{,}75} = e^{1{,}45} \approx 4{,}26$. Trọng số của "mèo" gấp khoảng 4,26 lần của "cá". Hình ghi 48% và 11% vì đã làm tròn; muốn ra đúng từng phần trăm thì cần cả tám điểm để tính tổng ở mẫu số.

Các vector trong mô phỏng được đặt tay để kết quả dễ đọc. Ở mô hình thật, query và key được tính từ embedding của token qua các ma trận học được, có hàng nghìn chiều, và không ai đặt tay con số nào.

## Công thức

Với ma trận query $Q$, key $K$ và value $V$ (phần thông tin được lấy đi), attention tính:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V
$$

$QK^\top$ là điểm khớp giữa từng cặp token. Chia cho $\sqrt{d}$, với $d$ là số chiều, để điểm không quá lớn khi $d$ lớn. Softmax biến điểm thành trọng số cộng lại bằng 1. Nhân với $V$ là lấy tổng có trọng số của thông tin.

## Transformer: xếp chồng nhiều lớp

Một Transformer, theo bài báo gốc của Vaswani và cộng sự (2017), xếp chồng nhiều khối giống nhau. Mỗi khối có:

- **Attention nhiều đầu** (multi-head): nhiều phép attention chạy song song, mỗi đầu có thể chú ý tới một kiểu quan hệ khác nhau.
- **Một mạng nơ-ron nhỏ** áp dụng cho từng token riêng lẻ.
- Các kết nối tắt và chuẩn hóa giúp huấn luyện được nhiều lớp.

Một LLM là hàng chục khối như vậy chồng lên nhau, trên cùng là một lớp biến vector của token cuối thành xác suất cho token tiếp theo.

```pipeline
Token | các mẩu văn bản
Embedding | mỗi token thành một vector
*Các khối Transformer | attention và mạng nơ-ron, lặp nhiều lớp
Xác suất | cho mọi token trong bộ từ vựng
caption: Đường đi của văn bản qua một LLM.
```

> [!deep] Đào sâu: vì sao Transformer thắng
> Trước Transformer, mô hình ngôn ngữ thường dùng mạng hồi quy (RNN), đọc từng token một theo thứ tự và nén mọi thứ đã đọc vào một vector. Thông tin ở xa dễ bị phai, và việc tính không song song được. Attention cho mỗi token nhìn thẳng tới mọi token khác trong một bước, và mọi vị trí được tính cùng lúc trên GPU. Cái giá là chi phí attention tăng theo bình phương độ dài: gấp đôi số token thì số cặp cần so tăng gấp bốn. Đây là một lý do cửa sổ ngữ cảnh dài rất tốn kém, xem [Context window](/#/lesson/llm-09).

## Tự kiểm tra

**1.** Vì sao trong mô phỏng, ở chữ "nó", trọng số cho mèo và cá gần bằng nhau?

> [!solution] Lời giải
> Attention nhân quả chỉ cho "nó" nhìn các chữ đứng trước. Tới chỗ đó, câu chưa có thông tin nào phân biệt mèo hay cá, nên không có lý do để nghiêng về bên nào. Chữ cuối câu, "no" hay "ươn", mới mang thông tin quyết định.

**2.** Một câu 1.000 token cần so bao nhiêu cặp token trong một lớp attention, nếu tính mọi cặp? Với 2.000 token thì sao?

> [!solution] Lời giải
> Khoảng $1.000^2 = 1.000.000$ cặp. Với 2.000 token là khoảng 4.000.000 cặp, gấp bốn lần. Với attention nhân quả thì chỉ khoảng một nửa số đó, nhưng vẫn tăng theo bình phương.

**3.** Ở câu "ươn", query của chữ cuối là $(-0{,}3;\ 2;\ 0;\ 0{,}5)$. Dùng key của "mèo" và "cá" ở phần tính tay, trọng số của "cá" gấp bao nhiêu lần của "mèo"?

> [!solution] Lời giải
> Điểm với "mèo": $-0{,}3 \cdot 2 + 2 \cdot 0{,}2 + 0 + 0{,}5 \cdot 1 = 0{,}3$. Điểm với "cá": $-0{,}3 \cdot 0{,}9 + 2 \cdot 1{,}6 + 0 + 0{,}5 \cdot 1 = 3{,}43$. Chia cho 2 được 0,15 và 1,715. Tỉ lệ là $e^{1{,}565} \approx 4{,}78$, gần với 36% chia 8% trong hình; chênh lệch là do hai số trong hình đã làm tròn.

> [!sources]
> - Vaswani và cộng sự, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS 2017.
> - Zhang và cộng sự, [Dive into Deep Learning](https://d2l.ai/), chương về attention và Transformer.
> - Jurafsky và Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), chương về Transformer.
