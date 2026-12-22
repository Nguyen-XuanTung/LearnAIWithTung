---
id: nlp-10
title: BERT và Transformer cho NLP ứng dụng
format: lecture
---

## Cùng một khối Transformer, hai cách nhìn câu

BERT và GPT đều xếp chồng các lớp Transformer. Chỗ khác nhau quan trọng nhất là mặt nạ chú ý (attention mask): mỗi vị trí được phép nhìn tới những vị trí nào.

```figure
/images/fig/nlp/nlp-attn-masks.png | Trọng số chú ý của ba vị trí thật và một vị trí [PAD] với mặt nạ hai chiều và mặt nạ nhân quả
caption: Mỗi hàng là một vị trí đang đọc, cộng lại bằng 1. Bên trái, vị trí 2 nhìn cả vị trí 1 trước nó lẫn vị trí 3 sau nó. Bên phải, vị trí 1 chỉ nhìn chính nó. Cột [PAD] bị che ở cả hai. Tính bằng hàm build_attention_mask và softmax của ví dụ.
```

BERT là bộ mã hóa (encoder): đọc cả câu rồi mới hiểu, nên hợp với phân loại câu và nhận dạng thực thể. GPT là bộ giải mã (decoder) sinh từng từ, nên không được nhìn trước những từ chưa sinh.

## Mặt nạ cộng vào điểm trước softmax

Điểm giữa vị trí $i$ và $j$ là $s_{ij} = q_i \cdot k_j / \sqrt{d}$. Mặt nạ $M$ cộng 0 vào ô được nhìn và $-\infty$ vào ô bị che, nên sau softmax ô bị che nhận đúng 0.

Tính tay hàng 2 của hình. Ví dụ lấy $q = k = v$ là bốn vector dài $d = 4$, và điểm của vị trí 2 với bốn vị trí là 0, 2, 2, 5 (ô cuối là [PAD]).

- BERT che [PAD]: tổng $e^0 + e^2 + e^2 = 1 + 7{,}389 + 7{,}389 = 15{,}778$, nên trọng số là $1/15{,}778 = 0{,}063$ và $7{,}389/15{,}778 = 0{,}468$ hai lần.
- GPT che thêm vị trí 3: tổng $1 + 7{,}389 = 8{,}389$, trọng số $0{,}119$ và $0{,}881$.
- Quên che [PAD]: $e^5 = 148{,}4$ áp đảo, [PAD] nhận $148{,}4/164{,}2 = 0{,}904$.

```output
BERT: 0.063 0.468 0.468 0.000
GPT:  0.119 0.881 0.000 0.000
Quên che [PAD]: 0.006 0.045 0.045 0.904
```

$$
\alpha_{ij} = \frac{\exp(s_{ij} + M_{ij})}{\sum_k \exp(s_{ik} + M_{ik})}
$$

Với BERT, $M_{ij} = -\infty$ khi vị trí $j$ là [PAD]. Với GPT, thêm $M_{ij} = -\infty$ khi $j > i$.

## PyTorch và Hugging Face đánh dấu ngược nhau

Trong `nn.TransformerEncoder`, tham số `src_key_padding_mask` dùng `True` cho vị trí bị che. Còn `attention_mask` mà tokenizer của Hugging Face trả về dùng 1 cho token thật và 0 cho [PAD].

Đưa thẳng mặt nạ kiểu Hugging Face vào PyTorch thì mọi token thật bị che. Câu có [PAD] chỉ còn nhìn [PAD]; câu không có [PAD] bị che hết cả hàng, softmax ra `nan`:

```output
Mặt nạ đúng, ra nan:  False False
Mặt nạ ngược, ra nan: False True
```

Bộ phân loại của ví dụ lấy trung bình vector của các token thật (masked mean pooling) rồi đưa qua một lớp tuyến tính. BERT gốc dùng vector cuối của token `[CLS]` làm đại diện cho cả câu.

## Học từ đầu trên 27 câu

Tệp `product_reviews_vi.csv` có 300 dòng nhưng chỉ 28 câu khác nhau. Như trong bài [Text Classification và Sentiment Analysis: Truyền thống vs Hiện đại](/#/lesson/nlp-03), ta chấm bằng leave-one-out: học trên 27 câu, đoán câu còn lại, lặp 28 lần.

```output
Tham số: 23.490, câu học mỗi lần: 27
Đúng hết câu học: 28/28 lần
Luôn đoán khen:   16/28
Transformer:      18/28
```

Cả 28 lần, mô hình đúng hết câu học. Với câu bỏ ra, nó chỉ hơn mốc luôn đoán khen 2 câu. 23.490 tham số học từ 27 câu thì thuộc lòng được, nhưng ngoài 27 câu đó nó không biết gì về tiếng Việt.

## Mô hình học sẵn mang theo kiến thức

BERT được học trước (pre-training) trên hai kho văn bản: BooksCorpus với 800 triệu từ và Wikipedia tiếng Anh với 2,5 tỷ từ. Nhiệm vụ lúc học trước: che ngẫu nhiên 15% số token rồi đoán lại (masked language model), không cần nhãn nào.

Sau đó tinh chỉnh (fine-tuning): thêm một lớp phân loại trên vector `[CLS]` rồi học tiếp cả mô hình với tốc độ học nhỏ. Bài báo BERT nêu các mức chạy tốt là tốc độ học `5e-5`, `3e-5` hoặc `2e-5`, từ 2 đến 4 epoch.

Với tiếng Việt, PhoBERT học trước trên văn bản đã tách từ ghép (như "sinh_viên"), nên câu đưa vào cũng cần tách từ như vậy; xem bài [Tiền xử lý văn bản và tiếng Việt thực chiến](/#/lesson/nlp-01). Bài này không chạy PhoBERT, vì cần tải mô hình về máy, nên không có con số nào để so với 18/28.

## Khi nào dùng

- Bộ mã hóa hai chiều (BERT, PhoBERT): phân loại, nhận dạng thực thể, so độ giống của hai câu.
- Bộ giải mã nhân quả (GPT): sinh văn bản từng token.
- Ít câu gán nhãn: tinh chỉnh mô hình học sẵn, đừng học Transformer từ đầu. Luôn đặt cạnh một mốc đơn giản như luôn đoán lớp đông.

## Tự kiểm tra

**1.** Hàng 1 của hình có điểm 2, 0, 0 với ba vị trí thật. Tính trọng số theo mặt nạ BERT.

> [!solution] Lời giải
> Tổng $e^2 + 1 + 1 = 9{,}389$. Vị trí 1 nhận $7{,}389/9{,}389 = 0{,}787$, hai vị trí kia mỗi vị trí $1/9{,}389 = 0{,}107$, [PAD] nhận 0. Hình làm tròn thành 0,79 và 0,11.

**2.** Vì sao câu có [PAD] không ra `nan` khi mặt nạ bị ngược, dù kết quả vẫn sai?

> [!solution] Lời giải
> Mặt nạ ngược che các token thật nhưng để lộ [PAD]. Câu có [PAD] vẫn còn ít nhất một ô được nhìn, nên softmax có số để chia. Kết quả là số bình thường nhưng chỉ tổng hợp từ [PAD], nên không mang nghĩa gì. Lỗi kiểu này không làm chương trình dừng, chỉ làm mô hình học kém.

**3.** 18/28 so với 16/28 có đủ để nói Transformer học được quy luật khen chê không?

> [!solution] Lời giải
> Chưa. Hiệu chỉ 2 câu, mỗi câu là 1/28, tức khoảng 3,6 điểm phần trăm. Với 28 câu, chênh 2 câu có thể do may rủi. Muốn kết luận cần thêm câu khác nhau, hoặc so với mô hình khác trên cùng cách chia, như bảng leave-one-out ở bài phân loại văn bản.

## Thực hành với code

Ví dụ: `examples/nlp/nlp-10.py`. Dựng mặt nạ hai chiều và nhân quả:

```snippet
attention_masks
```

Bộ phân loại với `nn.TransformerEncoder`, che [PAD] và lấy trung bình các token thật:

```snippet
transformer_classifier
```

Học từ đầu và chấm bằng leave-one-out:

```snippet
leave_one_out
```

```snippet
main_run
```

> [!deep] Đào sâu: tinh chỉnh PhoBERT bằng Hugging Face
> Đoạn dưới là phác thảo, chưa chạy trong bài: nó tải mô hình `vinai/phobert-base-v2` về máy. Lớp phân loại thêm vào được khởi tạo ngẫu nhiên, nên thư viện sẽ cảnh báo một số trọng số mới được tạo.
>
> ```python
> from transformers import AutoTokenizer, AutoModelForSequenceClassification
> import torch
>
> name = "vinai/phobert-base-v2"
> tok = AutoTokenizer.from_pretrained(name)
> model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
>
> texts = ["giao_hàng nhanh , đóng_gói cẩn_thận"]  # đã tách từ ghép
> batch = tok(texts, padding=True, truncation=True, return_tensors="pt")
> out = model(**batch, labels=torch.tensor([1]))
> out.loss.backward()
> ```
>
> `batch` đã có `attention_mask` theo quy ước của Hugging Face, nên không cần tự dựng mặt nạ. Bài báo BERT cũng ghi rằng tinh chỉnh BERT-large đôi khi không ổn định trên tập nhỏ; nhóm tác giả chạy lại nhiều lần, mỗi lần xáo dữ liệu và khởi tạo lớp phân loại khác, rồi chọn mô hình tốt nhất trên tập phát triển.

> [!deep] Đào sâu: vì sao BERT không thay mọi token bị chọn bằng [MASK]
> Token `[MASK]` chỉ xuất hiện lúc học trước, không bao giờ có lúc tinh chỉnh. Để bớt lệch giữa hai giai đoạn, trong 15% token được chọn, BERT thay 80% bằng `[MASK]`, 10% bằng một token ngẫu nhiên và giữ nguyên 10%. Mô hình không biết token nào sẽ bị hỏi hay đã bị thay, nên phải giữ biểu diễn theo ngữ cảnh cho mọi token.

> [!sources]
> - Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, NAACL 2019.
> - Dat Quoc Nguyen, Anh Tuan Nguyen, PhoBERT: Pre-trained language models for Vietnamese, Findings of EMNLP 2020.
> - Ashish Vaswani và cộng sự, Attention Is All You Need, NeurIPS 2017.
> - Hugging Face NLP Course, chương 3: tinh chỉnh mô hình học sẵn.
> - PyTorch Documentation: `nn.TransformerEncoder`, `src_key_padding_mask`.
> - Hugging Face Transformers Documentation: `AutoModelForSequenceClassification`, `attention_mask`.
