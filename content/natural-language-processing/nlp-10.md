---
id: nlp-10
slug: transformer-language-models
course: natural-language-processing
order: 10
title: "Mô hình ngôn ngữ Transformer: BERT và GPT"
englishTitle: Transformer Language Models
difficulty: advanced
estimatedMinutes: 15
prerequisites: [dl-19, nlp-08, nlp-09]
tags: [bert, gpt, mlm, clm]
sources: [slp3, hf-nlp]
playground: null
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**BERT**, **GPT** và **T5** là ba họ mô hình ngôn ngữ Transformer tiền huấn luyện nền tảng, thay thế vector tĩnh của Word2Vec bằng **biểu diễn ngữ cảnh động** thay đổi theo từng câu.

Chúng đóng vai trò xương sống cho hầu hết ứng dụng NLP hiện đại: phân loại, NER và tìm kiếm ngữ nghĩa (BERT), sinh văn bản và hội thoại tự hồi quy (GPT), hay dịch máy và tóm tắt có điều kiện (T5).

![Sơ đồ so sánh kiến trúc BERT (Encoder / MLM) và GPT (Decoder / CLM)](/diagrams/nlp-10.svg)

**Quan sát hình:** Cùng nhận đầu vào chuỗi token, nhánh **BERT** dùng mặt nạ hai chiều (chỉ chặn `[PAD]`) để khôi phục 15% token bị che (**MLM**, quy tắc 80/10/10); nhánh **GPT** dùng **Causal Mask** che mọi vị trí tương lai $j > i$ để tối ưu dự đoán token kế tiếp (**CLM**) và Perplexity.

**Công thức quan trọng nhất:** Cơ chế chọn hướng nhìn ngữ cảnh của các kiến trúc nằm ở ma trận mặt nạ cộng $M$ trước Softmax:

$$\alpha = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right)$$

Đặt $M = -\infty$ tại cột `[PAD]` cho phép nhìn hai chiều như BERT, còn đặt thêm $M_{i, j} = -\infty$ với $j > i$ ép mô hình chỉ nhìn quá khứ như GPT.

**Khi nào nên sử dụng:** Chọn kiến trúc theo hướng luồng thông tin của bài toán; lưu ý embedding thô của BERT chưa tinh chỉnh thường bị dồn góc (**dị hướng**), cần trừ trung bình hoặc tinh chỉnh tương phản (`nlp-11`).

| Họ mô hình | Kiến trúc & Mặt nạ | Mục tiêu tiền huấn luyện | Phù hợp cho |
| --- | --- | --- | --- |
| **BERT** | Encoder-only, hai chiều | MLM (che 15% token) | Phân loại, NER, hỏi đáp, embedding |
| **GPT** | Decoder-only, nhân quả ($j \le i$) | CLM (đoán từ tiếp theo) | Sinh văn bản, viết code, đối thoại |
| **T5** | Encoder-Decoder + Cross-Attn | Khôi phục đoạn che (Span) | Dịch máy, tóm tắt, chuyển đổi chuỗi |

**Ví dụ đơn giản:** Trên `256` câu tiếng Việt, khi điền từ giữa câu phụ thuộc vế phải như `"hôm nay minh mang [MASK] ra sân cầu lông"`, `Mini-BERT` đạt `14/16 = 0.8750`, áp đảo `Mini-GPT` (`1/16 = 0.0625`). Ngược lại, `Mini-GPT` sinh tự hồi quy mạch lạc với `Val Perplexity = 1.9297`.

<!-- tier:core -->
## So sánh Word2Vec, BERT Encoder và GPT Decoder

Kế thừa khối Transformer Pre-LN ở `dl-19`, mặt nạ Padding/Causal ở `nlp-08`, bộ tách subword với special tokens ở `nlp-09`, và khái niệm Perplexity từ `nlp-04`, bảng dưới đây tóm tắt bước nhảy từ biểu diễn tĩnh sang mô hình ngôn ngữ Transformer:

| Tiêu chí so sánh | Word2Vec (`nlp-05`) | BERT (Encoder-only) | GPT (Decoder-only) |
| --- | --- | --- | --- |
| Biểu diễn mỗi từ | Một vector tĩnh duy nhất cho mọi câu | Vector động thay đổi theo ngữ cảnh 2 chiều | Vector động chỉ phụ thuộc tiền tố bên trái |
| Mặt nạ Self-Attention | Không có Attention | Chỉ che cột `[PAD]` | Che cả `[PAD]` lẫn vị trí tương lai ($j > i$) |
| Mục tiêu tiền huấn luyện | Dự đoán lân cận cửa sổ (SGNS/CBOW) | **MLM**: che 15% theo tỷ lệ 80/10/10 | **CLM**: dự đoán token kế tiếp $x_{t+1}$ |
| Đầu vào đặc trưng | Chỉ số từ trong từ điển | Token + Positional + Segment (`[CLS]`, `[SEP]`) | Token + Positional (`[BOS]`, `[EOS]`) |
| Điểm mạnh ứng dụng | Nhẹ, nhanh trên CPU | Phân loại, NER, hỏi đáp, tìm kiếm ngữ nghĩa | Sinh văn bản, viết code, đối thoại tự hồi quy |

## Mặt nạ chú ý và mục tiêu MLM so với CLM

Trên mini-batch kích thước `(N, T)` với chiều ẩn `d_model` và $h$ head ($d_k = d_{\text{model}} / h$), bảng dưới đây tóm tắt quy ước các tensor chính:

| Thành phần | Kích thước tensor | Kiểu dữ liệu và ý nghĩa |
| --- | --- | --- |
| `input_ids` / `segment_ids` | `(N, T)` | `int64`, chỉ số token và mã phân đoạn (`0` câu A, `1` câu B cho BERT) |
| `attn_mask` | `(N, 1, T, T)` | `float32`, `0.0` ở ô hợp lệ, `-inf` ở cột `[PAD]` hoặc $j > i$ |
| `hidden` / `logits` | `(N, T, d_model)` / `(N, T, V)` | Biểu diễn tầng cuối và điểm thô qua `lm_head` chia sẻ trọng số |
| `mlm_labels` / `clm_targets` | `(N, T)` | `int64`, nhãn thật tại vị trí tính loss và `-100` ở vị trí bỏ qua |

Ma trận điểm chú ý thô $S = \frac{QK^\top}{\sqrt{d_k}}$ đi qua mặt nạ cộng $M$ (`0` ở ô hợp lệ, $-\infty$ ở ô bị chặn) trước Softmax:

$$
\alpha = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right), \qquad M_{n, i, j} = \begin{cases} -\infty & \text{nếu } p_{n, j} = \text{True} \text{ (cột [PAD])} \\ -\infty & \text{nếu chế độ causal và } j > i \\ 0 & \text{ngược lại} \end{cases}
$$

**1. BERT và quy tắc MLM 80/10/10:** Để không bị rò rỉ đáp án qua ngữ cảnh hai chiều nhưng cũng tránh lệch phân phối giữa lúc train (có `[MASK]`) và lúc suy luận (không có `[MASK]`), trên 15% token được chọn vào tập $\mathcal{M}$, BERT thay `80%` bằng `[MASK]`, `10%` bằng token ngẫu nhiên, và `10%` giữ nguyên token gốc. Các vị trí ngoài $\mathcal{M}$ đặt nhãn `-100` để `CrossEntropyLoss(ignore_index=-100)` bỏ qua:

$$
L_{\text{MLM}}(\theta) = -\frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \log P_\theta(x_t \mid \tilde{x})
$$

**2. GPT và CLM + Perplexity:** Mô hình hóa trực tiếp tích xác suất chuỗi từ trái sang phải $P_\theta(x_{1:T}) = \prod_{t=1}^T P_\theta(x_t \mid x_{<t})$. Trên tập vị trí hợp lệ $\mathcal{V}$ (khác `[PAD]`), mất mát và Perplexity là:

$$
L_{\text{CLM}}(\theta) = -\frac{1}{|\mathcal{V}|} \sum_{t \in \mathcal{V}} \log P_\theta(x_t \mid x_{<t}), \qquad \operatorname{PPL}(x) = \exp\!\left(L_{\text{CLM}}(\theta)\right)
$$

Cả BERT và GPT thường áp dụng **Weight Tying** ($W_{\text{vocab}} = E$) giữa bảng embedding và đầu dự đoán từ vựng để giảm mạnh số tham số. Để rút trích vector câu từ BERT, ta dùng **Masked Mean Pooling** (chỉ cộng trung bình trên các token thật rồi chuẩn hóa $\ell_2$) thay vì chỉ lấy `[CLS]`. Điều này mở đường cho việc thích ứng mô hình lớn bằng Full Fine-tuning hoặc nhánh hạng thấp **LoRA** ($W = W_0 + \frac{\alpha}{r}BA$) ở `nlp-11`.

**Ví dụ tính bằng tay:**
- **Attention trên chuỗi `["[CLS]", "trời", "mưa", "[PAD]"]` ($d_k = 4$):** Với $q_0=[2,0,0,0], q_1=[0,2,0,0], q_2=[0,2,2,0], q_3=[5,5,5,5]$, điểm thô tại $t = 1$ (`"trời"`) là $[0, 2, 2, 5]$. Ở **BERT**, chỉ che cột `3` (`[PAD]`), tổng $1 + e^2 + e^2 = 15.7781$ cho trọng số $[0.0634, 0.4683, 0.4683, 0.0]$ và đầu ra $[0.1268, 1.8732, 0.9366, 0.0]$ (nhận tín hiệu $0.9366$ từ từ tương lai `"mưa"`). Ở **GPT**, che thêm $j = 2$ (`"mưa"`), tổng $1 + e^2 = 8.3891$ cho trọng số $[0.1192, 0.8808, 0.0, 0.0]$ và đầu ra $[0.2384, 1.7616, 0.0, 0.0]$ (thành phần thứ ba bằng `0.0`).
- **Hàm mất mát trên 4 token:** Nếu 1 vị trí che có logits `[0, 1, 2, 0]` (nhãn `2`), $p = 7.3891 / 12.1073 \approx 0.6103 \implies L_{\text{MLM}} \approx 0.4938$. Nếu CLM có 2 bước (nhãn `1` với logits `[0, 1.5, 0.5, 0]` cho $L_0 \approx 0.5956$, và nhãn `2` với $L_1 \approx 0.4938$), trung bình $L_{\text{CLM}} \approx 0.5447$ và $\text{PPL} = \exp(0.5447) \approx 1.7241$.

## Code mẫu: Mặt nạ chú ý chung cho BERT và GPT

Đoạn trích từ `examples/natural-language-processing/nlp-10.py` tạo additive mask `(N, 1, T, T)` dùng chung cho cả Encoder hai chiều và Decoder nhân quả:

```python
def build_attention_mask(
    seq_len: int,
    is_causal: bool,
    pad_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size = pad_mask.shape[0] if pad_mask is not None else 1
    device = pad_mask.device if pad_mask is not None else torch.device("cpu")
    mask = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=torch.float32, device=device)
    if is_causal:
        future = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
        mask = mask.masked_fill(future.unsqueeze(0).unsqueeze(0), float("-inf"))
    if pad_mask is not None:
        mask = mask.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
    return mask
```

- **Chặt tương lai bằng `diagonal=1`:** Giữ nguyên đường chéo chính ($j = i$) ở `0.0` và chỉ gán `-inf` cho các cột $j > i$ khi `is_causal=True`.
- **Phát sóng `pad_mask` qua trục khóa `(N, 1, 1, T)`:** Chỉ chặn cột $j$ là `[PAD]`, không chặn hàng truy vấn.
- **Thực nghiệm đối chiếu `Mini-BERT` vs `Mini-GPT` (`256` câu tiếng Việt, `d_model=48`, `2` lớp, `20` epoch):** Trên 16 câu điền từ chưa từng thấy có tiền tố giống hệt nhau (`"hôm nay minh mang [MASK] ra ..."`), nhờ nhìn thấy ngữ cảnh phải, `BERT Cloze=0.8750` (`14/16`) áp đảo hoàn toàn `GPT=0.0625` (`1/16`, đoán lặp `'ấm'`). Ở chiều ngược lại, `Mini-GPT` đạt `Val CLM Loss = 0.6574` (`Val Perplexity = 1.9297`) và sinh tự hồi quy mạch lạc tiền tố `"hôm nay minh mang máy"` thành `"hôm nay minh mang máy ra phòng lập trình"`. Khi thử Mean-Pooling Cosine trên BERT chưa fine-tune, điểm thô giữa cùng và khác chủ đề đều dồn vào `0.93-0.98` (`Top-1 = 0.2500`), nhưng sau trừ trung bình cộng tăng lên `Top-1 = 0.3125` (`cos = 0.5289` cho truy vấn công nghệ).

## Quy trình tiền huấn luyện, lựa chọn kiến trúc và lỗi thường gặp

Quy trình dựng mô hình Transformer LM chuẩn gồm năm bước: (1) đóng gói đầu vào (`[CLS] + tokens + [SEP]` cho BERT hoặc cặp dịch 1 bước `[BOS] + tokens`, `tokens + [EOS]` với padding `-100` cho GPT); (2) tạo additive mask `(N, 1, T, T)` chặn `[PAD]` và thêm tam giác trên nếu là GPT; (3) tạo mặt nạ động 80/10/10 cho MLM ở từng epoch; (4) truyền qua chồng khối Transformer Pre-LN và chiếu ra từ điển có `weight tying`; (5) tối ưu bằng `AdamW` kèm `clip_grad_norm_`, đánh giá BERT qua Cloze/Cosine và GPT qua Validation Perplexity.

| Họ kiến trúc | Đại diện tiêu biểu | Phù hợp cho | Giới hạn cần lưu ý |
| --- | --- | --- | --- |
| **Encoder-only** | BERT, RoBERTa, PhoBERT | Phân loại, NER, tìm kiếm ngữ nghĩa | Không sinh văn bản tự nhiên trực tiếp |
| **Decoder-only** | GPT, LLaMA, Qwen | Sinh văn bản, viết code, đối thoại | Kém tối ưu hơn Encoder cho embedding nếu chưa fine-tune |
| **Encoder-Decoder** | T5, BART, mBART | Dịch máy, tóm tắt điều kiện dài | Hai nhánh nặng hơn khi chỉ cần phân loại hoặc sinh |

Năm lỗi hay gặp: quên đặt `-100` trong `mlm_labels`/`clm_targets` làm mô hình học đoán `[PAD]` (`0`); quên dịch nhãn 1 bước ở GPT khiến mô hình học hàm đồng nhất; gom cả vector `[PAD]` khi Mean Pooling; dùng Cosine thô của BERT chưa trừ dị hướng hoặc chưa fine-tuning đối chiếu (`nlp-11`); và nhầm quy ước boolean của `nn.MultiheadAttention` (`True` là bị chặn).

## Kiến thức cần nhớ

- **BERT (Encoder-only)** dùng Attention hai chiều và mục tiêu **MLM** (che 15% token theo quy tắc 80/10/10), vượt trội ở các tác vụ hiểu ngữ cảnh (như điền từ Cloze đạt `0.8750` so với `0.0625` của GPT).
- **GPT (Decoder-only)** dùng **Causal Mask** che vị trí $j > i$ để huấn luyện song song mục tiêu **CLM**, tối ưu xác suất chuỗi và **Perplexity** cho bài toán sinh văn bản.
- **Weight Tying** chia sẻ ma trận `lm_head` với `token_emb`, còn **Masked Mean Pooling** kết hợp trừ dị hướng (hoặc fine-tuning ở `nlp-11`) giúp rút trích embedding câu chất lượng cho tìm kiếm ngữ nghĩa.

<!-- tier:deep -->
## Đào sâu: Hiện tượng dị hướng (Anisotropy) trong không gian Embedding ngữ cảnh

Một kết quả thực nghiệm đáng chú ý trong `nlp-10.py` là ngay cả sau khi tiền huấn luyện MLM thành công, độ tương đồng Cosine thô giữa các câu **cùng chủ đề lẫn khác chủ đề** từ Mean Pooling của BERT đều bị dồn chặt vào khoảng rất cao `0.93-0.98`, khiến Top-1 tìm kiếm chỉ đạt `0.2500`. Hiện tượng hình học này gọi là **tính dị hướng (anisotropy)**: thay vì trải đều theo mọi hướng trên mặt cầu đơn vị (đẳng hướng), các vector biểu diễn tầng cuối của Transformer thường tập trung thành một **hình nón hẹp** quanh một hướng trung bình chung $\mu \neq \mathbf{0}$.

Nguyên nhân sâu xa đến từ hai yếu tố: (1) hàm mục tiêu Softmax kết hợp **Weight Tying** ép vector ẩn hướng về các từ phổ biến có tần suất cao chiếm nhiều không gian trong biểu diễn trung bình; (2) phép cộng Residual cùng `LayerNorm` qua nhiều tầng bảo toàn thành phần phổ biến giữa các câu. Khi hai câu bất kỳ $u, v$ cùng chia sẻ thành phần dịch chuyển $\mu$, tích vô hướng $u^\top v$ bị chi phối bởi $\lVert \mu \rVert_2^2$ khiến $\cos(u, v) \to 1$ ngay cả khi nội dung hoàn toàn khác nhau.

Hai cách xử lý trực tiếp hiện tượng này là:
1. **Hậu xử lý trừ trung bình cộng (Mean-Centering / Whitening):** Tính vector trung bình $\mu = \frac{1}{M}\sum_{j=1}^M e_j$ trên tập tài liệu, dịch chuyển $\tilde{e}_j = e_j - \mu$ rồi chuẩn hóa lại $\ell_2$, giúp tách rõ phương sai phân biệt chủ đề (đưa điểm Cosine truy vấn công nghệ từ `0.9466` thổi phồng về `0.5289` thực chất và nâng Top-1 lên `0.3125`).
2. **Fine-tuning tương phản (InfoNCE / Contrastive Learning):** Huấn luyện trực tiếp trên cặp câu đồng nghĩa để kéo các cặp dương lại gần và đẩy các cặp âm ra xa trên mặt cầu đơn vị, giải quyết triệt để dị hướng như sẽ thực hành ở `nlp-11`.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), các chương về *Transformers*, *Large Language Models* và *Masked Language Models* tại https://web.stanford.edu/~jurafsky/slp3/.
- Khóa học *Hugging Face NLP Course* (nguồn `hf-nlp`), Chương 1 và Chương 2 (*Transformer Models*) tại https://huggingface.co/learn/nlp-course/.
