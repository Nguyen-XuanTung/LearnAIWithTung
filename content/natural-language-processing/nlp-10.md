---
id: nlp-10
slug: transformer-language-models
course: natural-language-processing
order: 10
title: "Mô hình ngôn ngữ Transformer: BERT và GPT"
englishTitle: Transformer Language Models
difficulty: advanced
estimatedMinutes: 35
prerequisites: [dl-19, nlp-08, nlp-09]
tags: [bert, gpt, mlm, clm]
sources: [slp3, hf-nlp]
playground: null
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ hiểu rõ cách kiến trúc Transformer được chuyên biệt hóa thành hai họ mô hình ngôn ngữ nền tảng là BERT và GPT, đồng thời tự cài đặt được cả hai mô hình từ đầu bằng PyTorch:

1. Phân biệt được kiến trúc **Encoder-only (BERT)** với cơ chế chú ý hai chiều và **Decoder-only (GPT)** với cơ chế chú ý nhân quả một chiều từ trái sang phải.
2. Trình bày và cài đặt được hai hàm mục tiêu tiền huấn luyện cốt lõi: **Masked Language Modeling (MLM)** kèm quy tắc che token 80/10/10 của BERT và **Causal Language Modeling (CLM)** kèm Perplexity của GPT.
3. Tự tính bằng tay sự khác biệt về trọng số Attention, đầu ra ngữ cảnh và hàm mất mát giữa BERT và GPT trên một chuỗi có token đệm `[PAD]`, sau đó đối chiếu khớp với PyTorch.
4. Hiểu cách rút trích vector biểu diễn câu từ BERT để tính **Cosine Similarity** cho tìm kiếm ngữ nghĩa, cách GPT sinh văn bản tự hồi quy và nguyên lý thích ứng mô hình tiền huấn luyện (Fine-tuning và PEFT/LoRA) cho bài học tiếp theo.

## Kiến thức cần biết

Bài học này kết nối trực tiếp ba mảnh ghép quan trọng từ các bài trước:

- **Kiến trúc Transformer (`dl-19`)**: Khối Multi-Head Self-Attention, Position-wise FFN, kết nối tắt Residual và `LayerNorm` theo cấu trúc Pre-LN trên tensor `(N, T, d_model)`.
- **Padding Mask và Causal Mask (`nlp-08`)**: Kỹ thuật gán `-inf` vào ma trận điểm số chú ý trước Softmax để chặn token đệm `[PAD]` hoặc chặn các vị trí tương lai.
- **Tách token subword và token đặc biệt (`nlp-09`)**: Cách BPE và WordPiece chia văn bản thành chuỗi chỉ số nguyên kèm các token điều khiển `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]` và `[MASK]`. Ngoài ra, bạn cũng sẽ gặp lại chỉ số Perplexity đã học ở bài mô hình ngôn ngữ N-gram (`nlp-04`).

## Bài toán cần giải quyết

Ở bài `nlp-05`, Word2Vec gán cho mỗi từ trong từ điển **một vector tĩnh duy nhất**. Do đó, từ `"đá"` trong `"uống nước đá"` và `"đá bóng trên sân"` bị ép dùng chung một vector biểu diễn bất chấp ngữ cảnh hoàn toàn khác nhau. Hơn nữa, nếu huấn luyện một mạng nơ-ron sâu từ đầu cho từng bài toán riêng lẻ như phân tích cảm xúc hay hỏi đáp trên vài nghìn mẫu gán nhãn, mô hình rất dễ quá khớp và thiếu kiến thức ngôn ngữ tổng quát.

Giải pháp thay đổi toàn bộ ngành NLP hiện đại là mô hình **Tiền huấn luyện và Chuyển giao (Pretraining and Transfer Learning)**: huấn luyện một mạng Transformer quy mô lớn trên kho văn bản thô khổng lồ bằng các bài toán tự giám sát (self-supervised, không cần con người gán nhãn thủ công), sau đó tái sử dụng tri thức ngôn ngữ đó cho nhiều tác vụ khác nhau. Tuy nhiên, từ thiết kế Encoder-Decoder gốc cho dịch máy ở `dl-19` và `nlp-08`, câu hỏi đặt ra là nên giữ phần nào của Transformer để phục vụ hai nhu cầu đối lập trong NLP:

1. **Hiểu sâu ngữ cảnh toàn câu**: Các bài toán phân loại văn bản, gán nhãn thực thể NER hay tìm kiếm ngữ nghĩa cần một từ ở giữa câu nhìn thấy đồng thời cả ngữ cảnh bên trái lẫn bên phải để khử nhập nhằng.
2. **Sinh văn bản tự nhiên liên tục**: Các bài toán hoàn thành câu, viết mã nguồn hay đối thoại cần mô hình dự đoán nối tiếp từng token mới từ trái sang phải mà không bị rò rỉ đáp án tương lai trong lúc huấn luyện.

## Ý tưởng cốt lõi

Từ kiến trúc Transformer đầy đủ, cộng đồng nghiên cứu tách riêng hai nhánh chuyên biệt tương ứng với hai nhu cầu trên: **BERT** giữ lại phần Encoder, còn **GPT** giữ lại phần Decoder (bỏ lớp Cross-Attention).

### 1. BERT: kiến trúc Encoder-only và MLM

**BERT** (Bidirectional Encoder Representations from Transformers) sử dụng hoàn toàn khối **Transformer Encoder**. Mỗi token tại vị trí $t$ được phép chú ý tới **mọi token khác ở cả bên trái và bên phải**, ngoại trừ các vị trí đệm `[PAD]`.

Tuy nhiên, nếu cho mô hình hai chiều dự đoán trực tiếp token $x_t$ dựa trên toàn bộ câu, nó có thể "nhìn thấy chính mình" qua các lớp Attention và đạt mất mát bằng 0 một cách tầm thường. BERT giải quyết nút thắt này bằng mục tiêu **Masked Language Modeling**: che ngẫu nhiên một tỷ lệ token đầu vào (thường là 15%) và buộc mô hình khôi phục các token bị che đó dựa trên ngữ cảnh hai phía còn lại.

Nếu thay 100% vị trí được chọn bằng token `[MASK]`, sẽ nảy sinh sự lệch phân phối giữa lúc tiền huấn luyện và lúc sử dụng thực tế (khi phân loại hay trích xuất đặc trưng, câu đầu vào không hề chứa `[MASK]`). Vì vậy, BERT áp dụng **quy tắc thay thế 80/10/10** trên tập 15% vị trí được chọn:

- **80% số lần**: thay token gốc bằng token đặc biệt `[MASK]`.
- **10% số lần**: thay token gốc bằng một token ngẫu nhiên khác trong từ điển để mô hình không tin tưởng mù quáng vào mọi từ đứng xung quanh.
- **10% số lần**: giữ nguyên token gốc nhưng vẫn tính hàm mất mát tại vị trí đó, buộc Encoder duy trì biểu diễn tốt cho cả những token không mang ký hiệu `[MASK]`.

Đầu vào của BERT có dạng `[CLS] + Câu A + [SEP]` (hoặc `[CLS] + Câu A + [SEP] + Câu B + [SEP]` cho cặp câu). Vector biểu diễn tại vị trí mỗi token là tổng của ba bảng embedding có cùng chiều $d_{\text{model}}$: **Token Embedding**, **Positional Embedding** (học được theo vị trí tuyệt đối) và **Segment Embedding** (phân biệt câu A mang chỉ số `0` và câu B mang chỉ số `1`). Trong phiên bản BERT gốc còn có thêm tác vụ phụ Next Sentence Prediction (NSP) trên token `[CLS]`, nhưng các nghiên cứu kế tiếp như RoBERTa cho thấy bỏ NSP và tiền huấn luyện MLM kỹ hơn trên dữ liệu lớn thường hiệu quả hơn.

### 2. GPT: kiến trúc Decoder-only và CLM

**GPT** (Generative Pre-trained Transformer) đi theo hướng **Transformer Decoder-only**. Để đảm bảo khả năng sinh văn bản tự hồi quy, tại vị trí $t$, mô hình chỉ được phép chú ý tới các token từ $1$ đến $t$ và bị chặn hoàn toàn khỏi mọi vị trí $j > t$ bằng **Causal Mask** (mặt nạ tam giác trên gán giá trị $-\infty$).

Nhờ mặt nạ nhân quả này, GPT không cần che `[MASK]` mà vẫn có thể huấn luyện song song toàn bộ chuỗi $T$ token trong một lượt lan truyền xuôi theo mục tiêu **Causal Language Modeling**: đầu ra tại vị trí $t$ dùng để dự đoán token kế tiếp $x_{t+1}$ (tức dịch nhãn mục tiêu sang trái một bước so với đầu vào). Khi suy luận sinh văn bản, mô hình nhận chuỗi mồi ban đầu, dự đoán phân phối xác suất cho token tiếp theo, chọn token mới (theo kiểu tham lam greedy, temperature hoặc top-k), nối vào cuối chuỗi và lặp lại.

### 3. Biểu diễn câu bằng BERT, Cosine Similarity và bước đệm Fine-tuning

Sau khi tiền huấn luyện, làm thế nào dùng BERT cho các bài toán hiểu ngôn ngữ hoặc tìm kiếm ngữ nghĩa?

- **Rút trích vector câu và Cosine Similarity**: Ta có thể lấy vector ẩn tầng cuối tại token `[CLS]`, hoặc phổ biến hơn là dùng **Mean Pooling** (lấy trung bình cộng có mặt nạ các vector ẩn trên mọi token không phải `[PAD]`) rồi chuẩn hóa L2. Độ tương đồng ngữ nghĩa giữa hai câu $u$ và $v$ được đo bằng $\cos(u, v) = \frac{u^\top v}{\lVert u \rVert_2 \lVert v \rVert_2}$.
- **Chia sẻ trọng số (Weight Tying)**: Cả BERT và GPT thường buộc ma trận chiếu đầu ra từ $d_{\text{model}}$ ra kích thước từ vựng $V$ chia sẻ chung bộ nhớ với bảng Token Embedding ($W_{\text{vocab}} = E$), giúp giảm đáng kể số tham số cần học khi $V$ lớn.
- **Thích ứng mô hình cho tác vụ hạ nguồn**: Mô hình tiền huấn luyện có thể được điều chỉnh bằng **Full Fine-tuning** (cập nhật toàn bộ tham số với tốc độ học nhỏ) hoặc **Parameter-Efficient Fine-Tuning (PEFT)** như **LoRA**. Ý tưởng của LoRA là đóng băng ma trận trọng số gốc $W_0$ và chỉ học một phần bù hạng thấp $\Delta W = B A$ có số tham số rất nhỏ, giúp tiết kiệm bộ nhớ khi tinh chỉnh các mô hình lớn. Nội dung chi tiết về Fine-tuning, tìm kiếm ngữ nghĩa nâng cao và LoRA sẽ được thực hành chuyên sâu ở bài `nlp-11`.

![Sơ đồ so sánh kiến trúc BERT (Encoder / MLM) và GPT (Decoder / CLM)](/diagrams/nlp-10.svg)

## Công thức toán học

Xét một mini-batch đầu vào có kích thước $(N, T)$, trong đó $N$ là số câu và $T$ là độ dài tối đa trong batch, biểu diễn chỉ số token là $X \in \{0, \dots, V-1\}^{N \times T}$ với chiều ẩn $d_{\text{model}}$ và số head $h$ ($d_k = d_{\text{model}} / h$).

### 1. Mặt nạ chú ý trong BERT và GPT

Với từng head, ma trận điểm số chú ý thô trước Softmax có dạng $S = \frac{Q K^\top}{\sqrt{d_k}} \in \mathbb{R}^{N \times h \times T \times T}$. Gọi $p \in \{\text{True}, \text{False}\}^{N \times T}$ là cờ đánh dấu vị trí `[PAD]`. Ma trận trọng số chú ý $\alpha$ được tính qua hàm Softmax kèm mặt nạ cộng $M$:

$$
\alpha = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right), \qquad M_{n, i, j} = \begin{cases} -\infty & \text{nếu } p_{n, j} = \text{True} \text{ (cột đệm)} \\ -\infty & \text{nếu chế độ causal và } j > i \\ 0 & \text{ngược lại} \end{cases}
$$

Trong đó:
- Ở **BERT**, cờ causal tắt nên mọi cặp $(i, j)$ không phải `[PAD]` đều có $M_{n, i, j} = 0$, cho phép thông tin chảy theo hai chiều.
- Ở **GPT**, điều kiện $j > i$ gán $M_{n, i, j} = -\infty$, khiến $\alpha_{n, i, j} = \exp(-\infty) / \dots = 0$ sau Softmax và đảm bảo đầu ra tại bước $i$ độc lập hoàn toàn với các token tương lai.

### 2. Hàm mất mát MLM

Cho chuỗi đầu vào $x = (x_1, \dots, x_T)$ đã áp dụng quy tắc che 80/10/10 thành $\tilde{x}$, gọi $\mathcal{M} \subset \{1, \dots, T\}$ là tập các chỉ số vị trí được chọn để che. Với bảng embedding $E \in \mathbb{R}^{V \times d_{\text{model}}}$, tại mỗi vị trí $t \in \mathcal{M}$, mô hình chiếu trạng thái ẩn tầng cuối $h_t \in \mathbb{R}^{d_{\text{model}}}$ qua ma trận $W_{\text{vocab}} \in \mathbb{R}^{V \times d_{\text{model}}}$ (khi chia sẻ trọng số thì $W_{\text{vocab}} = E$) để thu được logits $z_t = W_{\text{vocab}} h_t \in \mathbb{R}^V$:

$$
L_{\text{MLM}}(\theta) = -\frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \log P_\theta(x_t \mid \tilde{x}) = -\frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \log \frac{\exp(z_{t, x_t})}{\sum_{v=1}^{V} \exp(z_{t, v})}
$$

Trong PyTorch, các vị trí $t \notin \mathcal{M}$ được gán nhãn `-100` để `nn.CrossEntropyLoss(ignore_index=-100)` bỏ qua cả tử số lẫn mẫu số trung bình. Giả định ẩn của MLM là các token bị che trong cùng một câu được dự đoán độc lập có điều kiện với nhau khi đã biết ngữ cảnh $\tilde{x}$.

### 3. Hàm mất mát CLM và Perplexity

Khác với MLM chỉ ước lượng phân phối có điều kiện từng phần, GPT mô hình hóa trực tiếp xác suất đồng thời của cả chuỗi token theo quy tắc nhân xác suất:

$$
P_\theta(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P_\theta(x_t \mid x_1, \dots, x_{t-1})
$$

Hàm mất mát CLM trên tập các vị trí hợp lệ $\mathcal{V}$ (loại trừ `[PAD]`) và chỉ số **Perplexity (PPL)** đánh giá mức độ bất ngờ của mô hình ngôn ngữ là:

$$
L_{\text{CLM}}(\theta) = -\frac{1}{|\mathcal{V}|} \sum_{t \in \mathcal{V}} \log P_\theta(x_t \mid x_{<t}), \qquad \operatorname{PPL}(x) = \exp\!\left(L_{\text{CLM}}(\theta)\right)
$$

Perplexity càng gần $1.0$ nghĩa là mô hình dự đoán token tiếp theo càng tự tin và chính xác (nhớ rằng khi so sánh giữa hai mô hình, chúng phải dùng cùng bộ từ vựng tách token).

### 4. Biểu diễn câu Mean Pooling, Cosine Similarity và tổng quan LoRA

Cho đầu ra tầng cuối của BERT là $H \in \mathbb{R}^{T \times d_{\text{model}}}$ và mặt nạ token thật $m_t \in \{0, 1\}$ (bằng $0$ tại `[PAD]`). Vector câu chuẩn hóa thu được bằng Mean Pooling là:

$$
\bar{h} = \frac{\sum_{t=1}^{T} m_t h_t}{\max\left(1, \sum_{t=1}^{T} m_t\right)} \in \mathbb{R}^{d_{\text{model}}}, \qquad u = \frac{\bar{h}}{\max(\|\bar{h}\|_2, \varepsilon)}, \qquad \cos(u, v) = u^\top v \in [-1, 1]
$$

trong đó $\varepsilon = 10^{-12}$ tránh chia cho `0`. Khi thích ứng mô hình lớn cho tác vụ mới bằng phương pháp **LoRA** (Low-Rank Adaptation, sẽ thực hành ở `nlp-11`), ma trận trọng số $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ (quy ước vector cột $h = W x$) được giữ cố định và cộng thêm một nhánh cập nhật hạng thấp có $r \ll \min(d_{\text{in}}, d_{\text{out}})$:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A, \qquad A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}
$$

### Quy ước kích thước tensor và giả định

| Thành phần | Kích thước tensor | Kiểu dữ liệu và ý nghĩa |
| --- | --- | --- |
| `input_ids` | `(N, T)` | `int64`, chỉ số token trong $[0, V-1]$, đệm bằng `pad_id = 0` |
| `segment_ids` (BERT) | `(N, T)` | `int64`, `0` cho đoạn A, `1` cho đoạn B |
| `attn_mask` | `(N, 1, T, T)` | `float32`, `0.0` ở vị trí hợp lệ, `-inf` ở cột `[PAD]` hoặc vị trí $j > i$ |
| `hidden` | `(N, T, d_model)` | `float32`, biểu diễn ngữ cảnh sau tầng Transformer cuối |
| `logits` | `(N, T, V)` | `float32`, điểm số thô trước Softmax qua lớp `lm_head` chia sẻ trọng số với `token_emb` |
| `mlm_labels` / `clm_targets` | `(N, T)` | `int64`, chứa ID nhãn thật tại vị trí cần tính loss và `-100` tại các vị trí bỏ qua |

## Ví dụ tính bằng tay

Để thấy rõ sự khác biệt số học giữa BERT và GPT, ta xét hai phép tính ngắn và đối chiếu với `nlp-10.py`.

**Phần A: Trọng số và đầu ra Self-Attention với chuỗi 4 token ($T = 4, d_k = 4$)**

Xét chuỗi `["[CLS]", "trời", "mưa", "[PAD]"]` có cờ đệm `pad_mask = [False, False, False, True]` và các vector giả định $Q = K = V$:

$$
q_0 = [2, 0, 0, 0], \quad q_1 = [0, 2, 0, 0], \quad q_2 = [0, 2, 2, 0], \quad q_3 = [5, 5, 5, 5]
$$

Cố tình đặt token `[PAD]` ($q_3$) có giá trị rất lớn để kiểm tra mặt nạ có chặn nhiễu triệt để hay không. Xét hàng truy vấn tại vị trí $t = 1$ (`"trời"`):

1. Tính tích vô hướng chia cho $\sqrt{d_k} = \sqrt{4} = 2$:
   - $s_{1,0} = (0 \cdot 2)/2 = 0$, $s_{1,1} = (2 \cdot 2)/2 = 2$, $s_{1,2} = (2 \cdot 2)/2 = 2$, $s_{1,3} = (2 \cdot 5)/2 = 5$.
   - Vector điểm thô là $[0, 2, 2, 5]$.
2. **Với BERT (2 chiều + che `[PAD]`)**: Chỉ vị trí $j = 3$ bị gán $-\infty$, các vị trí còn lại là $[0, 2, 2]$. Ta có $e^0 = 1$, $e^2 \approx 7.3891$, tổng $= 1 + 7.3891 + 7.3891 = 15.7781$:
   - Trọng số chú ý: $\alpha_1^{\text{BERT}} = [0.0634,\; 0.4683,\; 0.4683,\; 0.0000]$.
   - Đầu ra: $0.0634[2,0,0,0] + 0.4683[0,2,0,0] + 0.4683[0,2,2,0] = [0.1268,\; 1.8732,\; 0.9366,\; 0.0000]$. Thành phần thứ ba ($0.9366$) mang thông tin của từ tương lai `"mưa"` truyền ngược về cho `"trời"`.
3. **Với GPT (causal + che `[PAD]`)**: Cả tương lai $j = 2$ (`"mưa"`) và đệm $j = 3$ (`[PAD]`) đều bị gán $-\infty$, chỉ còn $[0, 2]$. Tổng $= 1 + 7.3891 = 8.3891$:
   - Trọng số chú ý: $\alpha_1^{\text{GPT}} = [0.1192,\; 0.8808,\; 0.0000,\; 0.0000]$.
   - Đầu ra: $0.1192[2,0,0,0] + 0.8808[0,2,0,0] = [0.2384,\; 1.7616,\; 0.0000,\; 0.0000]$. Thành phần thứ ba bằng đúng $0.0000$, chứng minh GPT hoàn toàn mù đối với từ đứng sau.

**Phần B: Hàm mất mát MLM và CLM trên từ vựng 4 token**

Giả sử bộ từ vựng gồm 4 lớp `[0, 1, 2, 3]`:

- **Tính MLM Loss**: Chỉ có 1 vị trí bị che ($t = 2$, nhãn thật $y_2 = 2$) với logits $[0.0, 1.0, 2.0, 0.0]$. Ta có $e^0 + e^1 + e^2 + e^0 = 1 + 2.7183 + 7.3891 + 1 = 12.1073$, nên xác suất đúng $p = 7.3891 / 12.1073 \approx 0.6103$ và $L_{\text{MLM}} = -\ln(0.6103) \approx 0.4938$.
- **Tính CLM Loss và Perplexity**: Có 2 bước dự đoán kế tiếp hợp lệ: bước 0 (nhãn `1`, logits $[0.0, 1.5, 0.5, 0.0]$ cho $p_0 = 4.4817 / 8.1304 \approx 0.5512$, mất mát $L_0 = -\ln(0.5512) \approx 0.5956$) và bước 1 (nhãn `2`, logits $[0.0, 1.0, 2.0, 0.0]$ cho $L_1 \approx 0.4938$). Trung bình $L_{\text{CLM}} = (0.5956 + 0.4938) / 2 \approx 0.5447$, và Perplexity bằng $\exp(0.5447) \approx 1.7241$.

## Các bước hoạt động

Quy trình xây dựng và tiền huấn luyện mô hình ngôn ngữ Transformer từ đầu gồm 5 bước:

1. **Chuẩn bị chuỗi đầu vào theo kiến trúc**: Với BERT, đóng gói `[CLS] + tokens + [SEP]` và đệm `[PAD]` về độ dài cố định $T$; với GPT, tạo cặp dịch một bước `x = [BOS] + tokens`, `y = tokens + [EOS]` và đệm `-100` vào nhãn tại các vị trí `[PAD]`.
2. **Xây dựng mặt nạ chú ý cộng (Additive Attention Mask)**: Tạo tensor `(N, 1, T, T)` có `0.0` tại ô hợp lệ và `-inf` tại cột `[PAD]`; bật thêm mặt nạ tam giác trên (`j > i`) nếu là GPT.
3. **Tạo dữ liệu che động cho MLM (chỉ ở BERT)**: Trong mỗi epoch huấn luyện, chọn ngẫu nhiên 15% đến 20% các token không phải token đặc biệt, áp dụng quy tắc 80/10/10 để tạo `masked_ids` và đặt `-100` vào `mlm_labels` tại mọi vị trí còn lại.
4. **Lan truyền xuôi qua chồng khối Transformer Pre-LN**: Cộng Token Embedding, Positional Embedding (và Segment Embedding nếu là BERT), đi qua các khối `LayerNorm -> Self-Attention -> Residual` và `LayerNorm -> GELU FFN -> Residual`, rồi chiếu ra logits từ vựng qua `lm_head` có chia sẻ trọng số (`weight tying`).
5. **Tối ưu bằng AdamW và đánh giá đúng tác vụ**: Tối ưu bằng `AdamW` kèm `clip_grad_norm_`, sau đó đánh giá BERT qua điền từ phụ thuộc ngữ cảnh hai chiều hoặc độ tương đồng Cosine của câu, còn GPT qua Validation Perplexity và khả năng sinh tiếp nối tự hồi quy.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-10.py` cài đặt hoàn chỉnh và chạy xác định trên CPU với `SEED = 42` qua ba đoạn mã chính:

- **Đoạn `masks_and_mlm_clm_hand`**: Cài đặt `build_attention_mask` dùng chung cho cả hai kiến trúc, `apply_bert_masking` theo chuẩn 80/10/10 và `verify_hand_example()`. Kết quả chạy khớp chính xác với ví dụ tính tay ở trên: `BERT weights[t=1] = [0.0634, 0.4683, 0.4683, 0.0]`, `GPT weights[t=1] = [0.1192, 0.8808, 0.0, 0.0]`, `MLM Loss = 0.4938`, `CLM Loss = 0.5447` và `Perplexity = 1.7241`.
- **Đoạn `bert_gpt_architectures`**: Cài đặt `TransformerBlock` (Pre-LN) và `MiniTransformerLM` (`d_model=48, num_heads=4, num_layers=2, d_ff=96`) dùng `self.lm_head.weight = self.token_emb.weight` cho weight tying, cung cấp hai phương thức ứng dụng thực tế là `mean_pool_embeddings` (BERT) và `generate_greedy` (GPT).
- **Đoạn `train_mlm_vs_clm`**: Tiền huấn luyện `Mini-BERT` và `Mini-GPT` trên kho văn bản tiếng Việt gồm `256` câu (`204` train, `52` validation, `75` token) thuộc 4 chủ đề (`the_thao`, `am_thuc`, `cong_nghe`, `giao_duc`), trong đó các tổ hợp dùng cho Cloze probe và truy vấn đều được tách riêng khỏi dữ liệu huấn luyện lẫn validation.
- **Đoạn `probes_and_generation`**: Đánh giá ba năng lực trên dữ liệu chưa từng thấy:
  - **Thí nghiệm 1 (Điền từ phụ thuộc ngữ cảnh phải)**: Trên 16 câu kiểm thử chưa thấy dạng `"hôm nay minh mang [MASK] ra ..."`, tiền tố trước `[MASK]` giống hệt nhau ở cả 4 chủ đề. `Mini-BERT` đạt độ chính xác `14/16 (0.8750)` nhờ nhìn được cụm hành động phía sau như `"ra sân cầu lông"` hay `"ra bếp nấu canh"`, còn `Mini-GPT` chỉ đạt `1/16 (0.0625)` vì mặt nạ causal chặn toàn bộ ngữ cảnh bên phải (dự đoán lặp lại một từ `'ấm'` cho cả 4 chủ đề).
  - **Thí nghiệm 2 (Sinh văn bản tự hồi quy)**: `Mini-GPT` đạt `Val CLM Loss = 0.6574` (`Val Perplexity = 1.9297`) và hoàn thành mạch lạc câu mồi `'hôm nay minh mang máy'` thành `'hôm nay minh mang máy ra phòng lập trình'`, đồng thời bộc lộ hạn chế trôi chủ đề trên tổ hợp hiếm khi chưa qua fine-tuning (`'chiều nay nam mang nồi'` -> `'ra phòng lập trình'`).
  - **Thí nghiệm 3 (Tìm kiếm ngữ nghĩa với Mean-Pooling Cosine Similarity)**: Kết quả cho thấy rõ hiện tượng dị hướng của embedding thô: trước và sau MLM, Cosine thô giữa các cặp cùng chủ đề và khác chủ đề đều dồn vào khoảng `0.93-0.98` (Top-1 chỉ đạt `0.2500`). Khi áp dụng chuẩn hóa trừ trung bình cộng, Top-1 trên tập mô tả ngắn tăng lên `0.3125`; với câu truy vấn chưa thấy `'chiều nay nam mang chuột ra lab viết mã'`, cả 3 kết quả top đầu trên tập validation đều thuộc chủ đề `cong_nghe` (`cos=0.5289` sau trừ trung bình, thay vì `cos=0.9466` bị thổi phồng khi đo thô).

## Khi nào nên sử dụng?

| Họ kiến trúc | Đại diện tiêu biểu | Phù hợp nhất cho | Giới hạn cần lưu ý |
| --- | --- | --- | --- |
| **Encoder-only** | BERT, RoBERTa, PhoBERT | Phân loại văn bản, gán nhãn NER/POS, tìm kiếm ngữ nghĩa, trích xuất embedding câu | Không sinh văn bản tự nhiên trực tiếp; bị giới hạn bởi độ dài ngữ cảnh cố định của Positional Embedding |
| **Decoder-only** | GPT, LLaMA, Qwen | Sinh văn bản, hoàn thành code, đối thoại, trả lời theo ngữ cảnh (in-context learning) | Chỉ nhìn một chiều từ trái sang phải ở mỗi token nên kém tối ưu hơn Encoder thuần khi trích xuất embedding tĩnh cho tìm kiếm nếu không tinh chỉnh thêm |
| **Encoder-Decoder** | T5, BART, mBART | Dịch máy, tóm tắt văn bản có điều kiện đầu vào dài | Kiến trúc hai nhánh nặng hơn khi chỉ cần phân loại hoặc chỉ cần sinh tiếp nối đơn thuần |

## Lỗi thường gặp

- **Quên đặt `-100` (hoặc quên che `[PAD]`) trong `mlm_labels` và `clm_targets`**: Nếu để nhãn là `0` tại các vị trí không che của BERT hoặc vị trí `[PAD]` của GPT, `CrossEntropyLoss` sẽ ép mô hình dự đoán token chỉ số `0` (`[PAD]`) ở khắp mọi nơi, làm sụp đổ chất lượng biểu diễn.
- **Lệch một bước khi tính CLM Loss**: Truyền cùng một tensor `input_ids` làm cả đầu vào lẫn nhãn mục tiêu trong GPT sẽ khiến mô hình học hàm đồng nhất (dự đoán chính token tại vị trí $t$), đạt mất mát gần 0 ngay lập tức nhưng sinh văn bản vô nghĩa. Bắt buộc phải dịch nhãn sang trái 1 bước (`x = seq[:-1]`, `y = seq[1:]`).
- **Gom nhầm vector `[PAD]` khi tính Mean Pooling cho tìm kiếm ngữ nghĩa**: Chia trung bình trực tiếp `hidden.mean(dim=1)` sẽ kéo vector của các câu ngắn về gần vector của token `[PAD]`, khiến độ dài câu làm méo điểm Cosine Similarity. Luôn nhân với mặt nạ `(input_ids != pad_id)` trước khi cộng và chia cho tổng số token thật.
- **Dùng mô hình BERT thô chưa trừ dị hướng (anisotropy) hoặc chưa fine-tuning để đo Cosine thô**: Trong không gian embedding sau MLM, các vector thường tập trung vào một hình nón hẹp khiến độ tương đồng Cosine giữa hai câu bất kỳ đều rất cao (trên `0.90`). Cần áp dụng chuẩn hóa trừ trung bình (mean-centering) hoặc fine-tuning đối chiếu cặp câu như ở bài `nlp-11`.
- **Dùng `torch.ones` làm causal mask rồi truyền sai quy ước Boolean của PyTorch**: Trong `nn.MultiheadAttention`, `attn_mask` kiểu `bool` xem `True` là **bị chặn**, trong khi một số thư viện tự viết lại quy ước `1` là **giữ lại**. Luôn kiểm tra bằng một ví dụ nhỏ xem hàng 0 của ma trận trọng số chú ý có bằng `[1, 0, 0, ...]` hay không.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm kiểm tra quy tắc che 80/10/10 của MLM, tính toán CLM Loss và Perplexity, tính chất song song của mặt nạ nhân quả trong GPT, kỹ thuật Mean Pooling đo Cosine Similarity, và hoàn thiện bài tập lập trình `nlp-10-ex1` cài đặt `masked_self_attention` cùng `compute_lm_loss` bằng NumPy thuần.

## Tóm tắt

- **BERT** sử dụng **Attention hai chiều** (chỉ che `[PAD]`) và tiền huấn luyện bằng **MLM** theo quy tắc thay thế 80/10/10 trên 15% token, rất mạnh cho các tác vụ hiểu ngữ cảnh, phân loại và tìm kiếm ngữ nghĩa.
- **GPT** sử dụng **Causal Mask** (che các vị trí tương lai $j > i$) để huấn luyện song song mục tiêu **CLM**, tối ưu trực tiếp tích xác suất chuỗi và chỉ số Perplexity $\exp(L_{\text{CLM}})$, là nền tảng cho sinh văn bản tự hồi quy.
- **Mean Pooling** trên các token hợp lệ của BERT kết hợp chuẩn hóa L2 cho phép đo độ tương đồng ngữ nghĩa qua Cosine Similarity, đồng thời mở đường cho kỹ thuật Fine-tuning và PEFT/LoRA ở bài `nlp-11`.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), các chương về *Transformers*, *Large Language Models* và *Masked Language Models* tại https://web.stanford.edu/~jurafsky/slp3/.
- Khóa học *Hugging Face NLP Course* (nguồn `hf-nlp`), Chương 1 và Chương 2 (*Transformer Models*) tại https://huggingface.co/learn/nlp-course/.
