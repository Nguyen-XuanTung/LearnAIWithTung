---
id: nlp-11
slug: finetuning-embedding-retrieval
course: natural-language-processing
order: 11
title: "Fine-tuning và tìm kiếm ngữ nghĩa"
englishTitle: Fine-tuning and Embedding Applications
difficulty: advanced
estimatedMinutes: 30
prerequisites: [nlp-10, ml-17]
tags: [fine-tuning, semantic-search, peft, retrieval]
sources: [slp3, hf-nlp, pytorch-docs]
playground: null
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ hiểu cách thích ứng mô hình ngôn ngữ tiền huấn luyện cho các tác vụ thực tế và xây dựng hệ thống tìm kiếm ngữ nghĩa bằng vector embedding:

1. Phân biệt được chiến lược thích ứng giữa hai họ kiến trúc từ `nlp-10` (Encoder hai chiều dạng BERT tiền huấn luyện bằng MLM và Decoder tự hồi quy dạng GPT tiền huấn luyện bằng CLM), đồng thời giải thích vì sao cần fine-tuning thay vì dùng nguyên trạng vector chưa tinh chỉnh.
2. Trình bày được cơ chế **Fine-tuning tiết kiệm tham số (PEFT)** thông qua **LoRA (Low-Rank Adaptation)**: đóng băng trọng số gốc $W_0$, học cặp ma trận hạng thấp $A, B$, tính tỷ lệ tiết kiệm tham số và gộp trọng số khi suy luận để giữ độ trễ bằng không.
3. Thiết kế được kiến trúc **Bi-Encoder** cho tìm kiếm ngữ nghĩa: áp dụng **Masked Mean Pooling** loại bỏ `[PAD]`, chuẩn hóa L2, đo độ tương đồng bằng Cosine Similarity, huấn luyện tương phản với hàm mất mát **InfoNCE**, và phân biệt rõ sự đánh đổi giữa Bi-Encoder với Cross-Encoder.
4. Tự cài đặt bằng PyTorch và đánh giá hệ thống truy hồi câu hỏi tiếng Việt qua **Recall@k**, **MRR** cùng việc chọn ngưỡng tương đồng $\gamma$ dựa trên đánh đổi Precision và Recall từ bài `ml-17`.

## Kiến thức cần biết

Bài học này nối tiếp trực tiếp hai nền tảng quan trọng:

- Từ `nlp-10` (Mô hình ngôn ngữ Transformer: BERT và GPT): sự khác biệt giữa **Transformer Encoder** hai chiều dùng mục tiêu **Masked Language Modeling (MLM)** để trích xuất biểu diễn ngữ cảnh cho từng token, và **Transformer Decoder** một chiều dùng **Causal Language Modeling (CLM)** để dự đoán token kế tiếp.
- Từ `ml-17` (Đánh giá mô hình và chọn ngưỡng): cách dùng Precision, Recall, $F_1$ và việc dịch chuyển ngưỡng quyết định để cân bằng giữa tỷ lệ phát hiện đúng và tỷ lệ báo động giả.

## Bài toán cần giải quyết

Sau giai đoạn tiền huấn luyện tự giám sát, một mô hình ngôn ngữ lớn đã tích lũy tri thức ngữ pháp và ngữ nghĩa phong phú, nhưng vẫn gặp hai rào cản lớn khi triển khai vào bài toán thực tế của doanh nghiệp hoặc trường học:

Thứ nhất là **bài toán thích ứng mô hình với ngân sách hạn chế**. Một mô hình Transformer có hàng trăm triệu đến hàng tỷ tham số. Nếu thực hiện **Full Fine-tuning** (cập nhật toàn bộ tham số cho mỗi tác vụ hạ nguồn), ta vừa tốn bộ nhớ lưu trữ gradient và trạng thái bộ tối ưu AdamW, vừa phải lưu riêng một bản sao trọng số khổng lồ cho từng ứng dụng, đồng thời dễ làm xói mòn tri thức nền tảng khi tập dữ liệu gán nhãn nội bộ chỉ có vài trăm đến vài nghìn mẫu.

Thứ hai là **bài toán tìm kiếm đồng nghĩa ngoài từ khóa**. Các hệ thống tìm kiếm từ khóa cổ điển như TF-IDF ở bài `nlp-02` chấm điểm dựa trên sự trùng lặp chính xác của từng token. Khi sinh viên đặt câu hỏi `"vắng mặt nhiều tiết trên lớp có bị cấm kiểm_tra hết môn"`, còn văn bản quy chế ghi `"quy_định dự thi cuối kỳ bắt_buộc tham_gia tối_thiểu tám_mươi phần_trăm buổi học"`, hai câu gần như không trùng từ khóa cốt lõi (`vắng mặt` khác `tham_gia`, `kiểm_tra hết môn` khác `dự thi cuối kỳ`). Nếu dùng nguyên vector trung bình từ một Encoder chỉ mới tiền huấn luyện MLM mà chưa tinh chỉnh đối sánh câu, không gian biểu diễn cũng chưa được căn chỉnh theo độ tương đồng ngữ nghĩa ở cấp độ cả câu. Chúng ta cần một cơ chế vừa tinh chỉnh gọn nhẹ vừa định hình lại không gian embedding câu để truy hồi chính xác theo ý nghĩa.

## Ý tưởng cốt lõi

### Từ Pretraining (BERT/GPT) đến Fine-tuning tác vụ hạ nguồn

Khi chuyển từ tiền huấn luyện sang tác vụ cụ thể, hướng tiếp cận phụ thuộc vào kiến trúc xương sống:

- Với **Encoder hai chiều (dạng BERT, học qua MLM)**: mỗi token nhìn thấy đồng thời ngữ cảnh bên trái và bên phải. Để phân loại câu hoặc tạo vector câu, ta gắn thêm đầu phân loại tuyến tính lên trên vector `[CLS]` hoặc lấy trung bình các vector đầu ra ở lớp cuối.
- Với **Decoder tự hồi quy (dạng GPT, học qua CLM)**: mỗi token chỉ nhìn thấy các token đứng trước nó qua mặt nạ nhân quả. Khi tinh chỉnh cho sinh văn bản theo chỉ dẫn, mô hình giữ nguyên đầu dự đoán từ vựng và tính mất mát trên phần câu trả lời; còn nếu dùng làm embedding, vector thường lấy ở token cuối cùng vì token này đã gom thông tin từ toàn bộ tiền tố.

### Parameter-Efficient Fine-Tuning (PEFT) và LoRA

Thay vì cập nhật toàn bộ ma trận trọng số tiền huấn luyện $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, phương pháp **LoRA (Low-Rank Adaptation)** dựa trên quan sát rằng sự thay đổi trọng số $\Delta W$ cần thiết để thích ứng sang một tác vụ mới thường nằm trong một không gian con có hạng nội tại thấp.

Do đó, LoRA giữ nguyên và **đóng băng hoàn toàn** $W_0$, rồi gắn song song một nhánh phụ gồm hai ma trận kích thước nhỏ $A \in \mathbb{R}^{r \times d_{\text{in}}}$ và $B \in \mathbb{R}^{d_{\text{out}} \times r}$ với hạng $r \ll \min(d_{\text{in}}, d_{\text{out}})$. Ma trận $A$ được khởi tạo ngẫu nhiên theo phân phối chuẩn quanh `0`, còn $B$ được khởi tạo **bằng `0` toàn phần**. Nhờ vậy, tại thời điểm bắt đầu huấn luyện, tích $B A = 0$, đảm bảo mô hình giữ nguyên hành vi tiền huấn luyện ở bước đầu tiên trước khi học dần phần điều chỉnh theo dữ liệu mới. Khi triển khai suy luận, ta có thể cộng gộp $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ trực tiếp vào trọng số gốc nên **không làm tăng thêm bất kỳ độ trễ suy luận nào**.

![Sơ đồ Fine-tuning với LoRA và Tìm kiếm ngữ nghĩa Bi-Encoder](/diagrams/nlp-11.svg)

### Tìm kiếm ngữ nghĩa: Bi-Encoder, Masked Pooling và InfoNCE

Trong bài toán truy hồi văn bản, có hai thiết kế kiến trúc phổ biến trên nền Encoder:

1. **Bi-Encoder (Mã hóa độc lập)**: Truy vấn $q$ và từng tài liệu $d_j$ đi qua cùng một bộ Encoder (chia sẻ trọng số) một cách tách biệt để sinh ra vector câu chuẩn hóa $\hat{u} \in \mathbb{R}^d$ và $\hat{v}_j \in \mathbb{R}^d$. Nhờ tách rời hai nhánh, toàn bộ kho tài liệu có thể được mã hóa **trước ngoại tuyến** thành chỉ mục vector. Khi người dùng tìm kiếm, hệ thống chỉ chạy Encoder đúng một lần cho truy vấn $q$ rồi tính tích vô hướng $\hat{u}^\top \hat{v}_j$ với hàng triệu tài liệu trong tích tắc.
2. **Cross-Encoder (Mã hóa ghép cặp)**: Ghép chuỗi `[CLS] q [SEP] d_j [SEP]` làm một đầu vào duy nhất qua Encoder. Cơ chế Self-Attention cho phép từng từ của truy vấn tương tác chéo trực tiếp với từng từ của tài liệu nên độ chính xác xếp hạng rất cao, nhưng phải chạy lại toàn bộ mạng Transformer cho mỗi cặp $(q, d_j)$ nên không thể lập chỉ mục trước. Trong thực tế, hệ thống lớn thường dùng Bi-Encoder để lọc nhanh top-$K$ ứng viên rồi dùng Cross-Encoder xếp hạng lại.

Để tạo vector đại diện chất lượng cho Bi-Encoder, ta dùng **Masked Mean Pooling** thay cho trung bình cộng thông thường trên toàn tensor `(N, T, d)`: mặt nạ chú ý loại bỏ hoàn toàn các vị trí đệm `[PAD]` để độ dài câu ngắn không bị pha loãng bởi vector padding. Sau đó, ta huấn luyện không gian embedding bằng học tương phản (**InfoNCE / Multiple Negatives Ranking Loss**): với mỗi mini-batch gồm $B$ cặp đúng $(q_i, d_i^+)$, mô hình kéo $\hat{u}_i$ lại gần $\hat{v}_i^+$ và đẩy $\hat{u}_i$ ra xa mọi tài liệu còn lại $\hat{v}_j^+$ ($j \neq i$) trong cùng batch đóng vai trò mẫu âm.

## Công thức toán học

### 1. Biểu diễn và gộp trọng số của LoRA

Với một lớp tuyến tính viết theo quy ước vector cột $x \in \mathbb{R}^{d_{\text{in}}}$ và ma trận trọng số đóng băng $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, đầu ra của lớp LoRA có hạng $r \ge 1$ và hằng số tỉ lệ $\alpha > 0$ là:

$$
h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x
$$

Trong PyTorch sử dụng quy ước batch theo hàng với $X \in \mathbb{R}^{N \times d_{\text{in}}}$, biểu thức tương ứng khi bỏ qua bias là:

$$
H = X W_0^\top + \frac{\alpha}{r} \left(X A^\top\right) B^\top
$$

Khi kết thúc huấn luyện và chuyển sang suy luận, ta gộp nhánh LoRA vào trọng số gốc:

$$
W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}
$$

Trong đó:
- $A \in \mathbb{R}^{r \times d_{\text{in}}}$ và $B \in \mathbb{R}^{d_{\text{out}} \times r}$ là hai ma trận tham số học được, với tổng số tham số cập nhật là $r(d_{\text{in}} + d_{\text{out}})$ thay vì $d_{\text{in}} d_{\text{out}}$.
- Hệ số $\frac{\alpha}{r}$ giữ ổn định biên độ tín hiệu của nhánh LoRA khi thay đổi hạng $r$ mà không cần chỉnh lại toàn bộ tốc độ học.
- Giả định cốt lõi của LoRA là phép thích ứng tác vụ mới có bậc tự do hiệu dụng thấp hơn nhiều so với kích thước đầy đủ của mô hình nền tảng.

### 2. Masked Mean Pooling và Cosine Similarity

Cho tensor đầu ra của Encoder $H \in \mathbb{R}^{N \times T \times d}$ và mặt nạ nhị phân $M \in \{0, 1\}^{N \times T}$ (nhận giá trị $1$ tại token thật và $0$ tại `[PAD]`). Vector câu $s_n \in \mathbb{R}^d$ của mẫu thứ $n$ được tính bằng:

$$
s_n = \frac{\sum_{t=1}^{T} M_{n, t}\, H_{n, t, :}}{\max\!\left(\sum_{t=1}^{T} M_{n, t},\, \varepsilon\right)}
$$

Sau khi chuẩn hóa L2 thành vector đơn vị $\hat{u} = \frac{s_q}{\max(\lVert s_q \rVert_2, \varepsilon')}$ và $\hat{v}_j = \frac{s_{d_j}}{\max(\lVert s_{d_j} \rVert_2, \varepsilon')}$ (với $\varepsilon' = 10^{-12}$), độ tương đồng Cosine giữa truy vấn $q$ và tài liệu $d_j$ chính bằng tích vô hướng:

$$
\operatorname{sim}(q, d_j) = \frac{s_q^\top s_{d_j}}{\|s_q\|_2 \, \|s_{d_j}\|_2} = \hat{u}^\top \hat{v}_j \in [-1, 1]
$$

Trong đó $\varepsilon = 10^{-9}$ tránh chia cho `0` trong trường hợp chuỗi rỗng bất thường. Giả định ở bước này là mọi token thật đều đóng góp thông tin có ích vào ngữ nghĩa chung của câu khi được trộn ngữ cảnh qua các tầng Self-Attention trước đó.

### 3. Hàm mất mát InfoNCE và các chỉ số đánh giá truy hồi

Xét một mini-batch gồm $B$ cặp truy vấn và tài liệu tương ứng $(q_i, d_i^+)$ đã chuẩn hóa đơn vị thành $(\hat{u}_i, \hat{v}_i^+)$, với giả định các tài liệu trong batch đều khác biệt ngữ nghĩa với nhau. Gọi $\tau > 0$ là siêu tham số nhiệt độ (temperature), hàm mất mát InfoNCE có dạng:

$$
\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp\!\left(\hat{u}_i^\top \hat{v}_i^+ / \tau\right)}{\sum_{j=1}^{B} \exp\!\left(\hat{u}_i^\top \hat{v}_j^+ / \tau\right)}
$$

Nhiệt độ $\tau$ nhỏ (chẳng hạn `0.1` đến `0.2`) phóng đại chênh lệch logits, buộc mô hình phân tách sắc nét cặp đúng khỏi các mẫu âm khó trong batch.

Để đánh giá chất lượng hệ thống truy hồi trên tập $Q$ truy vấn kiểm thử, gọi $\operatorname{rank}_i \in \{1, \dots, M\}$ là thứ hạng của tài liệu đúng khi xếp giảm dần theo $\operatorname{sim}(q_i, d_j)$:

$$
\operatorname{Recall@}k = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \mathbb{I}(\operatorname{rank}_i \le k), \qquad \operatorname{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\operatorname{rank}_i}
$$

Trong đó $\mathbb{I}(\cdot)$ bằng `1` nếu điều kiện đúng và `0` nếu sai. Ngoài ra, khi cần từ chối các truy vấn ngoài phạm vi kiến thức, hệ thống chỉ chấp nhận kết quả top-1 nếu $\max_j \operatorname{sim}(q, d_j) \ge \gamma$, trong đó ngưỡng $\gamma$ được chọn theo cân bằng Precision và Recall như bài `ml-17`.

### Quy ước kích thước tensor

| Thành phần | Kích thước tensor | Kiểu dữ liệu và ý nghĩa |
| --- | --- | --- |
| `input_ids`, `attention_mask` | `(N, T)` | `int64`, chỉ số token và mặt nạ `1` cho token thật, `0` cho `[PAD]` |
| `token_embeddings` | `(N, T, d)` | `float32`, biểu diễn ngữ cảnh đầu ra từ tầng cuối Encoder |
| `sentence_embed` ($\hat{u}$ hoặc $\hat{v}$) | `(N, d)` | `float32`, vector câu sau Masked Mean Pooling và chuẩn hóa L2 |
| `sim_matrix` | `(B, B)` hoặc `(Q, M)` | `float32`, ma trận Cosine Similarity $\hat{U}\hat{V}^\top$ |
| `lora_A`, `lora_B` | `(r, d_in)`, `(d_out, r)` | `float32`, hai ma trận hạng thấp của lớp `LoRALinear` |

## Ví dụ tính bằng tay

### Phần A: Lan truyền xuôi và gộp trọng số LoRA

Xét một lớp tuyến tính không bias có $d_{\text{in}} = 4$, $d_{\text{out}} = 4$, ma trận gốc đóng băng là ma trận đơn vị $W_0 = I_4$. Áp dụng LoRA với hạng $r = 1$ và $\alpha = 2$, suy ra hệ số tỉ lệ $\frac{\alpha}{r} = \frac{2}{1} = 2$.

Sau một bước cập nhật, giả sử hai ma trận LoRA nhận giá trị:

$$
A = \begin{bmatrix} 1.0 & 0.0 & -1.0 & 0.5 \end{bmatrix} \in \mathbb{R}^{1 \times 4}, \qquad B = \begin{bmatrix} 0.5 \\ -0.5 \\ 0.0 \\ 1.0 \end{bmatrix} \in \mathbb{R}^{4 \times 1}
$$

Cho đầu vào dạng vector cột $x = [2.0,\, 1.0,\, 0.0,\, 2.0]^\top$:

1. Nhánh gốc đóng băng: $W_0 x = [2.0,\, 1.0,\, 0.0,\, 2.0]^\top$.
2. Nhánh LoRA tính từ phải sang trái để giữ chi phí thấp:
   - $A x = 1.0(2.0) + 0.0(1.0) + (-1.0)(0.0) + 0.5(2.0) = 3.0$.
   - $B(Ax) = [1.5,\, -1.5,\, 0.0,\, 3.0]^\top$.
   - Nhân hệ số tỉ lệ $\frac{\alpha}{r} = 2$: $\Delta h = [3.0,\, -3.0,\, 0.0,\, 6.0]^\top$.
3. Cộng hai nhánh: $h = W_0 x + \Delta h = [5.0,\, -2.0,\, 0.0,\, 8.0]^\top$.
4. Gộp trọng số để suy luận: $W_{\text{merged}} = I_4 + 2 B A$, trong đó:

$$
2 B A = \begin{bmatrix} 1.0 \\ -1.0 \\ 0.0 \\ 2.0 \end{bmatrix} \begin{bmatrix} 1.0 & 0.0 & -1.0 & 0.5 \end{bmatrix} = \begin{bmatrix} 1.0 & 0.0 & -1.0 & 0.5 \\ -1.0 & 0.0 & 1.0 & -0.5 \\ 0.0 & 0.0 & 0.0 & 0.0 \\ 2.0 & 0.0 & -2.0 & 1.0 \end{bmatrix}
$$

Khi lấy $W_{\text{merged}} x$, kết quả thu được vẫn là $[5.0,\, -2.0,\, 0.0,\, 8.0]^\top$ với sai số tuyệt đối bằng `0.0`. Về số lượng tham số, một lớp vuông chuẩn kích thước $d = 768$ có $768 \times 768 = 589{,}824$ tham số; khi dùng LoRA với $r = 8$, số tham số học được chỉ còn $8 \times (768 + 768) = 12{,}288$, tương đương `2.08%`.

### Phần B: Masked Mean Pooling và hàm mất mát InfoNCE

**1. Masked Mean Pooling:** Giả sử đầu ra Encoder cho một câu độ dài $T = 4$ (gồm 2 token thật và 2 token `[PAD]`) có các vector $2$ chiều lần lượt là $h_1 = [1.0,\, 0.0]$, $h_2 = [1.0,\, 2.0]$, $h_{\text{pad}, 1} = [2.0,\, -2.0]$ và $h_{\text{pad}, 2} = [2.0,\, -2.0]$, với mặt nạ $M = [1, 1, 0, 0]$.

- Nếu tính trung bình không mặt nạ trên cả 4 vị trí, vector thu được bị sai lệch thành $[1.5,\, -0.5]$.
- Khi áp dụng Masked Mean Pooling, ta chỉ cộng hai token có mặt nạ bằng `1` rồi chia cho $\sum M_t = 2$:

$$
s = \frac{[1.0,\, 0.0] + [1.0,\, 2.0]}{2} = [1.0,\, 1.0]
$$

**2. Hàm mất mát InfoNCE ($B = 2, \tau = 0.5$):** Giả sử hai cặp truy vấn và tài liệu sau khi chuẩn hóa L2 là $\hat{u}_1 = [1.0,\, 0.0]$, $\hat{u}_2 = [0.0,\, 1.0]$ và $\hat{v}_1^+ = [0.8,\, 0.6]$, $\hat{v}_2^+ = [0.0,\, 1.0]$.

Ma trận Cosine Similarity $S = \hat{U}\hat{V}^\top$:
- Hàng 1 (truy vấn 1): $S_{1,1} = 0.8$, $S_{1,2} = 0.0$. Chia cho $\tau = 0.5$ được logits $[1.6,\, 0.0]$.
- Hàng 2 (truy vấn 2): $S_{2,1} = 0.6$, $S_{2,2} = 1.0$. Chia cho $\tau = 0.5$ được logits $[1.2,\, 2.0]$.

Tính Cross-Entropy cho từng hàng theo nhãn đúng là vị trí đường chéo:

$$
\ell_1 = -\log \frac{e^{1.6}}{e^{1.6} + e^{0.0}} = \log(1 + e^{-1.6}) \approx 0.1839, \qquad \ell_2 = -\log \frac{e^{2.0}}{e^{1.2} + e^{2.0}} = \log(1 + e^{-0.8}) \approx 0.3711
$$

Trung bình trên $B = 2$ cặp trong batch cho mất mát InfoNCE là:

$$
\mathcal{L}_{\text{InfoNCE}} = \frac{0.1839 + 0.3711}{2} = 0.2775
$$

## Các bước hoạt động

Quy trình hoàn chỉnh để fine-tune một Encoder bằng LoRA và triển khai tìm kiếm ngữ nghĩa gồm 5 bước:

1. **Chuẩn bị mô hình nền tảng và gắn tầng LoRA**: Tải trọng số Encoder đã tiền huấn luyện (như MLM ở bài `nlp-10`), đóng băng toàn bộ trọng số gốc và thay thế các phép chiếu tuyến tính trong Self-Attention và FFN bằng `LoRALinear` có hạng $r$ và hệ số $\alpha$.
2. **Đóng gói batch tương phản sạch mẫu âm giả**: Tạo các cặp $(q_i, d_i^+)$ cùng `attention_mask`. Đảm bảo trong cùng một mini-batch không có hai truy vấn trỏ về cùng một tài liệu đích, tránh việc mẫu đúng bị đối xử nhầm như mẫu âm trong mẫu số InfoNCE.
3. **Trích xuất vector câu và tối ưu hóa InfoNCE**: Cho $q_i$ và $d_i^+$ đi qua cùng Encoder, áp dụng `masked_mean_pool` theo `attention_mask`, chuẩn hóa L2 và cập nhật riêng các ma trận $A, B$ bằng AdamW theo hàm mất mát `infonce_loss`.
4. **Gộp trọng số và lập chỉ mục ngoại tuyến**: Gọi `merge_weights()` để cộng $\frac{\alpha}{r} B A$ vào $W_0$ (đưa độ trễ suy luận về đúng bằng mô hình gốc), mã hóa toàn bộ kho tài liệu $\{d_j\}$ một lần duy nhất thành ma trận chỉ mục đơn vị $\hat{V} \in \mathbb{R}^{M \times d}$.
5. **Truy vấn, đánh giá và hiệu chỉnh ngưỡng**: Với mỗi câu hỏi mới, mã hóa thành $\hat{u}$, tính tích vô hướng $\hat{u}^\top \hat{V}^\top$, đo chất lượng xếp hạng qua Recall@k và MRR, đồng thời chọn ngưỡng $\gamma$ để lọc truy vấn ngoài phạm vi theo mục tiêu Precision và Recall của bài toán.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-11.py` cài đặt đầy đủ ba mô-đun bằng PyTorch và chạy hoàn toàn trên CPU với `SEED = 42`:

- **Đoạn `lora_linear_layer`**: Cài đặt lớp `LoRALinear` với cơ chế đóng băng `base`, khởi tạo $A \sim \mathcal{N}(0, 0.02^2)$, $B = 0$ và hai phương thức `merge_weights()` / `unmerge_weights()`. Hàm `verify_lora_hand_example()` xác nhận tại bước `0` sai khác so với lớp gốc là `0.000000`, đầu ra ví dụ tính tay là `[5.0, -2.0, 0.0, 8.0]`, sai số tuyệt đối khi gộp trọng số là `0.00000000`, và tỷ lệ tham số ở kích thước `d=768, r=8` giảm xuống còn `12,288 / 589,824` (`2.08%`).
- **Đoạn `masked_pooling_and_infonce`**: Cài đặt `masked_mean_pool`, `infonce_loss` và `compute_retrieval_metrics`. Hàm kiểm chứng trả về đúng `[1.0, 1.0]` (so với kết quả sai `[1.5, -0.5]` khi quên mặt nạ) và giá trị mất mát InfoNCE là `0.2775`.
- **Đoạn `bi_encoder_and_mlm`, `finetune_full_vs_lora` và `retrieval_and_oos_eval`**: Xây dựng bộ hỏi đáp học vụ tiếng Việt gồm `12` tài liệu chuẩn, `36` cặp huấn luyện, `12` truy vấn validation kèm `4` câu ngoài phạm vi để hiệu chỉnh ngưỡng $\gamma$, và `24` truy vấn kiểm thử đồng nghĩa ít trùng từ khóa kèm `6` câu hỏi ngoài phạm vi kiểm thử (`vocab = 340` xây dựng hoàn toàn từ tập tài liệu, ngữ liệu không nhãn và truy vấn huấn luyện, không rò rỉ dữ liệu validation hay kiểm thử). Sau giai đoạn tiền huấn luyện MLM rút gọn trên ngữ liệu không nhãn (dùng 100% `[MASK]` trên 25% token thật), kết quả đo trên `24` truy vấn kiểm thử đồng nghĩa như sau:

| Phương pháp | Recall@1 | Recall@3 | MRR | Tham số cập nhật |
| --- | --- | --- | --- | --- |
| `TF-IDF Lexical` | `0.3750` | `0.5417` | `0.5213` | Không có (chỉ đếm trọng số từ khóa) |
| `Pretrained Frozen` | `0.3333` | `0.5833` | `0.5098` | `0` (chỉ mới tiền huấn luyện MLM) |
| `Full Fine-tuning` | `0.7917` | `0.8750` | `0.8514` | `36,528 / 36,528` (`100.0%`) |
| `LoRA Fine-tuning` | `0.7083` | `0.8333` | `0.7946` | `4,032 / 36,528` (`11.0%`) |

Hai kết luận thực nghiệm rút ra rất rõ từ bảng số liệu trên: thứ nhất, một Encoder tiền huấn luyện MLM nếu đem đi tính trung bình vector trực tiếp (`Pretrained Frozen`) vẫn đạt `Recall@1 = 0.3333` kém hơn cả `TF-IDF` (`0.3750`) vì không gian vector chưa được căn chỉnh cho phép so sánh cấp câu; thứ hai, sau khi fine-tuning bằng InfoNCE, **LoRA** chỉ cập nhật `11.0%` tổng số tham số nhưng cải thiện vượt bậc lên `Recall@1 = 0.7083` và `MRR = 0.7946`, tiệm cận gần với `Full Fine-tuning` (`0.7917`). Với câu hỏi đồng nghĩa `"trễ ngày đóng tiền học có bị khóa lớp không"`, `TF-IDF` xếp nhầm tài liệu quy định dự thi cuối kỳ lên đầu vì trùng chữ `học` (`sim=0.1855`), trong khi `LoRA Bi-Encoder` truy hồi chính xác tài liệu về thời hạn nộp học phí ở hạng 1 với độ tương đồng `0.5082`. Cuối cùng, khi quét đầy đủ 4 ngưỡng trên tập Validation để chọn $\gamma$ (tránh tinh chỉnh trực tiếp trên tập kiểm thử), việc tăng $\gamma$ qua các mức `0.35`, `0.50`, `0.65` và `0.80` giúp Precision trên Validation lần lượt đạt `0.7500`, `0.8333`, `1.0000` và `1.0000`, trong khi Recall giảm tương ứng từ `1.0000` xuống `0.8333`, `0.6667` và `0.4167`. Chọn $\gamma^* = 0.35$ theo F1 cao nhất trên Validation (`0.8571`) và đánh giá một lần trên tập kiểm thử + ngoài phạm vi cho `P = 0.7931`, `R = 0.9583`, `F1 = 0.8679` (`FP = 6`, minh họa rằng cần bổ sung mẫu âm ngoài phạm vi lúc huấn luyện nếu muốn chặn OOS triệt để).

## Khi nào nên sử dụng?

| Phương pháp | Trường hợp phù hợp | Ưu điểm và giới hạn cần lưu ý |
| --- | --- | --- |
| `TF-IDF / BM25` (`nlp-02`) | Tìm kiếm mã lỗi, tên sản phẩm, mã sinh viên hoặc từ khóa kỹ thuật chính xác | Nhanh, không cần huấn luyện, bắt từ khóa hiếm tốt nhưng bỏ sót các cặp đồng nghĩa khác chữ |
| `Full Fine-tuning` | Có đủ dữ liệu gán nhãn chất lượng cao và ngân sách GPU lớn, muốn đổi sâu biểu diễn miền chuyên biệt | Khai thác tối đa dung lượng mô hình nhưng tốn bộ nhớ lưu trữ từng phiên bản và dễ quá khớp nếu dữ liệu ít |
| `PEFT / LoRA` | Dữ liệu tác vụ vừa và nhỏ, cần phục vụ nhiều tác vụ bằng cách nạp các adapter gọn nhẹ lên một mô hình nền chung | Giảm mạnh số tham số huấn luyện và bộ nhớ tối ưu, gộp được về `0` độ trễ tăng thêm; cần chọn hạng $r$ và tốc độ học phù hợp |
| `Bi-Encoder` vs `Cross-Encoder` | `Bi-Encoder` cho tầng truy hồi đầu tiên trên kho tài liệu lớn; `Cross-Encoder` để xếp hạng lại top ứng viên | `Bi-Encoder` lập chỉ mục trước cực nhanh; `Cross-Encoder` tương tác token chéo chính xác hơn nhưng chậm theo tuyến tính số ứng viên |

## Lỗi thường gặp

- **Dùng trực tiếp vector `[CLS]` hoặc trung bình thô của mô hình chưa fine-tune cho tìm kiếm**: Như thực nghiệm ở trên chứng minh (`Pretrained Frozen` chỉ đạt `R@1 = 0.3333`), mục tiêu MLM tối ưu dự đoán token bị che chứ không tối ưu khoảng cách Cosine giữa hai câu. Cần fine-tuning tương phản (InfoNCE) hoặc dùng các mô hình đã được huấn luyện chuyên biệt cho biểu diễn câu.
- **Quên loại bỏ `[PAD]` khi tính Mean Pooling**: Cộng cả vector tại các vị trí `[PAD]` khiến độ dài chuỗi làm méo hướng và độ lớn của vector câu, làm sai lệch xếp hạng giữa câu ngắn và câu dài.
- **Chứa mẫu âm giả (false negatives) trong cùng mini-batch InfoNCE**: Nếu trong cùng một batch có hai truy vấn khác nhau nhưng cùng trỏ về một tài liệu đích, hàm InfoNCE sẽ vô tình đẩy truy vấn thứ nhất ra xa chính tài liệu đúng của nó. Cần lọc trùng `doc_id` khi dựng batch hoặc bỏ qua cặp trùng trong mẫu số.
- **Kỳ vọng InfoNCE tự động đẩy mọi câu hỏi ngoài phạm vi về độ tương đồng `0`**: Trong thực nghiệm ở trên, dù `LoRA Bi-Encoder` phân tách tốt các tài liệu trong kho (`R@1 = 0.7083`), độ tương đồng cực đại trung bình của nhóm ngoài phạm vi (`0.6203`) vẫn gần như trùng khít nhóm trong phạm vi (`0.6199`), khiến việc chọn ngưỡng $\gamma$ gặp đánh đổi gắt. Lý do là InfoNCE chuẩn chỉ học tương phản giữa các cặp trong miền dữ liệu, không có mẫu âm ngoài miền. Trong thực tế, cần bổ sung mẫu âm cứng hoặc mẫu ngoài phạm vi vào tập huấn luyện và hiệu chỉnh ngưỡng cẩn thận trên tập validation.
- **Quên chuẩn hóa L2 hoặc quên gộp trọng số LoRA trước khi triển khai**: Không chuẩn hóa L2 khiến tích vô hướng bị chi phối bởi chuẩn vector thay vì góc ngữ nghĩa; còn quên gọi `merge_weights()` làm phát sinh thêm phép nhân ma trận ở mọi tầng Attention khi chạy suy luận thật.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm kiểm tra công thức tham số và khởi tạo LoRA, phép tính Masked Mean Pooling, sự khác biệt kiến trúc Bi-Encoder với Cross-Encoder, tác động của việc dịch chuyển ngưỡng cosine $\gamma$, và hoàn thiện bài tập lập trình `nlp-11-ex1` cài đặt `lora_forward_and_merge`, `masked_mean_pool` và `retrieve_topk_cosine`.

## Tóm tắt

- **Fine-tuning** giúp thích ứng mô hình ngôn ngữ tiền huấn luyện (như BERT/MLM hoặc GPT/CLM ở bài `nlp-10`) sang tác vụ phân loại hoặc truy hồi ngữ nghĩa chuyên biệt.
- **LoRA** đóng băng ma trận gốc $W_0$ và chỉ học phần bù hạng thấp $\frac{\alpha}{r} B A$ (khởi tạo $B = 0$), giúp giảm mạnh số tham số cần cập nhật mà vẫn gộp lại được vào $W_0$ khi suy luận để giữ độ trễ không đổi.
- Hệ thống tìm kiếm ngữ nghĩa dùng **Bi-Encoder** kết hợp **Masked Mean Pooling**, chuẩn hóa L2 và **InfoNCE** cho phép tính trước chỉ mục tài liệu và truy hồi đồng nghĩa vượt trội so với đối khớp từ khóa TF-IDF.
- Đánh giá truy hồi sử dụng **Recall@k** và **MRR**, đồng thời kết hợp chọn ngưỡng cosine $\gamma$ dựa trên cân bằng Precision và Recall từ bài `ml-17` để kiểm soát các câu truy vấn ngoài phạm vi.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương về *Masked Language Models*, *Fine-Tuning* và *Information Retrieval / Dense Retrieval* tại https://web.stanford.edu/~jurafsky/slp3/.
- Khóa học *Hugging Face NLP Course* (nguồn `hf-nlp`), Chương *Fine-tuning a pretrained model* và *Semantic search with embeddings* tại https://huggingface.co/learn/nlp-course/.
- Tài liệu chính thức *PyTorch Documentation* (nguồn `pytorch-docs`), hướng dẫn `nn.Module`, `F.cross_entropy` và `F.normalize` tại https://docs.pytorch.org/tutorials/.
