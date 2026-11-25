---
id: nlp-06
slug: sequence-labeling
course: natural-language-processing
order: 6
title: "Gán nhãn chuỗi: POS Tagging và NER"
englishTitle: Sequence Labeling
difficulty: intermediate
estimatedMinutes: 25
prerequisites: [nlp-01, dl-16]
tags: [pos, ner, bio-tagging]
sources: [slp3]
playground: null
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững cách mô hình hóa, huấn luyện và đánh giá các bài toán gán nhãn chuỗi trong xử lý ngôn ngữ tự nhiên:

1. Phân biệt được bài toán gán nhãn chuỗi (Sequence Labeling, ánh xạ $1$-đối-$1$ theo từng bước thời gian) với bài toán phân loại cả câu, đồng thời hiểu rõ hai tác vụ kinh điển là gán nhãn từ loại (POS Tagging) và nhận diện thực thể có tên (NER).
2. Áp dụng thành thạo lược đồ gán nhãn **BIO** để mã hóa ranh giới và loại thực thể nhiều âm tiết thành bài toán phân loại theo từng token.
3. Xây dựng và huấn luyện được mô hình RNN hai chiều (BiRNN) bằng PyTorch cho dữ liệu chuỗi có độ dài thay đổi với padding và mặt nạ mất mát `ignore_index=-100`.
4. Giải mã được các đoạn thực thể từ chuỗi nhãn BIO và tính chính xác chỉ số **Span-level Precision, Recall, F1**, hiểu rõ vì sao độ chính xác từng token dễ gây ngộ nhận trong NER.

## Kiến thức cần biết

Bài học này kết nối trực tiếp hai nền tảng từ `nlp-01` (Biểu diễn và tiền xử lý văn bản tiếng Việt) và `dl-16` (Mạng hồi quy RNN và BPTT):

- Cách tách từ tiếng Việt và giữ nguyên từ ghép có dấu gạch dưới như `làm_việc`, `sinh_viên`, `Hà_Nội` từ `nlp-01` để ranh giới token phản ánh đúng đơn vị ngữ nghĩa.
- Cơ chế lan truyền xuôi trên chuỗi `(N, T, d_in)` của mạng hồi quy trong `dl-16`: thay vì chỉ lấy trạng thái ẩn cuối `h_last` cho bài toán many-to-one, gán nhãn chuỗi sử dụng toàn bộ đầu ra mọi bước `out` có kích thước `(N, T, d_h)` (hoặc `(N, T, 2 * d_h)` khi dùng hai chiều).

## Bài toán cần giải quyết

Trong các bài toán phân loại văn bản như phân tích cảm xúc, toàn bộ câu văn độ dài $T$ chỉ nhận một nhãn duy nhất ở đầu ra. Tuy nhiên, nhiều tác vụ ngôn ngữ học đòi hỏi mô hình gán **một nhãn riêng cho từng token** trong câu, tạo thành ánh xạ thẳng hàng từ chuỗi đầu vào $(x_1, x_2, \dots, x_T)$ sang chuỗi nhãn $(y_1, y_2, \dots, y_T)$. Hai đại diện tiêu biểu nhất là POS Tagging và NER.

**Gán nhãn từ loại (Part-of-Speech Tagging, viết tắt là POS Tagging)** gán nhãn vai trò ngữ pháp như danh từ (`N`), danh từ riêng (`Np`), động từ (`V`), tính từ (`A`), lượng từ (`M`) hay giới từ (`E`) cho mỗi token. Khó khăn lớn nhất không nằm ở từ vựng mà ở **tính nhập nhằng phụ thuộc ngữ cảnh**. Chẳng hạn, cùng một từ `bàn` nhưng trong câu `"Minh cần bàn gỗ"` nó là danh từ (`N`), còn trong `"Minh cần bàn kế_hoạch"` nó lại là động từ (`V`). Điều đáng chú ý là tại thời điểm đọc tới từ `bàn`, toàn bộ phần tiền tố bên trái `"Minh cần"` hoàn toàn giống nhau ở cả hai câu; manh mối quyết định nằm ở phía bên phải (`gỗ` so với `kế_hoạch`).

**Nhận diện thực thể có tên (Named Entity Recognition, viết tắt là NER)** tìm và phân loại các cụm từ chỉ đối tượng cụ thể trong văn bản như tên người (`PER`), tổ chức (`ORG`) hay địa điểm (`LOC`). Khác với POS Tagging thường gán nhãn từng từ đơn lẻ, một thực thể trong NER thường kéo dài qua **nhiều token liên tiếp**, ví dụ `"Đại_học Bách_khoa Hà_Nội"` gồm 3 token hoặc `"Nam Á Bank"` gồm 3 token. Hơn nữa, cùng một chữ `"Nam"` có thể là tên người (`PER`) trong `"Minh nhắc đến Nam hôm_qua"`, là một phần địa danh (`LOC`) trong `"Nam Bộ"`, hoặc là một phần tên tổ chức (`ORG`) trong `"Nam Á Bank"`. Do đó, mô hình vừa phải nắm bắt ngữ cảnh hai chiều, vừa cần một cơ chế biểu diễn ranh giới thực thể rõ ràng.

## Ý tưởng cốt lõi

### Lược đồ gán nhãn BIO cho thực thể nhiều token

Để biến bài toán tìm đoạn thực thể có độ dài bất kỳ thành bài toán phân loại trên từng token, chuẩn phổ biến nhất trong NLP là **lược đồ BIO** (Beginning, Inside, Outside):

- **`B-TYPE`** (Beginning): đánh dấu token **bắt đầu** của một thực thể thuộc loại `TYPE` (ví dụ `B-PER`, `B-ORG`, `B-LOC`).
- **`I-TYPE`** (Inside): đánh dấu các token **nằm bên trong** (tiếp nối) của cùng thực thể loại `TYPE` đó (`I-PER`, `I-ORG`, `I-LOC`).
- **`O`** (Outside): đánh dấu token không thuộc bất kỳ thực thể nào.

Nhờ phân tách hai tiền tố `B-` và `I-`, lược đồ BIO phân biệt được trường hợp một thực thể dài với hai thực thể cùng loại đứng sát nhau. Ví dụ, nếu một chuỗi chứa `B-PER I-PER` thì đó là một người có tên gồm 2 token như `"Minh An"`, còn `B-PER B-PER` biểu diễn hai người khác nhau đứng cạnh nhau. Khi câu có $K$ loại thực thể, tổng số lớp nhãn BIO mà mô hình cần dự đoán là $2K + 1$ (gồm $K$ nhãn `B-`, $K$ nhãn `I-` và 1 nhãn `O`).

Ngoài ra, lược đồ BIO áp đặt quy tắc chuyển tiếp cấu trúc: một nhãn `I-TYPE` hợp lệ chỉ được phép đứng sau `B-TYPE` hoặc `I-TYPE` của **cùng loại `TYPE`**. Các chuyển tiếp như `O -> I-ORG` hoặc `B-PER -> I-LOC` là chuyển nhãn bất hợp lệ theo ràng buộc BIO.

### Mạng hồi quy hai chiều (BiRNN) và lớp chuyển tiếp CRF

Với một RNN đơn hướng chạy từ trái sang phải như trong bài `dl-16`, trạng thái ẩn tại bước $t$ chỉ tóm tắt tiền tố $x_1, \dots, x_t$. Khi gặp cụm `"Minh nhắc đến Nam ..."`, ở bước $t = 3$ ứng với từ `Nam`, mạng đơn hướng chưa hề nhìn thấy từ `Bộ` hay `Á Bank` ở phía sau nên không thể phân biệt chắc chắn `Nam` là `PER`, `LOC` hay `ORG`.

**Mạng hồi quy hai chiều (Bidirectional RNN, viết tắt là BiRNN)** khắc phục triệt để giới hạn này bằng cách chạy song song hai nhánh độc lập:
1. Nhánh xuôi đọc từ $t = 1$ đến $T$, tạo trạng thái $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$ tóm tắt ngữ cảnh bên trái.
2. Nhánh ngược đọc từ $t = T$ về $1$, tạo trạng thái $\overleftarrow{h}_t \in \mathbb{R}^{d_h}$ tóm tắt ngữ cảnh bên phải.

Tại mỗi vị trí $t$, hai vector được ghép nối thành biểu diễn hai chiều $h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t] \in \mathbb{R}^{2d_h}$ rồi đưa qua lớp tuyến tính để dự đoán nhãn. Lưu ý rằng khi dự đoán độc lập từng bước qua hàm Softmax, mô hình vẫn có thể phát sinh nhãn `I-` bất hợp lệ ở các mẫu khó; trong thực tế, người ta thường đặt thêm một lớp **CRF (Conditional Random Field)** lên trên đầu ra BiRNN/BiLSTM để học ma trận điểm chuyển tiếp giữa hai nhãn liên tiếp $y_{t-1} \to y_t$ và giải mã chuỗi nhãn hợp lệ tối ưu toàn cục bằng thuật toán Viterbi.

![Sơ đồ gán nhãn chuỗi BIO bằng BiRNN và đánh giá mức thực thể Span F1](/diagrams/nlp-06.svg)

### Vì sao phải đánh giá ở mức đoạn thực thể (Span-level Evaluation)?

Trong bài toán NER, phần lớn token trong văn bản tự nhiên mang nhãn `O` (thường chiếm từ 80% đến 90% tổng số token). Nếu đo chất lượng bằng **Token Accuracy** (tỷ lệ đoán đúng nhãn từng token), một mô hình đoán bừa toàn bộ là `O` vẫn dễ dàng đạt độ chính xác 85% dù không tìm được bất kỳ thực thể nào.

Nghiêm trọng hơn, ngay cả khi chỉ xét các token thuộc thực thể, việc khớp một phần vẫn gây ngộ nhận nếu chỉ chấm từng token. Giả sử đáp án đúng là thực thể 3 token `"Nam Á Bank"` (`B-ORG, I-ORG, I-ORG`), nhưng mô hình chỉ đoán đúng 2 token đầu rồi bỏ sót từ cuối (`B-ORG, I-ORG, O`). Xét theo từng token, mô hình đúng tới 2/3, nhưng xét theo giá trị ứng dụng thì tên tổ chức đã bị cắt cụt và sai hoàn toàn. Vì vậy, chuẩn đánh giá bắt buộc cho NER là **Span-level Exact Match (Precision, Recall, F1 ở mức đoạn thực thể)**: một thực thể dự đoán chỉ được tính là đúng (`TP`) khi trùng khớp **đồng thời cả vị trí bắt đầu, vị trí kết thúc và loại thực thể**.

## Công thức toán học

### Mô hình BiRNN và hàm mất mát Masked Cross-Entropy

Xét một câu gồm $T$ token đã chuyển thành chuỗi vector embedding $e_1, e_2, \dots, e_T$ với $e_t \in \mathbb{R}^{d_e}$. Tại mỗi bước $t \in \{1, \dots, T\}$, hai nhánh hồi quy cập nhật trạng thái ẩn như sau (viết theo quy ước vector hàng dùng trong NumPy và PyTorch `batch_first=True`):

$$
\overrightarrow{h}_t = \tanh\!\big(e_t W_{xh}^{(f)} + \overrightarrow{h}_{t-1} W_{hh}^{(f)} + b_h^{(f)}\big), \qquad \overleftarrow{h}_t = \tanh\!\big(e_t W_{xh}^{(b)} + \overleftarrow{h}_{t+1} W_{hh}^{(b)} + b_h^{(b)}\big)
$$

Ghép nối hai chiều và chiếu qua lớp phân loại tuyến tính cho $C$ nhãn:

$$
h_t = [\overrightarrow{h}_t \,;\, \overleftarrow{h}_t] \in \mathbb{R}^{2d_h}, \qquad z_t = h_t W_o + b_o \in \mathbb{R}^{C}
$$

Phân phối xác suất dự đoán tại bước $t$ là:

$$
\hat{p}_{t, c} = P(y_t = c \mid x_{1:T}) = \frac{\exp(z_{t, c})}{\sum_{k=1}^{C} \exp(z_{t, k})}
$$

Khi gộp nhiều câu có độ dài khác nhau vào một mini-batch kích thước $(N, T)$, các câu ngắn hơn được đệm thêm token `[PAD]` ở cuối. Ta dùng mặt nạ $m_{n, t} \in \{0, 1\}$ (bằng $1$ với token thật và $0$ với vị trí `[PAD]`) để tính **Masked Cross-Entropy** trung bình trên các token hợp lệ:

$$
L_{\text{seq}} = -\frac{1}{\sum_{n=1}^{N} \sum_{t=1}^{T} m_{n, t}} \sum_{n=1}^{N} \sum_{t=1}^{T} m_{n, t} \sum_{c=1}^{C} \mathbb{I}(y_{n, t} = c) \log \hat{p}_{n, t, c}
$$

Trong đó:
- $N$ là batch size, $T$ là độ dài lớn nhất trong batch, $d_e$ là số chiều embedding, $d_h$ là kích thước ẩn mỗi chiều của RNN và $C$ là số nhãn đầu ra (với NER BIO gồm $K$ loại thực thể thì $C = 2K + 1$).
- Trạng thái khởi tạo hai biên đặt bằng không: $\overrightarrow{h}_0 = \mathbf{0} \in \mathbb{R}^{d_h}$ và $\overleftarrow{h}_{T+1} = \mathbf{0} \in \mathbb{R}^{d_h}$.
- $W_{xh}^{(f)}, W_{xh}^{(b)} \in \mathbb{R}^{d_e \times d_h}$, $W_{hh}^{(f)}, W_{hh}^{(b)} \in \mathbb{R}^{d_h \times d_h}$, $W_o \in \mathbb{R}^{2d_h \times C}$ là các ma trận trọng số học được, cùng các vector hệ số chặn $b_h^{(f)}, b_h^{(b)} \in \mathbb{R}^{d_h}$ và $b_o \in \mathbb{R}^{C}$.
- $\mathbb{I}(y_{n, t} = c)$ bằng $1$ nếu nhãn thật tại câu $n$, bước $t$ là lớp $c$ và bằng $0$ trong trường hợp ngược lại; giả định mỗi batch có ít nhất một token hợp lệ ($\sum_{n=1}^{N} \sum_{t=1}^{T} m_{n, t} > 0$). Trong PyTorch, việc gán nhãn mục tiêu tại các vị trí `[PAD]` bằng `-100` kết hợp `nn.CrossEntropyLoss(ignore_index=-100)` thực hiện chính xác công thức có mặt nạ $m_{n, t}$ này.
- Giả định của bộ phân loại Softmax độc lập từng bước là các nhãn $y_t$ độc lập có điều kiện với nhau khi đã biết vector biểu diễn ngữ cảnh $h_t$.

### Công thức đánh giá mức đoạn thực thể (Span-level F1)

Sau khi giải mã chuỗi nhãn BIO của từng câu $n$ thành tập các đoạn thực thể dạng bộ bốn $(n, s, e, \text{type})$ với $s \le e$ là chỉ số bắt đầu và kết thúc (bao gồm cả hai đầu), gọi $\mathcal{G}$ là tập toàn bộ thực thể chuẩn (gold) và $\mathcal{P}$ là tập thực thể mô hình dự đoán trên tập đánh giá:

$$
\text{TP} = |\mathcal{P} \cap \mathcal{G}|, \qquad \text{FP} = |\mathcal{P} \setminus \mathcal{G}|, \qquad \text{FN} = |\mathcal{G} \setminus \mathcal{P}|
$$

Từ ba giá trị đếm chính xác ở mức đoạn thực thể, ta tính Precision, Recall và F1 (quy ước bằng $0$ nếu mẫu số bằng $0$):

$$
\text{Precision}_{\text{span}} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall}_{\text{span}} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_{1,\text{span}} = \frac{2 \cdot \text{Precision}_{\text{span}} \cdot \text{Recall}_{\text{span}}}{\text{Precision}_{\text{span}} + \text{Recall}_{\text{span}}}
$$

Lưu ý rằng chỉ một sai lệch nhỏ về ranh giới ($e$ lệch 1 token) hoặc sai loại thực thể ($\text{type}$ bị đổi) sẽ khiến phần tử đó không nằm trong $\mathcal{P} \cap \mathcal{G}$, tức đồng thời tạo ra $1$ $\text{FP}$ và $1$ $\text{FN}$.

### Quy ước kích thước tensor và giả định

| Thành phần | Kích thước tensor (PyTorch `batch_first=True`) | Kiểu dữ liệu và ý nghĩa |
| --- | --- | --- |
| `input_ids` | `(N, T)` | `int64`, chỉ số từ vựng trong $[0, V-1]$, vị trí đệm nhận `pad_id = 0` |
| `embeddings` | `(N, T, d_e)` | `float32`, đầu ra từ `nn.Embedding(V, d_e, padding_idx=0)` |
| `birnn_out` | `(N, T, 2 * d_h)` | `float32`, ghép $[\overrightarrow{h}_t; \overleftarrow{h}_t]$ tại mọi bước thời gian $t$ |
| `logits` | `(N, T, C)` | `float32`, điểm số thô cho $C$ nhãn trước Softmax |
| `targets` | `(N, T)` | `int64`, nhãn lớp trong $[0, C-1]$ với token thật và `-100` tại `[PAD]` |

## Ví dụ tính bằng tay

Xét câu tiếng Việt gồm 7 token (chỉ số $t = 0, 1, \dots, 6$):

`["Minh", "làm_việc", "tại", "FPT", "Software", "ở", "Hà_Nội"]`

Nhãn BIO chuẩn (gold) và dự đoán của một mô hình giả định như sau:

| Vị trí $t$ | Token | Gold BIO | Dự đoán BIO | Khớp từng token? |
| --- | --- | --- | --- | --- |
| 0 | `Minh` | `B-PER` | `B-PER` | Đúng |
| 1 | `làm_việc` | `O` | `O` | Đúng |
| 2 | `tại` | `O` | `O` | Đúng |
| 3 | `FPT` | `B-ORG` | `B-ORG` | Đúng |
| 4 | `Software` | `I-ORG` | `O` | Sai (cắt cụt ranh giới) |
| 5 | `ở` | `O` | `O` | Đúng |
| 6 | `Hà_Nội` | `B-LOC` | `B-ORG` | Sai (nhầm loại thực thể) |

**Bước 1: Tính Token Accuracy.**

Có 5 trên 7 vị trí trùng nhãn (`t = 0, 1, 2, 3, 5`), do đó:

$$
\text{Token Accuracy} = \frac{5}{7} \approx 0.7143 \text{ (tức } 71.43\%\text{)}
$$

**Bước 2: Giải mã span và tính Span-level F1.**

- Tập thực thể chuẩn: $\mathcal{G} = \{(0, 0, \text{PER}),\, (3, 4, \text{ORG}),\, (6, 6, \text{LOC})\}$, có $\lvert\mathcal{G}\rvert = 3$.
- Tập thực thể dự đoán: $\mathcal{P} = \{(0, 0, \text{PER}),\, (3, 3, \text{ORG}),\, (6, 6, \text{ORG})\}$, có $\lvert\mathcal{P}\rvert = 3$.
- Giao $\mathcal{P} \cap \mathcal{G} = \{(0, 0, \text{PER})\}$ nên $\text{TP} = 1$.
- Hai đoạn `(3, 3, ORG)` và `(6, 6, ORG)` không khớp hoàn toàn phần nào trong $\mathcal{G}$, nên $\text{FP} = 2$. Hai đoạn chuẩn `(3, 4, ORG)` và `(6, 6, LOC)` bị bỏ lỡ hoặc đoán sai, nên $\text{FN} = 2$.

$$
\text{Precision}_{\text{span}} = \frac{1}{1 + 2} = \frac{1}{3} \approx 0.3333, \qquad \text{Recall}_{\text{span}} = \frac{1}{1 + 2} = \frac{1}{3} \approx 0.3333
$$

$$
F_{1,\text{span}} = \frac{2 \cdot (1/3) \cdot (1/3)}{1/3 + 1/3} = \frac{1}{3} \approx 0.3333 \text{ (tức } 33.33\%\text{)}
$$

Dù độ chính xác từng token nhìn khá ổn ở mức `71.43%`, chất lượng thực tế ở mức thực thể chỉ còn `33.33%` vì hai lỗi đều phá hỏng hoàn toàn thực thể tương ứng.

**Bước 3: Tính Masked Cross-Entropy khi có token `[PAD]`.**

Giả sử trong một batch ngắn có 1 token thật (`FPT`, nhãn thật là lớp `1` tương ứng `B-ORG`, mặt nạ $m_0 = 1$) có vector logits $z_0 = [0.0, 2.0, 0.0]$ trên 3 lớp `[O, B-ORG, I-ORG]`, và 1 token đệm `[PAD]` (nhãn đặt `-100`, mặt nạ $m_1 = 0$) có logits $z_1 = [5.0, 0.0, 0.0]$.

Tại token thật:

$$
\hat{p}_{0, 1} = \frac{e^{2.0}}{e^{0.0} + e^{2.0} + e^{0.0}} = \frac{7.3891}{9.3891} \approx 0.7870
$$

Mất mát tại vị trí `[PAD]` bị triệt tiêu hoàn toàn bởi $m_1 = 0$ và không nằm trong mẫu số $\sum m_t = 1$, do đó:

$$
L_{\text{seq}} = -\frac{1 \cdot \log(0.7870) + 0}{1 + 0} \approx 0.2395
$$

## Các bước hoạt động

Quy trình xây dựng một hệ thống gán nhãn chuỗi bằng PyTorch từ đầu gồm 5 bước chuẩn:

1. **Chuẩn hóa và tách token**: Chuẩn hóa Unicode (NFC cho tiếng Việt như bài `nlp-01`), tách từ và giữ nhất quán ranh giới token giữa bước tạo dữ liệu gán nhãn và bước suy luận.
2. **Mã hóa nhãn BIO và xây bộ từ điển**: Chuyển danh sách thực thể `(start, end, type)` sang chuỗi nhãn BIO, lập bảng ánh xạ `word2id` (dành `0` cho `[PAD]`, `1` cho `[UNK]`) và `tag2id`.
3. **Đóng gói batch có đệm mặt nạ**: Đưa các chuỗi về cùng độ dài $T$ của batch, gán `pad_id = 0` cho `input_ids` và `-100` cho `targets` tại các vị trí đệm để `nn.CrossEntropyLoss(ignore_index=-100)` bỏ qua phần padding.
4. **Huấn luyện BiRNN với cắt chuẩn gradient**: Cho tensor `(N, T)` đi qua `nn.Embedding` rồi `nn.RNN(..., bidirectional=True, batch_first=True)` và lớp chiếu `nn.Linear(2 * d_h, C)`. Làm phẳng logits thành `(N * T, C)` và targets thành `(N * T,)` để tính mất mát, kèm `clip_grad_norm_` nhằm ổn định BPTT.
5. **Giải mã hậu xử lý và chấm điểm Span-level F1**: Trên tập đánh giá, cắt bỏ phần padding theo độ dài thực `seq_len` của từng câu, kiểm tra số lần chuyển nhãn BIO bất hợp lệ (`O -> I-X` hoặc `B-X -> I-Y`), giải mã về tập đoạn `(sent_idx, start, end, type)` và tính Precision, Recall, F1 mức thực thể.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-06.py` cài đặt đầy đủ ba thành phần cốt lõi và chạy hoàn toàn trên CPU với `SEED = 42`:

- **Đoạn `bio_encoding_and_spans`**: Cài đặt `spans_to_bio`, `bio_to_spans`, `count_illegal_bio_transitions`, `compute_span_f1` và `compute_token_accuracy`. Khi chạy `verify_hand_example()`, kết quả khớp tuyệt đối với phần tính tay: `Token accuracy = 0.7143 (5/7)`, `Span metrics: TP=1, FP=2, FN=2, P=0.3333, R=0.3333, F1=0.3333`, và `Masked Cross-Entropy = 0.2395`.
- **Đoạn `vietnamese_sequence_dataset`**: Xây dựng hai bộ dữ liệu tiếng Việt có tính nhập nhằng phụ thuộc ngữ cảnh bên phải. Bộ **POS Tagging** gồm `240` câu train và `80` câu validation với các cặp câu có tiền tố bên trái giống hệt nhau, chẳng hạn `"[Minh, cần, bàn, gỗ, ...]"` gán nhãn `N` so với `"[Minh, cần, bàn, kế_hoạch, ...]"` gán nhãn `V`. Bộ **NER BIO** gồm `360` câu train và `120` câu validation với các chuỗi `"[Minh, nhắc, đến, Nam, ...]"` mang tiền tố giống nhau nhưng `Nam` có thể là `B-PER`, `B-LOC` trong `"Nam Bộ"`, hoặc `B-ORG` trong `"Nam Á Bank"`.
- **Đoạn `birnn_sequence_labeler`**: So sánh ba kiến trúc `token_only`, `uni_rnn` và `bi_rnn` dùng chung kích thước `emb_dim = 24`, `hidden_dim = 32` và `nn.CrossEntropyLoss(ignore_index=-100)`.
  - Trên **POS Tagging**, `token_only` đạt `token_acc = 0.9214` nhưng chỉ đúng `0.4500 (36/80)` trên nhóm 4 từ đa nghĩa (`bàn`, `đá`, `câu`, `sáng`). Mạng `uni_rnn` cũng chỉ đạt `0.3875 (31/80)` vì chưa thấy từ bên phải. Chỉ có `bi_rnn` đạt `token_acc = 1.0000` và đúng `1.0000 (80/80)` trên toàn bộ từ đa nghĩa.
  - Trên **NER BIO**, sự chênh lệch giữa hai thước đo thể hiện rất rõ: `token_only` đạt `token_acc = 0.8833` nhưng `span_F1` chỉ là `0.5904` kèm `74` lỗi chuyển nhãn BIO bất hợp lệ; `uni_rnn` đạt `token_acc = 0.9118` nhưng `span_F1` dừng ở `0.6300` với `65` chuyển nhãn bất hợp lệ; trong khi `bi_rnn` đạt `span_F1 = 1.0000` và `0` lỗi chuyển nhãn BIO.

## Khi nào nên sử dụng?

| Phương pháp | Trường hợp phù hợp | Ưu điểm và giới hạn cần lưu ý |
| --- | --- | --- |
| Luật và biểu thức chính quy (Regex / Từ điển) | Thực thể có cấu trúc cố định như số điện thoại, email, mã đơn hàng, ngày tháng | Triển khai tức thì, chính xác 100% với mẫu biết trước nhưng không tổng quát được cho tên người hoặc ngữ cảnh đa nghĩa |
| Mô hình xác suất cổ điển (HMM, CRF với đặc trưng thủ công) | Tập dữ liệu nhỏ, bài toán cần ràng buộc chuyển tiếp BIO chặt chẽ | CRF đảm bảo chuỗi nhãn BIO hợp lệ toàn cục nhưng tốn công thiết kế đặc trưng thủ công (`is_title`, tiền tố, hậu tố) |
| BiRNN / BiLSTM (+ CRF) | Dữ liệu gán nhãn mức trung bình, cần chạy nhẹ trên CPU hoặc nhúng vào thiết bị biên | Học tự động ngữ cảnh hai chiều qua embedding; bản thân BiRNN không dùng CRF vẫn có thể sinh lỗi chuyển nhãn `I-` ở biên |
| Transformer Encoder tiền huấn luyện (BERT, PhoBERT, bài `nlp-10`) | Dữ liệu phức tạp, nhiều thực thể mới ngoài tập từ vựng (OOV), yêu cầu độ chính xác cao | Cơ chế Self-Attention nắm bắt ngữ cảnh hai chiều toàn câu tốt hơn BiRNN nhưng chi phí tính toán và bộ nhớ cao hơn |

## Lỗi thường gặp

- **Đo chất lượng NER bằng Token Accuracy thay vì Span-level F1**: Khi nhãn `O` chiếm 85% dữ liệu, Token Accuracy cao che giấu hoàn toàn việc mô hình cắt cụt tên tổ chức dài hoặc dự đoán sai ranh giới thực thể.
- **Quên truyền `ignore_index=-100` (hoặc quên mặt nạ padding) vào `CrossEntropyLoss`**: Nếu để nhãn đệm là `0` (trùng chỉ số của nhãn `O`) hoặc một lớp bất kỳ không bị che, mô hình sẽ lãng phí năng lực để học dự đoán `[PAD]` và làm sai lệch giá trị hàm mất mát trung bình theo tỷ lệ độ dài câu.
- **Dùng mạng RNN đơn hướng cho bài toán cần ngữ cảnh phải**: Như thực nghiệm ở trên cho thấy, khi manh mối khử nhập nhằng nằm sau token hiện tại, RNN đơn hướng thậm chí không khá hơn bộ phân loại từng token đơn lẻ.
- **Giải mã nhãn BIO bằng `argmax` độc lập mà không kiểm tra chuyển tiếp bất hợp lệ**: Mô hình Softmax từng bước có thể sinh chuỗi như `O -> I-ORG` hoặc `B-PER -> I-LOC`. Cần đo số lượng chuyển nhãn bất hợp lệ khi đánh giá và sử dụng tầng CRF hoặc hậu xử lý chuẩn khi đưa vào sản phẩm.
- **Lệch căn chỉnh nhãn khi thay đổi bộ tách từ**: Nếu tập huấn luyện tách từ ghép sao cho `Hà_Nội` là 1 token, nhưng khi suy luận lại tách âm tiết thành `Hà` và `Nội` hoặc tách subword như ở bài `nlp-09`, thì ranh giới nhãn BIO sẽ bị lệch hoàn toàn nếu thiếu bước ánh xạ lại span theo vị trí ký tự.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm kiểm tra nguyên tắc gán nhãn BIO, tính tay Span-level Precision/Recall/F1, so sánh Token Accuracy với Span F1, quy ước tensor của BiRNN kèm `ignore_index=-100`, và hoàn thiện bài tập lập trình `nlp-06-ex1` cài đặt hai hàm `bio_to_spans` và `span_f1_score`.

## Tóm tắt

- Gán nhãn chuỗi (POS Tagging và NER) ánh xạ từng token đầu vào $x_t$ sang nhãn $y_t$, đòi hỏi nắm bắt cả ngữ cảnh bên trái lẫn bên phải của vị trí $t$.
- Lược đồ **BIO** mã hóa thực thể nhiều token thông qua `B-TYPE` (bắt đầu), `I-TYPE` (bên trong) và `O` (ngoài thực thể), phân biệt được hai thực thể cùng loại đứng liền kề.
- **BiRNN** ghép nối trạng thái ẩn hai chiều $[\overrightarrow{h}_t; \overleftarrow{h}_t] \in \mathbb{R}^{2d_h}$, kết hợp `nn.CrossEntropyLoss(ignore_index=-100)` để bỏ qua các vị trí đệm `[PAD]`.
- Chất lượng NER bắt buộc phải đánh giá bằng **Span-level Exact Match (Precision, Recall, F1)** trên tập đoạn $(n, s, e, \text{type})$ thay vì Token Accuracy vốn bị chi phối bởi lớp đa số `O`.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương về *Sequence Labeling for Parts of Speech and Named Entities* tại https://web.stanford.edu/~jurafsky/slp3/.
