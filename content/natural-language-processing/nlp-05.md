---
id: nlp-05
slug: word-embeddings
course: natural-language-processing
order: 5
title: Word Embeddings và Word2Vec
englishTitle: Word Embeddings
difficulty: intermediate
estimatedMinutes: 30
prerequisites: [nlp-02, dl-05, dl-08, dl-09]
tags: [word2vec, cbow, skip-gram, embeddings]
sources: [slp3, d2l]
playground: null
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ hiểu cách chuyển từ rời rạc thành vector liên tục giàu ngữ nghĩa thông qua Word2Vec:

1. Giải thích được hạn chế của biểu diễn one-hot thưa thớt và nguyên lý giả thuyết phân bố làm nền tảng cho biểu diễn embedding đặc.
2. Phân biệt rõ hai kiến trúc huấn luyện CBOW và Skip-gram về hướng dự đoán, kích thước tensor và ưu thế theo tần suất từ.
3. Nắm vững phép xấp xỉ Negative Sampling (SGNS), hiểu cách hàm này biến bài toán Softmax chi phí $O(\lvert V \rvert)$ thành phân loại nhị phân chi phí $O(k + 1)$ tương tự `BCEWithLogitsLoss`.
4. Tự cài đặt và tính tay được một bước cập nhật gradient cho SGNS, đánh giá từ gần nghĩa bằng Cosine Similarity, thực hiện phép suy luận tương tự và nhận diện giới hạn đa nghĩa của embedding tĩnh.

## Kiến thức cần biết

Bài học này nối tiếp trực tiếp hai bài trước đó:

- Từ `nlp-02` (Bag of Words và TF-IDF): khái niệm ma trận tài liệu theo từ điển kích thước $\lvert V \rvert$, tính thưa thớt của vector đếm và thước đo độ tương đồng Cosine Similarity.
- Từ `dl-05` (Hàm mất mát trong Deep Learning): bản chất hàm mất mát Cross-Entropy đa lớp với Softmax và Binary Cross-Entropy trực tiếp trên raw logits qua `BCEWithLogitsLoss`.

## Bài toán cần giải quyết

Trong các bài học trước, mỗi từ trong từ điển $V$ thường được mã hóa bằng một vector one-hot $e_w \in \{0, 1\}^{\lvert V \rvert}$ chỉ có đúng một phần tử bằng `1` tại chỉ số của từ đó và toàn bộ phần tử còn lại bằng `0`. Với một kho văn bản tiếng Việt thực tế có $\lvert V \rvert = 50\,000$ từ, biểu diễn này bộc lộ hai điểm nghẽn nghiêm trọng.

Thứ nhất là vấn đề bùng nổ số chiều và tính thưa thớt: mỗi từ chiếm một vector `50 000` chiều nhưng hầu hết chứa số `0`, khiến lớp tuyến tính đầu tiên của mạng nơ-ron phải gánh lượng tham số khổng lồ và dễ quá khớp. Thứ hai và quan trọng hơn là **sự mù ngữ nghĩa do tính trực giao**: với hai từ đồng nghĩa như `"mèo"` và `"mèo_con"` hay `"cà_phê"` và `"trà"`, tích vô hướng giữa hai vector one-hot khác nhau luôn bằng `0`:

$$
e_{\text{cà\_phê}}^\top e_{\text{trà}} = 0
$$

Điều này đồng nghĩa với việc hệ thống xem độ tương đồng giữa `"cà_phê"` và `"trà"` chẳng khác gì giữa `"cà_phê"` và `"máy_bay"`. Mô hình không thể chia sẻ tri thức đã học từ `"cà_phê sữa đá"` sang cụm từ gần nghĩa `"trà sữa đá"` nếu dữ liệu huấn luyện ít xuất hiện cụm từ thứ hai. Chúng ta cần một cách ánh xạ mỗi từ thành một vector đặc, số chiều thấp $d \ll \lvert V \rvert$ (thường từ `50` đến `300`) sao cho các từ có ý nghĩa gần nhau nằm ở vị trí gần nhau trong không gian hình học.

## Ý tưởng cốt lõi

Word2Vec xây dựng không gian vector ngữ nghĩa hoàn toàn tự động từ văn bản thô không cần gán nhãn thủ công, dựa trên ba trụ cột:

- **Giả thuyết phân bố (Distributional Hypothesis)**: Những từ thường xuyên xuất hiện trong cùng một loại ngữ cảnh xung quanh thì có xu hướng mang ý nghĩa liên quan đến nhau. Ví dụ, cả `"cà_phê"` lẫn `"trà"` đều hay đi cùng `"đá"`, `"sữa"`, `"uống"`, `"ngọt"`.
- **Học biểu diễn qua bài toán tự giám sát theo cửa sổ trượt**: Thay vì đếm đồng xuất hiện thủ công, Word2Vec tạo ra hàng loạt cặp dự đoán ngay trên văn bản gốc trong một cửa sổ ngữ cảnh bán kính $m$. Hai biến thể đối xứng nhau là **CBOW** (Continuous Bag of Words, tiếng Việt gọi là mô hình túi từ liên tục, dùng các từ ngữ cảnh xung quanh để đoán từ ở giữa) và **Skip-gram** (dùng từ ở giữa để đoán từng từ ngữ cảnh xung quanh).
- **Xấp xỉ Negative Sampling (SGNS)**: Thay vì tính mẫu số Softmax trên toàn bộ $\lvert V \rvert$ từ ở mỗi bước cập nhật, mô hình chỉ phân biệt một cặp ngữ cảnh thật lấy từ văn bản với $k$ từ nhiễu ngẫu nhiên lấy từ từ điển. Nhờ đó thời gian huấn luyện mỗi mẫu giảm từ $O(\lvert V \rvert)$ xuống $O(k + 1)$.

![Sơ đồ kiến trúc Word2Vec CBOW, Skip-gram, Negative Sampling và giới hạn đa nghĩa](/diagrams/nlp-05.svg)

Một điểm cốt lõi cần nhận thức ngay từ đầu là **giới hạn đa nghĩa (polysemy)** của Word2Vec: sau khi huấn luyện xong, mỗi từ trong từ điển chỉ tương ứng với **đúng một vector tĩnh duy nhất**. Nếu từ tiếng Việt `"đá"` vừa xuất hiện trong cụm `"trà chanh đá"` lẫn `"cầu_thủ đá bóng"`, vector của `"đá"` sẽ bị kéo vào vùng trung gian giữa cụm đồ uống và cụm thể thao. Hạn chế này chính là lý do các kiến trúc biểu diễn theo ngữ cảnh ở các bài sau ra đời.

## Công thức toán học

### Bảng tra cứu Embedding và hai ma trận tham số

Giả sử từ điển $V$ có kích thước $\lvert V \rvert$ và số chiều vector biểu diễn là $d$ (ví dụ $d = 100$). Mỗi từ $w \in V$ được gắn chỉ số nguyên $i \in \{0, 1, \dots, \lvert V \rvert - 1\}$. Khi nhân vector one-hot $e_i \in \{0, 1\}^{1 \times \lvert V \rvert}$ với ma trận trọng số $W \in \mathbb{R}^{\lvert V \rvert \times d}$, kết quả chính là lấy ra hàng thứ $i$ của $W$:

$$
v_i = e_i W = W[i, :] \in \mathbb{R}^d
$$

Vì vậy trong PyTorch, lớp `nn.Embedding(|V|, d)` thực chất là một bảng tra cứu chỉ số nguyên cực nhanh, cho kết quả và gradient tương đương phép nhân one-hot nhưng không cần cấp phát vector thưa kích thước $\lvert V \rvert$.

Trong Word2Vec, mỗi từ $w$ thường gắn với hai vector $d$ chiều riêng biệt để phá vỡ tính đối xứng cứng nhắc khi từ đứng làm tâm và khi từ đứng làm ngữ cảnh:

- **Ma trận từ trung tâm** $W \in \mathbb{R}^{\lvert V \rvert \times d}$: hàng thứ $w$ ký hiệu là $v_w \in \mathbb{R}^d$.
- **Ma trận từ ngữ cảnh** $W' \in \mathbb{R}^{\lvert V \rvert \times d}$: hàng thứ $w$ ký hiệu là $u_w \in \mathbb{R}^d$.

Sau khi huấn luyện, ta thường sử dụng $W$ (hoặc trung bình cộng $(W + W') / 2$) làm bảng embedding chính thức cho các tác vụ xuôi dòng.

### Kiến trúc Skip-gram với Softmax đầy đủ

Cho chuỗi văn bản $w_1, w_2, \dots, w_T$ và bán kính cửa sổ ngữ cảnh $m \ge 1$. Tại vị trí tâm $t$, từ trung tâm là $w_c = w_t$ và các từ ngữ cảnh nằm trong cửa sổ là $w_{t+j}$ với $-m \le j \le m$ và $j \neq 0$. Mô hình Skip-gram cực đại hóa xác suất đồng xuất hiện:

$$
P(w_o \mid w_c) = \frac{\exp(u_{w_o}^\top v_{w_c})}{\sum_{w \in V} \exp(u_w^\top v_{w_c})}
$$

Hàm mất mát âm log hợp lý (Negative Log-Likelihood) cho một cặp $(w_c, w_o)$ tương ứng chính là Cross-Entropy trên logits $z_w = u_w^\top v_{w_c}$:

$$
\mathcal{L}_{\text{Softmax}}(w_c, w_o) = -\ln P(w_o \mid w_c) = -u_{w_o}^\top v_{w_c} + \ln\left(\sum_{w \in V} \exp(u_w^\top v_{w_c})\right)
$$

Trong đó:
- $v_{w_c} \in \mathbb{R}^d$ là vector trung tâm của $w_c$; $u_{w_o} \in \mathbb{R}^d$ là vector ngữ cảnh của từ mục tiêu $w_o$.
- Giả định: các từ ngữ cảnh xung quanh $w_c$ được sinh độc lập có điều kiện khi biết $w_c$.
- Điểm nghẽn: để tính được mẫu số $\sum_{w \in V} \exp(u_w^\top v_{w_c})$ và gradient của nó, mỗi cặp từ phải duyệt toàn bộ $\lvert V \rvert$ hàng của $W'$, tốn độ phức tạp $O(\lvert V \rvert \cdot d)$ trên từng bước huấn luyện.

### Kiến trúc CBOW

Ngược lại với Skip-gram, CBOW lấy tối đa $2m$ từ xung quanh từ trung tâm $w_t$ (tại các vị trí $t - m, \dots, t - 1, t + 1, \dots, t + m$ trong ranh giới câu), tra bảng $W$ và tính trung bình cộng thành một vector đại diện ngữ cảnh duy nhất $\bar{v}_c \in \mathbb{R}^d$:

$$
\bar{v}_c = \frac{1}{\lvert C_t \rvert} \sum_{j \in C_t} v_{w_{t+j}}, \qquad P(w_t \mid C_t) = \frac{\exp(u_{w_t}^\top \bar{v}_c)}{\sum_{w \in V} \exp(u_w^\top \bar{v}_c)}
$$

Trong đó $C_t$ là tập chỉ số các từ hợp lệ quanh vị trí $t$ (nằm trong ranh giới câu và khác $0$). Vì gộp toàn bộ ngữ cảnh thành một vector trung bình, CBOW làm mượt biến động của từng từ đơn lẻ, chạy nhanh hơn Skip-gram trên tập dữ liệu lớn và thường học tốt các từ phổ biến, trong khi Skip-gram tách riêng từng cặp $(w_c, w_o)$ nên giữ được tín hiệu tốt hơn cho các từ hiếm.

### Negative Sampling (SGNS)

Để loại bỏ mẫu số $O(\lvert V \rvert)$, kỹ thuật Negative Sampling (Mikolov và cộng sự, viết tắt là SGNS) thay bài toán phân loại $\lvert V \rvert$ lớp bằng $k + 1$ bài toán phân loại nhị phân dùng hàm Sigmoid $\sigma(s) = \frac{1}{1 + e^{-s}}$. Với mỗi cặp thật $(w_c, w_o)$ gán nhãn `1`, ta rút ngẫu nhiên $k$ từ nhiễu (thường $k \in [5, 20]$ cho tập nhỏ, $k \in [2, 5]$ cho tập cực lớn) từ phân phối nhiễu lũy thừa $3/4$:

$$
P_n(w) = \frac{f(w)^{3/4}}{\sum_{w' \in V} f(w')^{3/4}}
$$

Trong đó $f(w)$ là tần suất xuất hiện của từ $w$ trong ngữ liệu. Số mũ `0.75` giúp nâng xác suất được chọn làm mẫu âm của các từ ít phổ biến hơn so với phân phối gốc $f(w)$, tránh việc toàn bộ mẫu âm bị chiếm bởi các từ chức năng quá phổ biến.

Hàm mất mát SGNS cho một cặp dương $(w_c, w_o)$ và $k$ mẫu âm $w_1, \dots, w_k \sim P_n(w)$ là:

$$
\mathcal{L}_{\text{SGNS}}(w_c, w_o) = -\ln \sigma(u_{w_o}^\top v_{w_c}) - \sum_{i=1}^{k} \ln \sigma(-u_{w_i}^\top v_{w_c})
$$

Lưu ý tính chất $\sigma(-s) = 1 - \sigma(s)$, nên công thức này chính xác là tổng của `BCEWithLogitsLoss` với nhãn `1` cho cặp dương $s_{\text{pos}} = u_{w_o}^\top v_{w_c}$ và `BCEWithLogitsLoss` với nhãn `0` cho $k$ cặp âm $s_i = u_{w_i}^\top v_{w_c}$. Đạo hàm giải tích theo từng vector rất gọn nhẹ:

$$
\frac{\partial \mathcal{L}_{\text{SGNS}}}{\partial v_{w_c}} = \big(\sigma(u_{w_o}^\top v_{w_c}) - 1\big) u_{w_o} + \sum_{i=1}^{k} \sigma(u_{w_i}^\top v_{w_c}) u_{w_i}
$$

$$
\frac{\partial \mathcal{L}_{\text{SGNS}}}{\partial u_{w_o}} = \big(\sigma(u_{w_o}^\top v_{w_c}) - 1\big) v_{w_c}, \qquad \frac{\partial \mathcal{L}_{\text{SGNS}}}{\partial u_{w_i}} = \sigma(u_{w_i}^\top v_{w_c}) v_{w_c}
$$

Ý nghĩa hình học của gradient: vì $\sigma(s_{\text{pos}}) - 1 < 0$, bước cập nhật $v_{w_c} \leftarrow v_{w_c} - \eta \nabla_{v_{w_c}} \mathcal{L}$ sẽ cộng thêm một phần vector $u_{w_o}$ (kéo $v_{w_c}$ và $u_{w_o}$ lại gần nhau) và trừ bớt phần tỷ lệ với $u_{w_i}$ (đẩy các mẫu âm ra xa). Chi phí tính toán mỗi cặp chỉ còn $O((k + 1) \cdot d)$, độc lập với kích thước từ điển $\lvert V \rvert$.

### Cosine Similarity và phép suy luận tương tự (Word Analogy)

Để đo mức độ gần gũi ngữ nghĩa mà không phụ thuộc độ dài chuẩn $L_2$ của vector (vốn bị ảnh hưởng bởi tần suất xuất hiện từ), với hai vector khác không $a, b \neq \mathbf{0}$, ta chuẩn hóa L2 và dùng Cosine Similarity:

$$
\text{cos}(a, b) = \frac{a^\top b}{\|a\|_2 \|b\|_2} \in [-1, 1]
$$

Nhiều quan hệ ngữ nghĩa và cú pháp trong không gian Word2Vec biểu hiện dưới dạng phép tịnh tiến tuyến tính. Để giải bài toán tương tự $a : b :: c : ?$ (ví dụ `đàn_ông : vua :: phụ_nữ : ?`) với từ điển $\lvert V \rvert \ge 4$ và vector truy vấn $\hat{v}_b - \hat{v}_a + \hat{v}_c \neq \mathbf{0}$, phương pháp `3CosAdd` tìm từ $w^*$ trong từ điển $V$ sao cho:

$$
w^* = \arg\max_{w \in V \setminus \{a, b, c\}} \text{cos}\big(v_w,\, \hat{v}_b - \hat{v}_a + \hat{v}_c\big)
$$

Trong đó $\hat{v}_w = v_w / \Vert v_w \Vert_2$ là vector đã chuẩn hóa đơn vị. Điều kiện loại trừ tập $\{a, b, c\}$ khỏi tập ứng viên là bắt buộc, nếu không vector kết quả rất dễ khớp ngược lại chính $b$ hoặc $c$.

## Ví dụ tính bằng tay

Xét từ điển nhỏ $\lvert V \rvert = 5$ gồm `[0: "mèo", 1: "cá", 2: "ngủ", 3: "bàn", 4: "mây"]` với số chiều $d = 2$. Giả sử tại bước hiện tại, hai ma trận $W$ và $W'$ có giá trị:

$$
W = \begin{bmatrix} 0.6 & 0.2 \\ 0.1 & 0.4 \\ -0.2 & 0.5 \\ 0.3 & -0.4 \\ -0.5 & -0.1 \end{bmatrix}, \qquad
W' = \begin{bmatrix} 0.2 & 0.1 \\ 0.5 & 0.5 \\ 0.1 & 0.3 \\ 0.4 & -0.5 \\ -0.6 & 0.2 \end{bmatrix}
$$

Ta xét cặp dương thật `(w_c = "mèo" [0], w_o = "cá" [1])`, tức $v_c = [0.6, 0.2]^\top$ và $u_o = [0.5, 0.5]^\top$.

**1. Tính theo Full Softmax trên cả 5 từ:**

1. Tính toàn bộ logits $z = W' v_c$:
   $$z = [0.2(0.6)+0.1(0.2),\; 0.5(0.6)+0.5(0.2),\; 0.1(0.6)+0.3(0.2),\; 0.4(0.6)-0.5(0.2),\; -0.6(0.6)+0.2(0.2)] = [0.14, 0.40, 0.12, 0.14, -0.32]$$
2. Tính tổng $\sum_{j=0}^{4} e^{z_j} = e^{0.14} + e^{0.40} + e^{0.12} + e^{0.14} + e^{-0.32} \approx 1.150274 + 1.491825 + 1.127497 + 1.150274 + 0.726149 = 5.646019$.
3. Xác suất dự đoán từ `"cá"` khi biết `"mèo"` là $P(\text{cá} \mid \text{mèo}) = \frac{1.491825}{5.646019} \approx 0.264226$, suy ra $\mathcal{L}_{\text{Softmax}} = -\ln(0.264226) \approx 1.330951$.

**2. Tính theo Skip-gram Negative Sampling (SGNS) với $k = 2$ mẫu nhiễu là `"bàn"` [3] và `"mây"` [4]:**

Ta có $u_3 = [0.4, -0.5]^\top$ và $u_4 = [-0.6, 0.2]^\top$. Chỉ cần tính 3 tích vô hướng thay vì 5:

1. Tích vô hướng và Sigmoid:
   - $s_{\text{pos}} = u_o^\top v_c = 0.4000 \implies \sigma(0.4000) \approx 0.598688$.
   - $s_{1} = u_3^\top v_c = 0.1400 \implies \sigma(0.1400) \approx 0.534943$.
   - $s_{2} = u_4^\top v_c = -0.3200 \implies \sigma(-0.3200) \approx 0.420676$.
2. Hàm mất mát SGNS (chú ý $\sigma(-s) = 1 - \sigma(s)$):
   - Thành phần dương: $-\ln(0.598688) \approx 0.513015$.
   - Thành phần âm: $-\ln(1 - 0.534943) - \ln(1 - 0.420676) \approx 0.765595 + 0.545893 = 1.311488$.
   - Tổng mất mát: $\mathcal{L}_{\text{SGNS}} = 0.513015 + 1.311488 = 1.824503$.
3. Gradient giải tích:
   - $\nabla_{v_c} = (0.598688 - 1)[0.5, 0.5] + 0.534943[0.4, -0.5] + 0.420676[-0.6, 0.2] \approx [-0.239084, -0.383992]$.
   - $\nabla_{u_o} = (0.598688 - 1)[0.6, 0.2] \approx [-0.240787, -0.080262]$.
   - $\nabla_{u_3} = 0.534943[0.6, 0.2] \approx [0.320966, 0.106989]$; $\nabla_{u_4} = 0.420676[0.6, 0.2] \approx [0.252405, 0.084135]$.
4. Một bước SGD với tốc độ học $\eta = 0.5$:
   Sau khi cập nhật $w \leftarrow w - 0.5 \nabla_w$, điểm số cặp dương $s_{\text{pos}}$ tăng từ `0.4000` lên `0.6581`, còn điểm số hai cặp âm giảm từ `[0.14, -0.32]` xuống `[-0.0446, -0.4606]`, kéo mất mát $\mathcal{L}_{\text{SGNS}}$ giảm từ `1.824503` xuống `1.577484`.

## Các bước hoạt động

Quy trình huấn luyện Word2Vec chuẩn trên một kho văn bản gồm sáu bước:

1. **Tách từ và xây dựng từ điển**: Tiền xử lý văn bản (với tiếng Việt cần tách từ ghép như `học_máy`, `cà_phê` ở `nlp-01`), đếm tần suất và lọc bớt từ quá hiếm bằng ngưỡng `min_count` để tránh học vector nhiễu cho từ chỉ gặp 1 hoặc 2 lần.
2. **Giảm mẫu từ quá phổ biến (Subsampling)**: Các từ chức năng xuất hiện dày đặc như `"và"`, `"là"`, `"của"` mang ít thông tin phân biệt ngữ nghĩa, nên thường được giữ lại với xác suất tỷ lệ thuận với $1/\sqrt{f(w)}$ (tức từ càng phổ biến thì xác suất bị loại bỏ càng cao).
3. **Sinh dữ liệu cửa sổ trượt**: Với mỗi câu, trượt cửa sổ bán kính $m$ để tạo tập cặp `(center, context)` cho Skip-gram hoặc `(context_list, center)` cho CBOW.
4. **Tính phân phối lấy mẫu âm**: Tính bảng xác suất $P_n(w) \propto f(w)^{3/4}$ cho phép rút $k$ mẫu âm nhanh chóng cho từng cặp huấn luyện.
5. **Tối ưu hóa bằng SGD hoặc Adam**: Tính mất mát SGNS thông qua `BCEWithLogits` ổn định số học, lan truyền ngược và chỉ cập nhật các hàng tương ứng trong $W$ và $W'$.
6. **Trích xuất và đánh giá không gian embedding**: Chuẩn hóa L2 các vector của ma trận $W$, kiểm tra láng giềng gần nhất theo Cosine Similarity hoặc dùng làm tầng khởi tạo cho các mô hình phân loại, gán nhãn chuỗi tiếp theo.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-05.py` chạy hoàn toàn trên CPU với `SEED = 42` và hoàn thành ba phần thực nghiệm trong vài giây:

- **Đoạn `hand_skipgram_sgns`**: Kiểm chứng bằng NumPy toàn bộ các con số trong ví dụ tính tay ở trên. Hàm dùng `np.logaddexp(0.0, -s_pos)` và `np.logaddexp(0.0, s_neg)` để tính $-\ln\sigma(s)$ không bao giờ gặp lỗi `log(0)` khi tích vô hướng lớn. Kết quả in ra trùng khớp từng chữ số thập phân: `P(cá | mèo) = 0.264226`, `Full Softmax Loss = 1.330951`, `SGNS Loss = 1.824503` giảm xuống `1.577484` sau 1 bước SGD.
- **Đoạn `cbow_vs_skipgram_pytorch`**: Xây dựng bộ ngữ liệu tiếng Việt cô đọng gồm `30` câu chia thành 3 chủ đề (công nghệ học máy, đồ uống và bóng đá) với `47` từ phân biệt, tạo `396` cặp Skip-gram và `144` mẫu CBOW với cửa sổ `window_size = 2`, số chiều `embed_dim = 12` và `num_neg = 5`. Lớp `SkipGramNS` sử dụng hai bảng `nn.Embedding` riêng (`in_embed` và `out_embed`) cùng `F.binary_cross_entropy_with_logits` để tính SGNS loss. Sau `150` epoch với Adam (`lr = 0.04`), loss của SGNS giảm từ `4.1589` xuống `1.4238` và loss của CBOW giảm từ `3.8515` xuống `0.2783`.
- **Đoạn `analogy_and_eval`**: Kiểm tra không gian embedding học được từ SGNS cho thấy các cụm ngữ nghĩa tách biệt khá rõ: láng giềng gần nhất của `"python"` là `[('huấn_luyện', 0.9421), ('dữ_liệu', 0.8248), ('mô_hình', 0.7794), ('học_máy', 0.7633)]`, của `"cà_phê"` là `[('mát', 0.8281), ('trà', 0.7295), ('lạnh', 0.6948), ('sáng', 0.6848)]`. Riêng từ đa nghĩa `"đá"` xuất hiện ở cả cụm đồ uống lẫn cụm bóng đá nên láng giềng gần nhất bị pha trộn cả hai miền (`[('cỏ', 0.7136), ('lưới', 0.6814), ('sút', 0.6782), ('ly', 0.6267)]`). Để minh họa trực giác hình học của phép suy luận tương tự mà không phụ thuộc kích thước ngữ liệu nhỏ, hàm cũng dựng một ma trận embedding tổng hợp 3 chiều (`ana_emb`) và chứng minh nếu quên loại `{a, b, c}` trong truy vấn `hà_nội : việt_nam :: tokyo : ?`, hàm trả nhầm ngay chính từ đầu vào `('tokyo', 1.0)` thay vì `('nhật_bản', 0.981)`.

## Khi nào nên sử dụng?

| Phương pháp biểu diễn | Khi nào nên chọn | Ưu điểm nổi bật | Hạn chế cần lưu ý |
| --- | --- | --- | --- |
| One-hot / TF-IDF (`nlp-02`) | Phân loại văn bản tuyến tính, tìm kiếm khớp từ khóa chính xác | Nhanh, dễ diễn giải, không cần huấn luyện embedding | Vector thưa chiều lớn $\lvert V \rvert$, không hiểu từ đồng nghĩa |
| Word2Vec CBOW | Tập dữ liệu lớn, cần huấn luyện nhanh, chú trọng từ tần suất cao | Làm mượt nhiễu ngữ cảnh, hội tụ nhanh hơn Skip-gram | Kém nhạy với từ hiếm, vẫn chỉ có một vector tĩnh cho mỗi từ |
| Word2Vec Skip-gram + NS | Tập dữ liệu vừa hoặc nhỏ, cần biểu diễn tốt cả từ hiếm | Tạo nhiều cặp huấn luyện hơn trên mỗi câu, nắm bắt quan hệ tinh | Chậm hơn CBOW nếu cửa sổ $m$ lớn, không xử lý được từ ngoài từ điển (OOV) |
| Embedding theo ngữ cảnh (BERT, GPT) | Bài toán cần phân biệt từ đa nghĩa theo ngữ cảnh câu cụ thể | Mỗi lần xuất hiện có vector động riêng theo ngữ cảnh | Nặng tài nguyên hơn nhiều so với tra bảng tĩnh |

## Lỗi thường gặp

- **Quên chuẩn hóa L2 trước khi tính Cosine Similarity hoặc không loại `{a, b, c}` trong Word Analogy**: Nếu dùng tích vô hướng thô thay cho Cosine, các từ xuất hiện nhiều lần có chuẩn $\Vert v_w \Vert_2$ lớn sẽ luôn chiếm top đầu. Nếu không gán $-\infty$ cho ba từ đầu vào khi tìm `argmax`, kết quả gần như luôn trả về lại $b$ hoặc $c$.
- **Lấy nhầm phân phối đồng đều thay vì lũy thừa $3/4$ khi lấy mẫu âm**: Nếu lấy mẫu âm đồng đều trên từ điển, các từ hiếm bị phạt quá nhiều trong khi các từ rất phổ biến ít bị đẩy ra xa; nếu lấy theo tần suất gốc $f(w)^1$, các từ chức năng chiếm hết suất mẫu âm.
- **Đặt sai kích thước cửa sổ ngữ cảnh $m$**: Cửa sổ nhỏ ($m \in [1, 2]$) học tốt quan hệ cú pháp và các từ có thể thay thế cho nhau (như `"cà_phê"` và `"trà"`), trong khi cửa sổ lớn ($m \in [5, 10]$) nghiêng về chủ đề rộng (như `"cà_phê"` gần `"buổi_sáng"`, `"quán"`).
- **Kỳ vọng Word2Vec giải quyết được từ ngoài từ điển (OOV) hoặc từ đa nghĩa**: Với một từ mới chưa từng xuất hiện khi huấn luyện (hoặc sai chính tả nhẹ), Word2Vec thuần không có vector; vấn đề OOV được cải thiện nhờ subword ở FastText và BPE/WordPiece (`nlp-09`), còn vấn đề đa nghĩa đòi hỏi kiến trúc có ngữ cảnh động như RNN/Attention hoặc Transformer (`nlp-10`).
- **Tách từ tiếng Việt bằng khoảng trắng đơn thuần trước khi huấn luyện**: Nếu để rời `"cà"`, `"phê"`, `"học"`, `"máy"`, mô hình học nhầm ngữ cảnh của từng âm tiết rời rạc thay vì khái niệm nguyên vẹn `"cà_phê"` hay `"học_máy"`.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình cài đặt ba hàm `build_skipgram_pairs`, `sgns_loss_and_grads` và `analogy_top_k` bằng NumPy trong phần bài tập bên dưới.

## Tóm tắt

- Word Embeddings nén biểu diễn từ rời rạc từ không gian one-hot $\lvert V \rvert$ chiều thành vector đặc $d$ chiều dựa trên giả thuyết phân bố từ ngữ cảnh.
- CBOW dự đoán từ trung tâm từ trung bình vector các từ xung quanh, còn Skip-gram dùng từ trung tâm để dự đoán từng từ ngữ cảnh xung quanh.
- Negative Sampling (SGNS) thay mẫu số Softmax $O(\lvert V \rvert)$ bằng $k + 1$ bài toán phân loại nhị phân tương đương `BCEWithLogitsLoss`, kết hợp phân phối nhiễu $P_n(w) \propto f(w)^{3/4}$.
- Dù mở khóa khả năng đo tương đồng Cosine và suy luận tuyến tính `v_b - v_a + v_c`, Word2Vec chỉ gán một vector tĩnh cho mỗi từ nên không phân biệt được nghĩa khác nhau của từ đa nghĩa trong từng câu cụ thể.

## Tài liệu tham khảo

- Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed., nguồn `slp3`), Chương 6: *Vector Semantics and Embeddings*, Mục 6.1 đến 6.8 tại https://web.stanford.edu/~jurafsky/slp3/.
- Aston Zhang, Zachary C. Lipton, Mu Li & Alexander J. Smola, *Dive into Deep Learning* (nguồn `d2l`), Chương 15: *Natural Language Processing: Pretraining*, Mục 15.1 (*Word Embedding: word2vec*) và 15.2 (*Approximate Training*) tại https://d2l.ai/.
