---
id: nlp-12
slug: end-to-end-nlp-project
course: natural-language-processing
order: 12
title: "Dự án NLP hoàn chỉnh: Phân loại và tìm kiếm tiếng Việt"
englishTitle: End-to-end NLP Project
difficulty: intermediate
estimatedMinutes: 45
prerequisites: [nlp-03, nlp-09, nlp-11]
tags: [project, vietnamese-nlp, semantic-search]
sources: [slp3, sklearn, pytorch-docs]
playground: null
isSupplementary: false
---

## Mục tiêu bài học

Trong bài tổng kết khóa học Xử lý ngôn ngữ tự nhiên này, bạn sẽ kết nối toàn bộ kiến thức từ tiền xử lý, tách từ, biểu diễn thưa đến embedding ngữ nghĩa để xây dựng một hệ thống hoàn chỉnh cho tiếng Việt chạy trực tiếp trên CPU:

1. Thiết kế được quy trình tiền xử lý tiếng Việt nhất quán gồm chuẩn hóa Unicode `NFC`, tách từ ghép bằng thuật toán Longest Matching và bổ sung đặc trưng subword nhằm giảm tỷ lệ từ ngoài từ vựng (`OOV`).
2. Tổ chức được tập dữ liệu gồm `240` câu tiếng Việt thuộc bốn chủ đề và phân chia `Train / Validation / Test` phân tầng không rò rỉ dữ liệu trước khi khớp bất kỳ bộ biến đổi đặc trưng nào.
3. Huấn luyện, đối chiếu và diễn giải định lượng giữa mô hình nền truyền thống (`TF-IDF + LogisticRegression`) và mô hình mạng nơ-ron gọn nhẹ (`Neural Subword Embedding` dùng hàm mất mát kết hợp Cross-Entropy và Contrastive Cosine).
4. Xây dựng được công cụ tìm kiếm ngữ nghĩa Hybrid kết hợp độ tương đồng cosine giữa vector dày và vector TF-IDF, đánh giá theo `P@1`, `P@3`, `MRR@5`, thực hiện phân tích lỗi thực nghiệm và đóng gói hàm suy luận cho truy vấn tùy biến.

## Kiến thức cần biết

Dự án tích hợp trực tiếp ba mảnh ghép cốt lõi từ các bài học trước trong lộ trình NLP:

- **Phân loại văn bản truyền thống (`nlp-03`)**: Sử dụng `TfidfVectorizer` với cặp unigram-bigram trong `Pipeline` kết hợp `LogisticRegression` có điều chuẩn L2 làm mốc đối chuẩn (`baseline`) nhanh và dễ diễn giải.
- **Biểu diễn từ vựng và subword (`nlp-01`, `nlp-09`)**: Chuẩn hóa dấu thanh tiếng Việt về dạng `NFC`, tách từ ghép đa âm tiết (`học_máy`, `lãi_suất`) và khai thác các mảnh ký tự con để hạn chế sụt giảm hiệu năng khi gặp từ mới.
- **Embedding và tìm kiếm ngữ nghĩa (`nlp-11`)**: Chuẩn hóa vector biểu diễn câu về chuẩn L2 đơn vị, đo độ tương đồng bằng tích vô hướng và sắp xếp thứ hạng tài liệu theo cosine similarity.

## Bài toán cần giải quyết

Giả sử bạn cần xây dựng một trợ lý tra cứu và phân tuyến nội dung tiếng Việt cho một cổng thông tin gồm bốn chuyên mục: `Công nghệ & AI`, `Y tế & Sức khỏe`, `Tài chính & Ngân hàng` và `Giáo dục & Học đường`. Khi người dùng nhập một câu hỏi hoặc một đoạn văn ngắn, hệ thống phải đồng thời làm hai việc: gán đúng nhãn chủ đề kèm độ tin cậy và trả về danh sách các tài liệu liên quan nhất trong kho tri thức.

Nếu chỉ ghép nối các mảnh kỹ thuật rời rạc, hệ thống rất dễ gặp bốn điểm nghẽn thực tế. Thứ nhất, câu truy vấn từ thiết bị macOS hoặc sao chép từ PDF thường chứa bảng mã Unicode `NFD` khiến chuỗi `"Lãi suất"` không khớp với từ điển lưu dạng `NFC`. Thứ hai, nếu chỉ dùng `TF-IDF` thuần túy để tìm kiếm, truy vấn `"Bác sĩ kiểm tra tim và mạch máu cho người già"` sẽ khớp từ khóa rất yếu với câu `"Bác sĩ đo huyết áp và kiểm tra nhịp tim cho bệnh nhân cao tuổi"` vì `"người già"` và `"cao tuổi"`, `"mạch máu"` và `"huyết áp"` khác bề mặt chữ. Thứ ba, nếu huấn luyện một mạng embedding chỉ dựa trên từ đơn lẻ trên tập dữ liệu nhỏ (`160` câu huấn luyện), từ hiếm ở tập kiểm tra lập tức rơi vào `[UNK]`. Thứ tư, không ít dự án mắc lỗi rò rỉ dữ liệu do khớp bộ từ điển trên toàn bộ tập mẫu trước khi chia kiểm thử, tạo ra độ chính xác ảo không tái lập được ngoài thực tế.

## Ý tưởng cốt lõi

Để giải quyết đồng thời bài toán phân loại và tìm kiếm trên dữ liệu tiếng Việt quy mô vừa và chạy nhanh hoàn toàn trên CPU không cần khóa API hay mô hình nặng, kiến trúc của dự án phối hợp hai nhánh biểu diễn bổ trợ lẫn nhau sau lớp tiền xử lý chung:

1. **Lớp tiền xử lý tiếng Việt chuẩn hóa**: Đưa mọi văn bản thô về Unicode `NFC`, hạ chữ thường, loại bỏ dấu câu thừa và dùng thuật toán Longest Matching từ trái sang phải ghép các âm tiết thuộc từ điển cụm từ thành token thống nhất như `trí_tuệ_nhân_tạo`, `huyết_áp`, `lãi_suất`, `học_bổng`.
2. **Nhánh nền thưa (`TF-IDF + LogisticRegression`)**: Biến câu đã tách từ thành vector TF-IDF unigram-bigram. Nhánh này mạnh ở khả năng khớp chính xác từ khóa chuyên ngành hiếm (như `"điện_tâm_đồ"`, `"thư_tín_dụng"`) và cho điểm chuẩn xác rất nhanh.
3. **Nhánh ngữ nghĩa dày (`Neural Subword Embedding`)**: Mở rộng mỗi từ đã tách thành danh sách gồm chính từ ghép đó, các âm tiết thành phần (ví dụ `học_máy` sinh thêm `syl:học`, `syl:máy`) và các mảnh subword 3 ký tự (`sub:<họ`, `sub:học`, `sub:ọc>`). Mạng PyTorch ánh xạ tập token này qua lớp `nn.Embedding`, tính trung bình có mặt nạ, chiếu tuyến tính qua `ReLU` rồi chuẩn hóa L2 thành vector `24` chiều. Khi huấn luyện đồng thời bằng Cross-Entropy (phân loại) và Contrastive Cosine Loss (kéo các câu cùng chủ đề lại gần nhau trên mặt cầu đơn vị), vector `24` chiều học được cấu trúc ngữ nghĩa vượt qua khác biệt bề mặt từ.
4. **Hợp nhất tìm kiếm Hybrid**: Ở bước truy xuất tài liệu, điểm xếp hạng cuối cùng là tổ hợp lồi giữa độ tương đồng cosine từ vector dày `Neural Embedding` và độ tương đồng cosine từ `TF-IDF`, giúp giữ được khả năng hiểu đồng nghĩa của mạng nơ-ron mà không đánh mất độ nhạy từ khóa chính xác của TF-IDF.

![Sơ đồ kiến trúc dự án NLP tiếng Việt: Tiền xử lý NFC và tách từ ghép, hai nhánh TF-IDF và Neural Subword Embedding, phân loại chủ đề và tìm kiếm ngữ nghĩa Hybrid](/diagrams/nlp-12.svg)

## Công thức toán học

Xét tập ngữ liệu gồm $n$ văn bản tiếng Việt thuộc $K = 4$ chủ đề $\mathcal{C} = \{0, 1, 2, 3\}$. Sau bước chuẩn hóa $\phi_{\text{NFC}}$ và tách từ $\operatorname{seg}$, mỗi văn bản $s^{(i)}$ trở thành chuỗi token $w^{(i)} = (w_1, \dots, w_{L_i})$.

### 1. Nhánh nền TF-IDF và Logistic Regression đa lớp

Với từ vựng $V_{\text{tfidf}}$ chỉ học từ tập huấn luyện, văn bản $s$ được biến đổi thành vector thưa chuẩn hóa L2 ký hiệu là $v^{\text{tfidf}} \in \mathbb{R}^{\lvert V_{\text{tfidf}} \rvert}$ (có thành phần theo công thức $\text{sublinear\_tf}$ là $1 + \ln(\text{tf})$ nhân $\text{idf}$). Bộ phân loại tuyến tính với ma trận trọng số $W_{\text{lr}} \in \mathbb{R}^{K \times \lvert V_{\text{tfidf}} \rvert}$ và bias $b_{\text{lr}} \in \mathbb{R}^K$ ước lượng xác suất lớp qua hàm Softmax:

$$
\hat{P}_{\text{lr}}(y = c \mid s) = \frac{\exp\big((W_{\text{lr}} v^{\text{tfidf}} + b_{\text{lr}})_c\big)}{\sum_{k=0}^{K-1} \exp\big((W_{\text{lr}} v^{\text{tfidf}} + b_{\text{lr}})_k\big)}
$$

### 2. Bộ mã hóa Neural Subword Embedding và hàm mất mát kép

Cho chuỗi chỉ số $u = (u_1, \dots, u_T) \in \mathbb{Z}_{\ge 0}^T$ gồm từ ghép, âm tiết bộ phận và subword 3 ký tự đã được đệm `[PAD] = 0` tới độ dài cố định $T$. Với ma trận nhúng $E \in \mathbb{R}^{\lvert V_{\text{sub}} \rvert \times d_e}$ ($d_e = 32$) và mặt nạ vị trí hợp lệ $m_t = \mathbb{I}(u_t \neq 0) \in \{0, 1\}$, mô hình tính vector trung bình có mặt nạ $\bar{e} \in \mathbb{R}^{d_e}$, chiếu qua lớp ẩn kích thước $d_p = 24$ rồi chuẩn hóa L2:

$$
\bar{e} = \frac{\sum_{t=1}^{T} m_t E[u_t]}{\max\big(\sum_{t=1}^{T} m_t,\, 1\big)}, \qquad h = \text{ReLU}(W_p \bar{e} + b_p) \in \mathbb{R}^{d_p}, \qquad \tilde{h} = \frac{h}{\max(\lVert h \rVert_2, \epsilon)}
$$

Trong đó $W_p \in \mathbb{R}^{d_p \times d_e}$, $b_p \in \mathbb{R}^{d_p}$ và $\epsilon = 10^{-12}$ chống chia cho `0`. Đầu phân loại tuyến tính $z = W_{\text{clf}} \tilde{h} + b_{\text{clf}} \in \mathbb{R}^K$ cho xác suất $\hat{p} = \text{softmax}(z)$.

Trên một mini-batch gồm $B$ câu đã chuẩn hóa $\tilde{h}_1, \dots, \tilde{h}_B$ với nhãn $y_1, \dots, y_B$, bên cạnh mất mát phân loại Cross-Entropy $\mathcal{L}_{\text{CE}}$, ta bổ sung hàm mất mát **Supervised Contrastive Cosine** với tham số nhiệt độ $\tau > 0$:

$$
\mathcal{L}_{\text{con}} = -\frac{1}{\lvert \mathcal{A} \rvert} \sum_{i \in \mathcal{A}} \frac{1}{\lvert \mathcal{P}(i) \rvert} \sum_{p \in \mathcal{P}(i)} \ln \frac{\exp\big(\tilde{h}_i^\top \tilde{h}_p / \tau\big)}{\sum_{a \neq i} \exp\big(\tilde{h}_i^\top \tilde{h}_a / \tau\big)}
$$

Trong đó $\mathcal{P}(i) = \{p \neq i : y_p = y_i\}$ là tập các câu cùng chủ đề với câu $i$ trong batch và $\mathcal{A} = \{i : \lvert \mathcal{P}(i) \rvert > 0\}$ (quy ước $\mathcal{L}_{\text{con}} = 0$ nếu $\mathcal{A} = \emptyset$). Tổng hàm mục tiêu huấn luyện là:

$$
\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda \, \mathcal{L}_{\text{con}}, \qquad \lambda = 0.40, \quad \tau = 0.20
$$

Ý nghĩa trực quan của hai số hạng này rất rõ ràng: $\mathcal{L}_{\text{CE}}$ đẩy các lớp tách biệt qua siêu phẳng của đầu phân loại, còn $\mathcal{L}_{\text{con}}$ ép trực tiếp độ tương đồng cosine giữa các câu cùng chủ đề tăng lên và giữa các câu khác chủ đề giảm xuống, tạo ra không gian vector tìm kiếm chất lượng cao.

### 3. Tìm kiếm Hybrid và các thước đo đánh giá

Với truy vấn $q$ và tài liệu $d$ trong kho tri thức, điểm xếp hạng tìm kiếm Hybrid được tính bằng tổ hợp tuyến tính có trọng số $\alpha \in [0, 1]$:

$$
s_{\text{hybrid}}(q, d) = \alpha \, \big(\tilde{h}_q^\top \tilde{h}_d\big) + (1 - \alpha) \, \frac{(v_q^{\text{tfidf}})^\top v_d^{\text{tfidf}}}{\max\big(\lVert v_q^{\text{tfidf}} \rVert_2 \lVert v_d^{\text{tfidf}} \rVert_2,\, \epsilon\big)}
$$

Để đánh giá chất lượng xếp hạng trên tập gồm $M$ truy vấn kiểm thử, ba chỉ số chuẩn được sử dụng:

$$
\text{P@}k = \frac{1}{M} \sum_{q=1}^{M} \frac{1}{k} \sum_{r=1}^{k} \text{rel}_{q, r}, \qquad \text{MRR@}5 = \frac{1}{M} \sum_{q=1}^{M} \frac{1}{\text{rank}_q} \mathbb{I}(\text{rank}_q \le 5)
$$

Trong đó $\text{rel}_{q, r} \in \{0, 1\}$ bằng `1` nếu tài liệu ở hạng $r$ cùng chủ đề với truy vấn $q$, và $\text{rank}_q$ là thứ hạng nhỏ nhất xuất hiện tài liệu đúng chủ đề trong top `5`.

## Ví dụ tính bằng tay

Hãy theo dõi từng bước biến đổi một truy vấn từ dạng văn bản thô đến điểm xếp hạng Hybrid trên hai tài liệu mẫu.

**Bước 1: Chuẩn hóa Unicode `NFC` và tách từ ghép.**

Giả sử người dùng gõ truy vấn `"Lãi suất vay ngân hàng"` ở dạng `NFD` (dấu tách rời, độ dài chuỗi `27` ký tự) trong khi từ điển lưu chuẩn `NFC` (độ dài `22` ký tự). Nếu không chuẩn hóa, `"lãi"` dạng `NFD` khác `"lãi"` dạng `NFC`. Sau khi chạy `unicodedata.normalize("NFC", text).lower()`, chuỗi trở về `"lãi suất vay ngân hàng"`. Thuật toán Longest Matching kiểm tra các cụm `2` âm tiết liên tiếp trong từ điển `COMPOUND_WORDS` và gom lại thành `3` token: `["lãi_suất", "vay", "ngân_hàng"]`.

**Bước 2: Masked Mean Pooling và chuẩn hóa L2 cho câu 3 token.**

Giả sử câu đã mã hóa sang tensor độ dài cố định $T = 4$ có 3 token thật và 1 vị trí đệm: $u = [4, 7, 9, 0]$ (với mặt nạ $m = [1, 1, 1, 0]$). Giả sử bảng embedding cho các vector 2 chiều là $E[4] = [0.6, 0.3]$, $E[7] = [0.3, 0.9]$, $E[9] = [0.9, 0.0]$, còn $E[0] = [0.0, 0.0]$:

$$
\bar{e} = \frac{1 \cdot [0.6, 0.3] + 1 \cdot [0.3, 0.9] + 1 \cdot [0.9, 0.0] + 0 \cdot [0.0, 0.0]}{3} = \frac{[1.8, 1.2]}{3} = [0.6, 0.4]
$$

Giả sử lớp chiếu là ma trận đơn vị $W_p = I_2, b_p = 0$ nên $h = \text{ReLU}([0.6, 0.4]) = [0.6, 0.4]$. Chuẩn L2 của $h$ là $\lVert h \rVert_2 = \sqrt{0.6^2 + 0.4^2} = \sqrt{0.52} \approx 0.7211$, suy ra vector đơn vị $\tilde{h}_q \approx [0.8321, 0.5547]$. Lưu ý rằng nếu chia nhầm mẫu số cho độ dài đã đệm $T = 4$ thay vì $\sum m_t = 3$, vector trung bình sẽ bị co nhỏ bất thường trên các câu ngắn dù hướng vẫn giữ nguyên sau chuẩn hóa L2 trước `ReLU`, nhưng bias $b_p$ trước `ReLU` sẽ hoạt động sai lệch hoàn toàn.

**Bước 3: Tính điểm Hybrid Cosine và xếp hạng.**

Xét hai tài liệu ứng viên $d_0, d_1$ với vector dày giả định $\tilde{h}_q = [1.0, 0.0, 0.0]$, $\tilde{h}_{d_0} = [0.8, 0.6, 0.0]$, $\tilde{h}_{d_1} = [0.6, 0.8, 0.0]$, và độ tương đồng TF-IDF tương ứng là $\cos_{\text{tfidf}}(q, d_0) = 0.0$ (không trùng từ khóa bề mặt) và $\cos_{\text{tfidf}}(q, d_1) = 1.0$ (trùng từ khóa mạnh). Với trọng số $\alpha = 0.6$:

- Nếu chỉ dùng **Dense Embedding**: $s_{\text{dense}}(q, d_0) = 0.8 > s_{\text{dense}}(q, d_1) = 0.6$, xếp $d_0$ đứng đầu.
- Nếu dùng **Hybrid Search**:
  - $s_{\text{hybrid}}(q, d_0) = 0.6 \times 0.8 + 0.4 \times 0.0 = 0.4800$.
  - $s_{\text{hybrid}}(q, d_1) = 0.6 \times 0.6 + 0.4 \times 1.0 = 0.36 + 0.40 = 0.7600$.

Nhờ thành phần TF-IDF thưởng thêm cho tài liệu khớp chính xác từ khóa chuyên ngành, Hybrid đưa $d_1$ lên hạng 1 với điểm `0.7600`.

## Các bước hoạt động

Một dự án NLP hoàn chỉnh từ dữ liệu thô đến hàm phục vụ suy luận cần tuân theo năm bước kỹ thuật chặt chẽ:

1. **Làm sạch và đồng bộ ranh giới từ**: Chuẩn hóa mọi chuỗi đầu vào và bộ dữ liệu về `NFC`, tách từ ghép tiếng Việt bằng Longest Matching, đồng thời xác định danh sách đặc trưng subword nếu dùng mô hình mạng nơ-ron.
2. **Chia tập phân tầng trước khi trích xuất đặc trưng**: Chia dữ liệu theo tỷ lệ `60% / 20% / 20%` hoặc `160 / 40 / 40` với `stratify=labels` và hạt giống cố định `SEED = 42`. Tuyệt đối không khớp `TfidfVectorizer` hay tạo bảng `vocab` trên tập `Val` và `Test`.
3. **Dựng mô hình nền (Baseline) trong `Pipeline`**: Huấn luyện `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` kết hợp `LogisticRegression`, chọn siêu tham số điều chuẩn `C` trên tập Validation theo `Macro-F1`.
4. **Huấn luyện mô hình Neural Subword Embedding và đánh giá song song**: Khớp từ điển từ ghép cùng subword 3 ký tự chỉ trên tập `Train`, tối ưu đồng thời `CrossEntropyLoss` và `Contrastive Cosine Loss`, lưu trọng số ở epoch có `Val Macro-F1` cao nhất, sau đó đối chiếu cả hai mô hình trên tập `Test` (cho tác vụ phân loại) và bộ truy vấn kiểm thử (cho tác vụ tìm kiếm `TF-IDF Cosine`, `Dense Embedding`, `Hybrid`).
5. **Phân tích lỗi và đóng gói giao diện suy luận**: In ma trận nhầm lẫn và toàn bộ câu dự đoán sai để hiểu giới hạn thực sự của từng nhánh, rồi đóng gói lớp trợ lý đầu cuối (`VietnameseNLPAssistant`) nhận chuỗi tiếng Việt bất kỳ và trả về dự đoán kèm top tài liệu phù hợp.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-12.py` cài đặt hoàn chỉnh toàn bộ hệ thống ngoại tuyến trên CPU (`SEED = 42`, chạy hoàn tất phần xử lý và huấn luyện sau bước nạp thư viện trong khoảng `2.8` đến `4.2` giây):

- **Đoạn `preprocessing_segmentation`**: Cài đặt `normalize_vietnamese`, `segment_vietnamese` với bộ `COMPOUND_WORDS` đặc thù cho 4 lĩnh vực (tự động tính `max_ngram` theo cụm từ dài nhất trong từ điển sau khi chuẩn hóa `NFC` và hạ chữ thường), và `extract_word_and_subword_tokens` để tạo biểu diễn kết hợp từ ghép, âm tiết thành phần (`syl:...`) và mảnh 3 ký tự (`sub:...`). Khi thử với câu `"Học máy và xử lý ngôn ngữ tự nhiên cho sinh viên"`, chuỗi chuẩn `NFC` có độ dài `48` trong khi bản `NFD` có độ dài `61` (`nfc == nfd` cho `False`), nhưng qua hàm tách từ đều cho đúng danh sách `['học_máy', 'và', 'xử_lý_ngôn_ngữ_tự_nhiên', 'cho', 'sinh_viên']` (ghép trọn cụm 5 âm tiết).
- **Đoạn `dataset_and_split`**: Khởi tạo bộ dữ liệu nguyên bản gồm `240` câu tiếng Việt thuộc `4` chủ đề cân bằng (`60` câu mỗi lớp), chia phân tầng thành `160` câu `Train`, `40` câu `Val` và `40` câu `Test`. Bộ dữ liệu chủ ý đưa vào một số câu giao thoa giữa hai lĩnh vực (như AI ứng dụng trong bệnh viện hoặc đào tạo tài chính) để kiểm tra khả năng tổng quát hóa thực tế.
- **Đoạn `classification_comparison`**: Huấn luyện và so sánh hai mô hình trên tập `Test` gồm `40` câu (`10` câu mỗi lớp), dùng `token_pattern=r"(?u)\b\w+\b"` cho TF-IDF để không bỏ sót từ tiếng Việt một ký tự (như `"ý"`, `"ở"`) và đóng gói đầu ra bằng `@dataclass`:

| Mô hình phân loại | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Số lỗi trên Test |
| --- | --- | --- | --- | --- |
| `TF-IDF + LogisticRegression` (`C = 0.5`) | `0.8268` | `0.8750` | `0.8768` | `5 / 40` |
| `Neural Subword Embedding` (`epoch 13`, `vocab = 1754`) | `0.8759` | `0.9250` | `0.9261` | `3 / 40` |

Ma trận nhầm lẫn trên `40` câu Test cho thấy `Neural Subword Embedding` đạt `9/10` ở ba lớp `Công nghệ & AI`, `Y tế & Sức khỏe`, `Giáo dục & Học đường` và `10/10` ở lớp `Tài chính & Ngân hàng`, vượt hơn `4.9` điểm `Macro-F1` so với đường nền `TF-IDF + LogReg` vốn bị vướng OOV trên các câu diễn đạt mới.

- **Đoạn `semantic_search_and_error_analysis`**: Dùng `200` câu `Train + Val` làm kho tri thức chỉ mục và `40` câu `Test` làm truy vấn tìm kiếm, sau khi quét trọng số $\alpha \in \{0.45, 0.65, 0.85\}$ trên tập `Val` (truy vấn vào `Train`) để chọn $\alpha = 0.85$. Kết quả benchmark trên `Test` cho thấy khác biệt rất rõ rệt:

| Phương pháp tìm kiếm | P@1 | P@3 | MRR@5 |
| --- | --- | --- | --- |
| `TF-IDF Cosine` | `0.6000` | `0.6333` | `0.7279` |
| `Dense Embedding` | `0.9500` | `0.9000` | `0.9583` |
| `Hybrid (0.85 Dense + 0.15 TF-IDF)` | `0.9500` | `0.9083` | `0.9583` |

Khi hai câu cùng chủ đề dùng hệ từ vựng khác nhau (chỉ có một vài từ chung), `TF-IDF Cosine` chỉ đạt `P@1 = 0.6000` (`MRR@5 = 0.7279`), trong khi `Dense Embedding` đạt `P@1 = 0.9500` và `MRR@5 = 0.9583`, còn `Hybrid` đạt `P@1 = 0.9500`, `MRR@5 = 0.9583` và nhỉnh hơn về `P@3 = 0.9083`. Cần lưu ý một điểm sư phạm quan trọng so với bài `nlp-11`: ở đây hàm mất mát Supervised Contrastive kéo các câu **cùng nhãn chủ đề** lại gần nhau (topic-level clustering) nên thước đo `P@k`/`MRR@5` kiểm tra xem kết quả có đúng chuyên mục hay không, vì thế câu hỏi về tim mạch có thể kéo ra tài liệu y khoa khác trong cùng chủ đề `Y tế & Sức khỏe`; ngược lại, tìm kiếm hỏi-đáp chi tiết ở `nlp-11` tối ưu InfoNCE theo từng cặp `(truy vấn, tài liệu đích)` riêng biệt (fine-grained ranking).

- **Đoạn `inference_pipeline`**: Lớp `VietnameseNLPAssistant` chạy trên 4 truy vấn tự do với $\alpha = 0.85$. Đáng chú ý, truy vấn đầu tiên ở dạng `NFD` (`"Lãi suất vay ngân hàng mua nhà hiện nay"`) vẫn được chuẩn hóa chính xác thành `['lãi_suất', 'vay', 'ngân_hàng', 'mua', 'nhà', 'hiện', 'nay']`, phân loại đúng `Tài chính & Ngân hàng` (`conf = 0.730` ở Neural) và kéo ra hai câu sát nghĩa nhất dù tỷ lệ khớp từ khóa `TF-IDF` chỉ đạt `0.209` và `0.197` (nhờ `dense = 0.993` và `0.994`, cho điểm `hybrid = 0.876` và `0.874`). Tương tự, truy vấn `"Bác sĩ kiểm tra tim và mạch máu cho người già"` truy xuất các tài liệu cùng chủ đề `Y tế & Sức khỏe` với điểm cao (`hybrid = 0.889`), đưa câu `"Bác sĩ đo huyết áp và kiểm tra nhịp tim cho bệnh nhân cao tuổi."` vào Top-2 (`dense = 0.993`, `tfidf = 0.299`).

## Phân tích lỗi và giới hạn hệ thống

Quan sát trực tiếp các mẫu bị phân loại sai trên tập `Test` giúp ta hiểu rõ cơ chế hoạt động bên trong thay vì chỉ nhìn vào con số tổng hợp:

1. **Lỗi giao thoa miền (Domain Overlap)**: Cả hai mô hình `TF-IDF + LogReg` (`conf = 0.323`) và `Neural Subword Embedding` (`conf = 0.731`) đều đoán nhầm câu `"Mô hình học máy hỗ trợ bác sĩ phân tích dữ liệu bệnh án tại bệnh viện."` từ nhãn `Công nghệ & AI` sang `Y tế & Sức khỏe`. Nguyên nhân là trong câu xuất hiện dày đặc các tín hiệu y khoa (`bác_sĩ`, `bệnh_án`, `bệnh_viện`) lấn át cụm `mô_hình`, `học_máy`, và mô hình không phân tích cấu trúc ngữ pháp xem khái niệm nào là chủ thể công nghệ còn khái niệm nào là bối cảnh ứng dụng.
2. **Lỗi lệch từ khóa chuyên ngành đơn lẻ**: Ở mô hình `Neural Embedding`, câu `"Giáo trình nhập môn lập trình hướng dẫn chi tiết kiến thức nền tảng."` (nhãn `Giáo dục & Học đường`) bị kéo sang `Công nghệ & AI` (`conf = 0.591`) vì trọng số của token `lập_trình` trong tập huấn luyện nghiêng mạnh về lớp Công nghệ. Câu `"Tập luyện thể dục đều đặn ba mươi phút mỗi ngày cải thiện giấc ngủ."` thiếu từ khóa bệnh viện/thuốc men nên bị dự đoán với độ tự tin rất thấp (`conf = 0.414`).
3. **Bốn giới hạn kỹ thuật của hệ thống hiện tại**:
   - **Quy mô dữ liệu nhỏ (`240` câu)**: Tập huấn luyện `160` câu chưa đủ bao phủ biến thể ngôn ngữ đời thực, tiếng lóng hoặc các miền văn bản dài nhiều đoạn văn.
   - **Bỏ qua thứ tự từ và phạm vi phủ định**: Phép Mean-Pooling cộng trung bình embedding các token nên không phân biệt được sự đảo nghĩa trong cấu trúc phủ định phức tạp hoặc câu có hai mệnh đề tương phản.
   - **Từ điển tách từ ghép cố định**: Thuật toán Longest Matching chỉ ghép được những cụm từ có trong `COMPOUND_WORDS` và không xử lý được nhập nhằng ranh giới phụ thuộc ngữ cảnh (như `"học sinh học"`).
   - **Thiếu tầng Reranker theo ngữ cảnh sâu**: Hệ thống Bi-Encoder tìm kiếm bằng tích vô hướng cực nhanh nhưng không mô hình hóa tương tác chéo giữa từng cặp token của truy vấn và tài liệu như các bộ Cross-Encoder hay Transformer tiền huấn luyện (`PhoBERT`) trên quy mô lớn.

## Khi nào nên sử dụng?

Bảng dưới đây tóm tắt cách chọn phương án phù hợp khi triển khai bài toán phân loại và tìm kiếm tiếng Việt ngoài thực tế:

| Bối cảnh dự án | Phương án đề xuất | Lý do kỹ thuật |
| --- | --- | --- |
| Dữ liệu rất nhỏ, cần giải thích trọng số từng từ khóa, chạy cực nhẹ trên CPU | `TF-IDF (1, 2)-gram + LogisticRegression` | Dễ kiểm tra từ khóa có trọng số cao, ít siêu tham số và làm đường nền tin cậy. |
| Cần phân loại và tìm kiếm câu đồng nghĩa trên kho vài trăm đến vài chục nghìn câu với độ trễ dưới 1 ms | `Neural Subword Embedding` (hoặc `Hybrid Cosine`) | Subword giảm OOV, Contrastive Cosine gom cụm ngữ nghĩa và Hybrid giữ độ chính xác từ khóa hiếm. |
| Văn bản dài, nhiều cấu trúc phủ định, châm biếm hoặc cần độ chính xác tối đa | Fine-tune mô hình Transformer tiếng Việt tiền huấn luyện (như hướng dẫn ở `nlp-10`, `nlp-11`) | Cơ chế Self-Attention hai chiều nắm bắt trật tự từ, quan hệ ngữ cảnh xa và hiện tượng đa nghĩa. |

## Lỗi thường gặp

- **Quên chuẩn hóa `NFC` trước khi tách từ ghép**: Dữ liệu từ các nguồn khác nhau lẫn `NFD` làm bộ tách từ và `TfidfVectorizer` xem cùng một chữ cái có dấu là hai token khác nhau, làm tăng đột biến tỷ lệ `OOV`.
- **Chỉ đánh giá tìm kiếm bằng từ khóa hoặc chỉ nhìn `Accuracy` phân loại**: Trên dữ liệu thực tế hoặc có từ đồng nghĩa, `TF-IDF` bỏ sót nhiều cặp câu đồng nghĩa dù `Accuracy` phân loại vẫn ổn; cần đo thêm `P@k` và `MRR@k` trên tập truy vấn tách biệt.
- **Lấy nhầm mẫu số khi Mean-Pooling trên chuỗi đã đệm `[PAD]`**: Nếu chia tổng embedding cho độ dài đệm cố định `T` thay vì số token thật $\sum m_t$, giá trị trung bình trước hàm kích hoạt bị thu nhỏ tỷ lệ nghịch với lượng padding.
- **Tối ưu trọng số $\alpha$ của Hybrid Search trực tiếp trên tập Test**: Trọng số $\alpha$ kết hợp giữa Dense và TF-IDF là một siêu tham số, cần chọn trên tập Validation hoặc tập truy vấn phát triển riêng chứ không tinh chỉnh dựa trên Test.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm kiểm tra quy trình tiền xử lý tiếng Việt, nguyên tắc chống rò rỉ dữ liệu, phép tính tìm kiếm Hybrid Cosine và phân tích lỗi, cùng bài tập lập trình cài đặt hai hàm `normalize_and_segment` và `hybrid_semantic_search` ở phần bài tập bên dưới.

## Tóm tắt

- Một hệ thống NLP tiếng Việt hoàn chỉnh bắt đầu từ tầng đồng bộ Unicode `NFC`, tách từ ghép Longest Matching và trích xuất đặc trưng subword để bảo vệ mô hình trước hiện tượng `OOV`.
- Phân chia phân tầng `Train / Val / Test` trước khi khớp `TfidfVectorizer`, từ điển `vocab` hay embedding là nguyên tắc bắt buộc để loại trừ rò rỉ dữ liệu.
- Kết hợp hàm mất mát phân loại Cross-Entropy với Contrastive Cosine Loss trên kiến trúc `Neural Subword Embedding` giúp vượt đường nền `TF-IDF + LogisticRegression` từ `0.8768` lên `0.9261` Macro-F1 và nâng `MRR@5` tìm kiếm từ `0.7279` lên `0.9583`, đồng thời tìm kiếm Hybrid (với $\alpha = 0.85$ chọn trên Validation) đạt `P@1 = 0.9500`, `P@3 = 0.9083` và `MRR@5 = 0.9583`.
- Phân tích lỗi trực tiếp trên các câu bị đoán nhầm giúp nhận diện rõ giới hạn của mô hình túi từ và Mean-Pooling trước câu giao thoa miền hoặc cấu trúc cú pháp phức tạp, tạo cơ sở nâng cấp lên kiến trúc Transformer tiền huấn luyện khi quy mô bài toán tăng lên.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (bản nháp web ấn bản thứ 3, nguồn `slp3`) của Daniel Jurafsky và James H. Martin, các chương về biểu diễn vector, phân loại văn bản và ngữ nghĩa vector tại https://web.stanford.edu/~jurafsky/slp3/.
- Tài liệu chính thức *scikit-learn User Guide* (nguồn `sklearn`), mục *Working With Text Data*, *TfidfVectorizer* và *Pipeline* tại https://scikit-learn.org/stable/tutorial/text_analytics/working_with_text_data.html.
- Tài liệu chính thức *PyTorch Documentation* (nguồn `pytorch-docs`), mục `torch.nn.Embedding` và `torch.nn.functional.normalize` tại https://docs.pytorch.org/docs/stable/nn.html.
