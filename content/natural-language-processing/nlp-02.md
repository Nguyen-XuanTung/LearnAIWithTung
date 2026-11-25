---
id: nlp-02
slug: bag-of-words-tfidf
course: natural-language-processing
order: 2
title: Bag of Words và TF-IDF
englishTitle: Bag of Words and TF-IDF
difficulty: beginner
estimatedMinutes: 25
prerequisites: [nlp-01, fnd-04, ml-02]
tags: [bow, tfidf, cosine-similarity]
sources: [slp3, sklearn]
playground: tfidf-explorer
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững cách chuyển đổi các văn bản tiếng Việt có độ dài bất kỳ thành các vector số học cố định chiều để phục vụ bài toán tìm kiếm và phân loại:

1. Biểu diễn tập văn bản dưới dạng ma trận từ-tài liệu bằng mô hình **Bag of Words** (BoW) và hiểu rõ bản chất ma trận thưa (sparse matrix) trong bộ nhớ.
2. Nắm chắc trực giác và công thức toán học của trọng số **TF-IDF**, phân biệt sự khác nhau giữa công thức chuẩn sách giáo khoa và công thức làm mịn mặc định `smooth_idf=True` trong `scikit-learn`.
3. Áp dụng chuẩn hóa $\ell_2$ và **Cosine Similarity** để đo mức độ tương đồng giữa hai văn bản hoặc giữa câu truy vấn và kho tài liệu một cách bất biến theo độ dài văn bản.
4. Nhận diện rõ các giới hạn cốt lõi của BoW và TF-IDF (bỏ qua thứ tự từ, không nắm được đồng nghĩa ngữ nghĩa, nhạy cảm với từ lặp nhiều lần) và cách khắc phục bước đầu bằng N-gram hoặc `sublinear_tf`.

## Kiến thức cần biết

Bài học kết nối trực tiếp hai mạch kiến thức nền tảng từ `nlp-01` và `fnd-04`:

- **Từ bài `nlp-01` (Biểu diễn và tiền xử lý văn bản tiếng Việt)**: Cách chuẩn hóa Unicode NFC, chuyển chữ thường, loại bỏ nhiễu và tách từ ghép tiếng Việt thành danh sách token có nghĩa (ví dụ `học_máy`, `dữ_liệu`, `tìm_kiếm`) thay vì cắt ngây thơ theo khoảng trắng.
- **Từ bài `fnd-04` (Đại số tuyến tính)**: Không gian vector $\mathbb{R}^d$, chuẩn Euclidean $\ell_2$ ($\lVert u \rVert_2$), phép tích vô hướng $u^\top v$ và góc giữa hai vector trong không gian nhiều chiều.

## Bài toán cần giải quyết

Các thuật toán học máy cổ điển như Hồi quy Logistic, Naive Bayes hay công cụ tìm kiếm văn bản đều yêu cầu đầu vào là các vector số thực có cùng số chiều $d$. Trong khi đó, dữ liệu văn bản thô lại là những chuỗi ký tự có độ dài rất khác nhau: một câu truy vấn chỉ có vài từ, còn một bài báo kỹ thuật có thể dài hàng nghìn từ.

Nếu ta chỉ đếm thô số lần xuất hiện của từng từ trong văn bản để lập thành vector, hai vấn đề nghiêm trọng lập tức nảy sinh:

- **Từ phổ biến lấn át từ khóa chuyên môn**: Những từ chức năng xuất hiện ở hầu hết mọi văn bản (như `và`, `là`, `của`, hoặc từ chủ đề chung `học_máy` trong một kho toàn tài liệu AI) có tần suất rất cao nhưng lại mang ít thông tin phân biệt giữa các tài liệu với nhau.
- **Sai lệch theo độ dài văn bản**: Nếu ta nhân đôi nội dung của một văn bản ngắn thành một văn bản dài gấp đôi, mọi giá trị đếm từ đều tăng gấp đôi. Khi đo bằng khoảng cách Euclid thông thường, hai bản sao gần như giống hệt nhau về chủ đề lại bị đẩy ra rất xa nhau chỉ vì khác độ dài.

Ta cần một phép biểu diễn vừa giữ được đặc trưng từ vựng, vừa biết hạ thấp trọng số của các từ quá đại trà, đồng thời so sánh văn bản dựa trên hướng phân bố chủ đề thay vì độ dài tuyệt đối.

## Ý tưởng cốt lõi

**Bag of Words (BoW)** coi mỗi văn bản như một chiếc túi chứa các token rời rạc, bỏ qua hoàn toàn ngữ pháp và thứ tự xuất hiện của từ. Trước hết, ta gom toàn bộ token duy nhất xuất hiện trong tập huấn luyện để tạo thành **bộ từ vựng** (vocabulary) $\mathcal{V}$ gồm $V$ phần tử, mỗi token tương ứng với một cột cố định. Một văn bản bất kỳ được ánh xạ thành một vector $V$ chiều ghi nhận số lần xuất hiện của từng token.

Để giải quyết nhược điểm từ phổ biến lấn át, **TF-IDF** (Term Frequency - Inverse Document Frequency) điều chỉnh mỗi ô đếm theo tích của hai thành phần:

- **Term Frequency (TF)** đo mức độ xuất hiện cục bộ của từ $t$ bên trong chính văn bản $d$: từ xuất hiện càng nhiều trong văn bản đó thì càng có khả năng phản ánh nội dung của nó.
- **Inverse Document Frequency (IDF)** đo mức độ hiếm của từ $t$ trên toàn bộ kho văn bản $\mathcal{D}$: một từ xuất hiện ở hầu hết mọi tài liệu bị coi là ít giá trị phân biệt và bị giảm trọng số mạnh; ngược lại, từ chỉ xuất hiện ở vài tài liệu đặc thù được khuếch đại trọng số.

Cuối cùng, khi chuẩn hóa mọi vector TF-IDF về độ dài đơn vị ($\ell_2$ norm bằng $1$) và dùng **Cosine Similarity**, phép so sánh hai văn bản chỉ phụ thuộc vào góc lệch giữa hai vector trong không gian $\mathbb{R}^V$. Nhờ vậy, một câu truy vấn ngắn và một bài viết dài nói về cùng một chủ đề vẫn cho điểm tương đồng rất cao. Bạn có thể thử trực tiếp trực giác này tại công cụ tương tác `tfidf-explorer` ngay trong bài học.

![Sơ đồ đường ống chuyển văn bản thành vector Bag of Words, tính trọng số TF-IDF chuẩn hóa L2 và đo độ tương đồng Cosine](/diagrams/nlp-02.svg)

## Công thức toán học

### 1. Biểu diễn Bag of Words (BoW)

Cho tập hợp gồm $N$ văn bản $\mathcal{D} = \{d_1, d_2, \dots, d_N\}$ và bộ từ vựng $\mathcal{V} = \{t_1, t_2, \dots, t_V\}$ có kích thước $V = \lvert \mathcal{V} \rvert$. Tần suất thô của từ $t_j$ trong văn bản $d_i$ là:

$$
\text{tf}_{\text{raw}}(t_j, d_i) = \text{count}(t_j, d_i) \in \mathbb{Z}_{\ge 0}
$$

Toàn bộ kho văn bản được biểu diễn thành ma trận đếm $X_{\text{BoW}} \in \mathbb{R}^{N \times V}$, trong đó hàng thứ $i$ là vector $x^{(i)\top}$ với phần tử $x^{(i)}_j = \text{tf}_{\text{raw}}(t_j, d_i)$. Trong thực tế khi $V$ lên tới hàng chục nghìn từ mà mỗi văn bản chỉ chứa vài chục từ, phần lớn phần tử của $X_{\text{BoW}}$ bằng $0$ (ma trận thưa).

### 2. Trọng số TF và IDF

Có nhiều biến thể cho thành phần **TF**:

- **TF tuyến tính** (mặc định trong `TfidfVectorizer` với `sublinear_tf=False`): $\text{tf}(t, d) = \text{count}(t, d)$.
- **TF dưới tuyến tính / logarit** (giảm ảnh hưởng của việc lặp lại một từ quá nhiều lần): trong tài liệu SLP3 thường dùng $1 + \log_{10}(\text{count}(t, d))$ khi $\text{count}(t, d) > 0$ và $0$ nếu bằng $0$; còn `scikit-learn` với `sublinear_tf=True` dùng logarit tự nhiên $\ln$:

$$
\text{tf}_{\text{sub}}(t, d) = \begin{cases} 1 + \ln\big(\text{count}(t, d)\big), & \text{nếu } \text{count}(t, d) > 0 \\ 0, & \text{ngược lại} \end{cases}
$$

Đối với **IDF**, gọi $\text{df}(t) = \lvert \{d \in \mathcal{D} : t \in d\} \rvert$ là số lượng văn bản trong kho có chứa từ $t$ ít nhất một lần ($0 \le \text{df}(t) \le N$). Hai công thức phổ biến nhất là:

- **Công thức chuẩn (SLP3)**:
  $$
  \text{idf}_{\text{std}}(t) = \log_{10}\!\left(\frac{N}{\text{df}(t)}\right)
  $$
  Công thức này rất trực quan nhưng có hai điểm cần lưu ý: nếu một từ xuất hiện trong mọi văn bản ($\text{df}(t) = N$) thì $\text{idf}_{\text{std}}(t) = 0$ (từ đó bị triệt tiêu hoàn toàn), và nếu gặp từ mới chưa từng thấy ($\text{df}(t) = 0$) sẽ gây lỗi chia cho $0$.
- **Công thức làm mịn mặc định của `scikit-learn` (`smooth_idf=True`)**:
  $$
  \text{idf}_{\text{sklearn}}(t) = \ln\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1
  $$
  Việc cộng thêm $1$ vào cả tử số và mẫu số tương đương giả định có thêm một văn bản ảo chứa mọi từ trong từ vựng, giúp tránh chia cho $0$. Hằng số $+1$ ở ngoài đảm bảo ngay cả khi $\text{df}(t) = N$, giá trị IDF vẫn bằng $\ln(1) + 1 = 1 > 0$ nên thông tin của từ đó không bị xóa sạch.

Trọng số TF-IDF chưa chuẩn hóa của từ $t$ trong văn bản $d$ là tích của hai thành phần:

$$
v_{d, j} = \text{tf}(t_j, d) \cdot \text{idf}(t_j)
$$

### 3. Chuẩn hóa $\ell_2$ và Cosine Similarity

Để loại bỏ ảnh hưởng của độ dài văn bản, vector $v_d \in \mathbb{R}^V$ thường được chuẩn hóa theo chuẩn $\ell_2$ (mặc định `norm='l2'`):

$$
\hat{v}_d = \frac{v_d}{\|v_d\|_2} = \frac{v_d}{\sqrt{\sum_{j=1}^V v_{d, j}^2}}
$$

(nếu $v_d$ là vector $0$ thì giữ nguyên là vector $0$).

Độ tương đồng Cosine giữa hai vector bất kỳ $u, v \in \mathbb{R}^V$ khác $0$ đo giá trị cosin của góc $\theta$ giữa chúng:

$$
\cos(u, v) = \frac{u^\top v}{\|u\|_2 \, \|v\|_2} = \frac{\sum_{j=1}^V u_j v_j}{\sqrt{\sum_{j=1}^V u_j^2}\sqrt{\sum_{j=1}^V v_j^2}}
$$

Trong đó:
- Vì các thành phần TF và IDF đều không âm ($u_j, v_j \ge 0$), giá trị $\cos(u, v)$ luôn nằm trong đoạn $[0, 1]$: bằng $1$ khi hai văn bản có phân bố tỷ lệ từ vựng giống hệt nhau ($\theta = 0^\circ$), và bằng $0$ khi không chia sẻ bất kỳ từ chung nào ($\theta = 90^\circ$).
- Khi cả hai vector đã được chuẩn hóa $\ell_2$ ($\lVert \hat{u} \rVert_2 = \lVert \hat{v} \rVert_2 = 1$), Cosine Similarity chính là tích vô hướng đơn giản: $\cos(u, v) = \hat{u}^\top \hat{v}$.

## Ví dụ tính bằng tay

Xét một kho dữ liệu nhỏ gồm $N = 3$ văn bản tiếng Việt đã tách từ ghép bằng dấu gạch dưới:

- $d_1$: `"học_máy dữ_liệu dữ_liệu"`
- $d_2$: `"học_máy mô_hình vector"`
- $d_3$: `"học_máy tìm_kiếm vector"`

Và một câu truy vấn mới $q$: `"tìm_kiếm vector"`.

**Bước 1: Lập từ vựng và ma trận Bag of Words ($N = 3, V = 5$).**
Sắp xếp theo thứ tự bảng chữ cái, ta thu được bộ từ vựng gồm $5$ token:
$\mathcal{V} = [\text{dữ\_liệu},\; \text{học\_máy},\; \text{mô\_hình},\; \text{tìm\_kiếm},\; \text{vector}]$.

Ma trận BoW tương ứng là:

- $x^{(1)} = [2, 1, 0, 0, 0]$
- $x^{(2)} = [0, 1, 1, 0, 1]$
- $x^{(3)} = [0, 1, 0, 1, 1]$

**Bước 2: Tính Document Frequency ($\text{df}$) và $\text{idf}_{\text{sklearn}}$.**
Ta có $\text{df}(\text{học\_máy}) = 3$, $\text{df}(\text{vector}) = 2$, và ba từ còn lại đều có $\text{df} = 1$:

- $\text{idf}(\text{học\_máy}) = \ln\!\left(\frac{1+3}{1+3}\right) + 1 = \ln(1) + 1 = 1.0000$. (Lưu ý nếu dùng công thức chuẩn $\log_{10}(3/3)$, từ này bị triệt tiêu về $0$).
- $\text{idf}(\text{vector}) = \ln\!\left(\frac{4}{3}\right) + 1 \approx 0.2877 + 1 = 1.2877$.
- $\text{idf}(\text{dữ\_liệu}) = \text{idf}(\text{mô\_hình}) = \text{idf}(\text{tìm\_kiếm}) = \ln\!\left(\frac{4}{2}\right) + 1 = \ln(2) + 1 \approx 1.6931$.

Vector IDF là $[1.6931,\; 1.0000,\; 1.6931,\; 1.6931,\; 1.2877]$.

**Bước 3: Nhân $\text{tf} \cdot \text{idf}$ và chuẩn hóa $\ell_2$.**
- Với $d_1$: vector thô là $[2 \times 1.6931,\; 1 \times 1.0,\; 0,\; 0,\; 0] = [3.3863,\; 1.0000,\; 0,\; 0,\; 0]$.
  Chuẩn $\ell_2$ bằng $\sqrt{3.3863^2 + 1.0^2} = \sqrt{12.4670} \approx 3.5309$.
  Chia cho $3.5309$, ta có $\hat{v}_{d_1} \approx [0.9591,\; 0.2832,\; 0,\; 0,\; 0]$.
- Với $d_2$: vector thô $[0,\; 1.0000,\; 1.6931,\; 0,\; 1.2877]$, chuẩn $\ell_2$ bằng $\sqrt{1 + 1.6931^2 + 1.2877^2} \approx 2.3505$.
  Thu được $\hat{v}_{d_2} \approx [0,\; 0.4254,\; 0.7203,\; 0,\; 0.5478]$.
- Với $d_3$: đối xứng với $d_2$ ở hai vị trí cuối, $\hat{v}_{d_3} \approx [0,\; 0.4254,\; 0,\; 0.7203,\; 0.5478]$.

**Bước 4: Vector hóa câu truy vấn $q$ và tính Cosine Similarity.**
Câu truy vấn $q$ có $\text{tf} = [0, 0, 0, 1, 1]$. Dùng lại vector IDF đã học từ kho tài liệu (không tự tính lại IDF trên câu truy vấn), ta có vector thô $[0,\; 0,\; 0,\; 1.6931,\; 1.2877]$ với chuẩn $\ell_2$ bằng $\sqrt{1.6931^2 + 1.2877^2} \approx 2.1272$. Sau khi chuẩn hóa:
$\hat{v}_q \approx [0,\; 0,\; 0,\; 0.7960,\; 0.6053]$.

Vì các vector đều đã có chuẩn đơn vị, điểm tương đồng chỉ cần nhân vô hướng từng phần tử:
- $\cos(q, d_1) = 0$.
- $\cos(q, d_2) = 0.6053 \times 0.5478 \approx 0.3316$.
- $\cos(q, d_3) = 0.7960 \times 0.7203 + 0.6053 \times 0.5478 \approx 0.5734 + 0.3316 = 0.9050$.

Kết quả xếp hạng trả về $d_3$ đứng đầu ($0.9050$), vượt xa $d_2$ ($0.3316$) và $d_1$ ($0.0000$).

## Các bước hoạt động

Để triển khai đường ống BoW / TF-IDF đúng chuẩn trong thực tế và tránh rò rỉ dữ liệu, bạn thực hiện theo năm bước sau:

1. **Tiền xử lý và tách từ nhất quán**: Áp dụng cùng một bộ chuẩn hóa Unicode NFC và tách từ (như kết quả từ bài `nlp-01`) cho cả tập huấn luyện, tập kiểm thử và câu truy vấn mới.
2. **Khớp bộ từ vựng và IDF chỉ trên tập huấn luyện (`fit_transform`)**: Quét tập huấn luyện để chốt danh sách $V$ token (có thể giới hạn bằng `min_df`, `max_df` hoặc `max_features`) và tính vector IDF trên tập huấn luyện.
3. **Biến đổi tập mới bằng thống kê đã học (`transform`)**: Với tập validation, test hoặc câu truy vấn, chỉ dùng `transform` để ánh xạ vào đúng $V$ cột từ vựng cũ và nhân với IDF cũ. Các từ chưa từng gặp (out-of-vocabulary) sẽ bị bỏ qua.
4. **Chuẩn hóa $\ell_2$ và lưu dạng ma trận thưa (CSR)**: Giữ ma trận dưới dạng `scipy.sparse.csr_matrix` để tiết kiệm bộ nhớ RAM khi $V$ lên tới hàng chục nghìn chiều.
5. **Tính tương đồng hoặc đưa vào mô hình tuyến tính**: Dùng tích vô hướng ma trận thưa để xếp hạng truy vấn theo Cosine Similarity, hoặc truyền thẳng ma trận TF-IDF vào các bộ phân loại tuyến tính như `LogisticRegression` hay `MultinomialNB` (nội dung chính của bài `nlp-03`).

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-02.py` chạy hoàn toàn trên CPU với `SEED = 42` và gồm ba phần thực nghiệm kiểm chứng trực tiếp các phép tính trên:

- **Kiểm chứng ví dụ 3 văn bản bằng NumPy và đối chiếu `scikit-learn` (snippet `bow_tfidf_hand_check`)**:
  - Hàm `build_bow_and_tfidf_from_scratch` tự cài đặt bước lập từ vựng, đếm BoW, tính IDF theo công thức làm mịn $\ln((1+N)/(1+\text{df}))+1$ và chuẩn hóa $\ell_2$.
  - Khi so sánh với `CountVectorizer` và `TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", norm="l2", smooth_idf=True)`, kết quả kiểm tra `np.allclose(..., atol=1e-12)` trả về `True` cho cả ma trận BoW, vector IDF (`[1.6931, 1.0, 1.6931, 1.6931, 1.2877]`), ma trận TF-IDF và điểm Cosine (`[0.0, 0.3316, 0.905]`).
- **So sánh Cosine Similarity với khoảng cách Euclid và bộ nhớ ma trận thưa (snippet `cosine_vs_euclidean`)**:
  - Tạo bản sao dài gấp đôi `d1_double = d1 + " " + d1`. Trên BoW thô, khoảng cách Euclid $\lVert d_1 - d_{1\text{ double}} \rVert_2 = 2.2361$ gần bằng khoảng cách với văn bản khác chủ đề $d_2$ ($2.4495$), nhưng Cosine Similarity giữ nguyên bằng `1.0000`.
  - Trên kho 12 tài liệu tiếng Việt thuộc 3 chủ đề (AI/NLP, Cơ sở dữ liệu, Web), ma trận TF-IDF có kích thước `(12, 83)` nhưng chỉ có `102` ô khác `0` (độ thưa `89.76%`). Nhờ cấu trúc CSR, dung lượng lưu trữ giảm từ `7968 bytes` (mảng đặc `float64`) xuống còn `1276 bytes`. Truy vấn `"tìm_kiếm ngữ_nghĩa văn_bản bằng cosine và vector"` xếp hạng chính xác tài liệu về tìm kiếm văn bản lên vị trí số 1 với điểm `0.4493`.
- **Minh họa hạn chế mất thứ tự từ và tác dụng của `sublinear_tf` (snippet `bow_limitations_sublinear`)**:
  - Hai câu trái nghĩa nhau hoàn toàn về trật tự từ (`"mô_hình dự_đoán đúng không hề sai"` và `"mô_hình dự_đoán sai không hề đúng"`) cho Cosine Similarity bằng `1.0000` khi dùng unigram `(1, 1)`. Khi bổ sung bigram `ngram_range=(1, 2)`, điểm tương đồng giảm xuống `0.5745` vì các cặp từ liền kề như `dự_đoán đúng` và `dự_đoán sai` tách ra thành các chiều riêng.
  - Khi một văn bản nhồi nhét từ khóa `python` 20 lần so với văn bản bình thường lặp 2 lần, TF tuyến tính tăng đúng `10.00x`, trong khi `sublinear_tf=True` nén tỷ lệ đó xuống chỉ còn `2.36x` (`3.9957` so với `1.6931`).

## Khi nào nên sử dụng?

Bag of Words và TF-IDF tuy ra đời sớm nhưng vẫn là đường cơ sở (baseline) cực kỳ hữu ích trong công nghiệp nhờ tốc độ nhanh, không cần GPU và dễ giải thích trọng số từng từ:

- **Nên dùng TF-IDF** khi xây dựng bộ phân loại văn bản theo chủ đề, lọc thư rác, hoặc công cụ tìm kiếm theo từ khóa chính xác (như mã sản phẩm, tên riêng, thuật ngữ pháp lý và kỹ thuật) trên tập dữ liệu từ vài trăm đến vài trăm nghìn tài liệu.
- **Cần kết hợp hoặc thay thế bằng mô hình Embedding / Transformer** (sẽ học ở các bài `nlp-05`, `nlp-10`, `nlp-11`) khi bài toán đòi hỏi hiểu ngữ cảnh sâu, phân tích sắc thái phụ thuộc cấu trúc câu phức tạp (ví dụ phủ định lồng nhau) hoặc cần ghép các từ đồng nghĩa hoàn toàn khác mặt chữ (như `ô_tô` và `xe_hơi`).

## Lỗi thường gặp

- **Dùng `token_pattern` mặc định của `scikit-learn` mà quên từ 1 ký tự hoặc dấu gạch nối**: Theo mặc định, `CountVectorizer` và `TfidfVectorizer` dùng `r"(?u)\b\w\w+\b"`, tức bỏ qua mọi từ chỉ có 1 ký tự (như `"ý"`, `"ở"`) và tách tại mọi ký tự không thuộc `\w`. Truyền `token_pattern=r"(?u)\b\w+\b"` sẽ giữ được từ 1 ký tự và dấu gạch dưới (`học_máy`), nhưng vẫn cắt tại dấu gạch nối (`nơ-ron` thành `nơ`, `ron`); nếu văn bản đã tách sẵn bằng khoảng trắng và cần giữ nguyên cả dấu gạch nối, hãy truyền `tokenizer=str.split` (cùng `lowercase=False` nếu cần).
- **Gọi `fit_transform` trên toàn bộ tập dữ liệu trước khi chia train/test**: Đây là lỗi rò rỉ dữ liệu (data leakage) kinh điển. Từ vựng và giá trị IDF của tập huấn luyện vô tình biết trước phân bố từ của tập kiểm thử, làm kết quả đánh giá bị lạc quan giả tạo. Luôn chia tập trước, rồi chỉ `fit_transform` trên train và `transform` trên validation/test.
- **So sánh vector BoW thô bằng khoảng cách Euclid**: Văn bản dài thường có chuẩn $\ell_2$ lớn hơn nhiều so với văn bản ngắn, khiến các văn bản ngắn dễ bị gom nhầm về gần nhau bất kể nội dung. Hãy luôn chuẩn hóa $\ell_2$ hoặc dùng Cosine Similarity.
- **Chuyển ma trận TF-IDF kích thước lớn sang mảng đặc bằng `.toarray()`**: Khi bộ từ vựng $V = 50{,}000$ và có $N = 100{,}000$ văn bản, `.toarray()` ở kiểu `float64` đòi hỏi $100{,}000 \times 50{,}000 \times 8 \approx 40\text{ GB}$ RAM và làm treo chương trình, trong khi giữ nguyên ma trận thưa CSR chỉ tốn vài chục MB.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình trong phần thực hành để cài đặt hai hàm `fit_transform_tfidf` và `rank_documents_cosine` thuần bằng NumPy. Bài làm của bạn cần xử lý chặt chẽ các trường hợp đầu vào không hợp lệ, áp dụng công thức `smooth_idf`, hỗ trợ tùy chọn `sublinear_tf`, chuẩn hóa $\ell_2$ an toàn cho cả vector $0$, và xếp hạng chính xác danh sách tài liệu theo Cosine Similarity.

## Tóm tắt

- **Bag of Words** biểu diễn văn bản thành vector đếm tần suất token theo một bộ từ vựng cố định $\mathcal{V}$, tạo thành ma trận thưa $X \in \mathbb{R}^{N \times V}$ và bỏ qua thứ tự từ.
- **TF-IDF** kết hợp tần suất từ cục bộ ($\text{tf}$) với độ hiếm toàn kho ($\text{idf}$), giúp hạ trọng số các từ xuất hiện đại trà và tôn vinh từ khóa đặc trưng cho tài liệu.
- Công thức mặc định của `scikit-learn` dùng $\text{idf}(t) = \ln\!\left(\frac{1+N}{1+\text{df}(t)}\right) + 1$ kết hợp chuẩn hóa $\ell_2$ để tránh chia cho $0$ và giữ nguyên đóng góp của từ xuất hiện ở mọi văn bản.
- **Cosine Similarity** đo cosin góc giữa hai vector, giúp phép so sánh bất biến theo độ dài văn bản và rút gọn thành tích vô hướng $\hat{u}^\top \hat{v}$ sau khi chuẩn hóa $\ell_2$.
- Để hạn chế điểm mù về thứ tự từ và tình trạng lặp từ khóa quá mức, có thể kết hợp thêm N-gram (`ngram_range=(1, 2)`) và tùy chọn `sublinear_tf=True`.

## Tài liệu tham khảo

- Daniel Jurafsky, James H. Martin (nguồn `slp3`), *Speech and Language Processing* (3rd Edition Web Draft, 2025/2026), Chương 6 (Vector Semantics and Embeddings: Words and Vectors, TF-IDF, Cosine Similarity).
- scikit-learn Developers (nguồn `sklearn`), *scikit-learn User Guide: Text Feature Extraction (`CountVectorizer`, `TfidfVectorizer`, `TfidfTransformer`)* và tài liệu hàm `sklearn.metrics.pairwise.cosine_similarity`.
