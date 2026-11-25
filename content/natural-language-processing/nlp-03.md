---
id: nlp-03
slug: traditional-text-classification
course: natural-language-processing
order: 3
title: Phân loại văn bản truyền thống
englishTitle: Traditional Text Classification
difficulty: beginner
estimatedMinutes: 25
prerequisites: [nlp-02, ml-06, ml-08, ml-17]
tags: [text-classification, naive-bayes, logistic]
sources: [slp3, sklearn]
playground: null
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững quy trình phân loại văn bản truyền thống từ vector thưa đến mô hình hoàn chỉnh và biết cách lựa chọn, diễn giải các thuật toán nền tảng:

1. Hiểu vì sao các mô hình xác suất rời rạc và tuyến tính như Multinomial Naive Bayes, Logistic Regression và Linear SVM lại đặc biệt hiệu quả trên không gian đặc trưng Bag of Words và TF-IDF nhiều chiều nhưng rất thưa.
2. Phân biệt rõ bản chất **mô hình sinh** (generative) của Multinomial Naive Bayes và **mô hình phân biệt** (discriminative) của Logistic Regression đa lớp thông qua công thức tính điểm và giả định độc lập.
3. Tính được bằng tay xác suất hậu nghiệm của Multinomial Naive Bayes có làm mịn Laplace, hiểu cách xử lý từ ngoài từ vựng (OOV) và tính ổn định số học bằng thủ thuật Log-Sum-Exp.
4. Xây dựng được `Pipeline` phân loại văn bản tiếng Việt trong `scikit-learn` không bị rò rỉ dữ liệu, sử dụng unigram kết hợp bigram để xử lý phủ định cục bộ, trích xuất từ khóa trọng số cao và thực hiện phân tích lỗi trên ma trận nhầm lẫn.

## Kiến thức cần biết

Bài học kết nối trực tiếp ba bài nền tảng trước đó:

- Cách biểu diễn văn bản thành vector đếm Bag of Words, ma trận TF-IDF và đặc trưng N-gram từ bài `nlp-02`.
- Hàm mất mát Cross-Entropy, điều chuẩn L2 và ranh giới quyết định tuyến tính của Hồi quy Logistic từ bài `ml-06`.
- Định lý Bayes, giả định độc lập có điều kiện và biến thể Multinomial Naive Bayes từ bài `ml-08`.

## Bài toán cần giải quyết

Trong các hệ thống phần mềm thực tế, phân loại văn bản xuất hiện ở rất nhiều bài toán quen thuộc: tự động gán nhãn đánh giá sản phẩm thành Tích cực, Trung lập hay Tiêu cực, lọc thư rác, phân loại tin tức theo chuyên mục, hoặc định tuyến phiếu yêu cầu hỗ trợ kỹ thuật về đúng bộ phận phụ trách.

Khi đưa văn bản qua `CountVectorizer` hoặc `TfidfVectorizer` đã học ở bài `nlp-02`, mỗi văn bản trở thành một vector đặc trưng có số chiều bằng kích thước từ vựng $\lvert V \rvert$, thường từ vài nghìn đến hàng trăm nghìn chiều. Tuy nhiên, một bình luận ngắn chỉ chứa khoảng `10` đến `30` từ khác `0`, tạo nên **ma trận thưa** (sparse matrix) với hơn `99%` phần tử bằng `0`. Hơn nữa, ngôn ngữ thực tế luôn phát sinh những từ mới chưa từng xuất hiện trong tập huấn luyện, gọi là từ ngoài từ vựng (OOV). Nếu áp dụng cây quyết định sâu hoặc KNN trực tiếp lên không gian hàng chục nghìn chiều thưa này, mô hình sẽ chậm, tốn bộ nhớ và dễ quá khớp vào các từ xuất hiện ngẫu nhiên. Ta cần những mô hình khai thác tốt cấu trúc thưa, huấn luyện nhanh và ít bị nhiễu bởi số chiều lớn.

## Ý tưởng cốt lõi

Trong NLP truyền thống, hai họ mô hình kinh điển giải quyết bài toán này theo hai hướng tiếp cận trái ngược nhưng đều quy về quy tắc ra quyết định tuyến tính trên đặc trưng từ vựng:

- **Multinomial Naive Bayes (Mô hình sinh)**: Mô hình học riêng phân phối xác suất xuất hiện của từng từ trong từng lớp $P(v \mid c)$ và xác suất tiên nghiệm của mỗi lớp $P(c)$. Khi dự đoán một văn bản mới, mô hình dùng định lý Bayes để tính xác suất mỗi lớp đã "sinh ra" tổ hợp từ vựng đó. Điểm mạnh lớn nhất là tốc độ huấn luyện cực nhanh chỉ qua một lượt đếm tần suất và hoạt động ổn định ngay cả khi tập dữ liệu huấn luyện nhỏ. Tuy nhiên, giả định các từ xuất hiện độc lập có điều kiện khiến xác suất dự đoán thường bị đẩy quá sát về `0` hoặc `1` khi nhiều từ tương quan cùng xuất hiện.
- **Logistic Regression đa lớp và Linear SVM (Mô hình phân biệt)**: Thay vì mô hình hóa cách dữ liệu được sinh ra, Logistic Regression học trực tiếp ma trận trọng số $W$ để tách ranh giới giữa các lớp sao cho hàm mất mát Cross-Entropy cộng điều chuẩn L2 đạt cực tiểu. Vì không giả định các từ độc lập với nhau, nếu hai từ đồng nghĩa hoặc hay đi cặp cùng xuất hiện, mô hình phân biệt sẽ tự động chia sẻ trọng số giữa chúng thay vì nhân dồn xác suất. Do đó, khi có đủ dữ liệu, Logistic Regression và Linear SVM thường cho độ chính xác và độ hiệu chỉnh xác suất (probability calibration) tốt hơn.

Bên cạnh việc chọn mô hình, biểu diễn đặc trưng quyết định rất lớn đến chất lượng phân loại. Chỉ dùng từ đơn lẻ (unigram) khiến mô hình không phân biệt được sự khác nhau giữa `"tốt"` và `"không tốt"`. Khi mở rộng sang `ngram_range=(1, 2)` để đưa thêm cặp hai từ liên tiếp (bigram) vào từ vựng, cụm `"không tốt"` trở thành một đặc trưng độc lập có thể nhận trọng số âm, giúp mô hình tuyến tính xử lý được cấu trúc phủ định cục bộ ngay cả khi không có mạng nơ-ron.

![So sánh quy trình phân loại văn bản truyền thống giữa Multinomial Naive Bayes và Logistic Regression](/diagrams/nlp-03.svg)

## Công thức toán học

Xét tập dữ liệu gồm $n$ văn bản thuộc $K \ge 2$ lớp trong tập nhãn $\mathcal{C} = \{0, 1, \dots, K - 1\}$. Sau bước vector hóa dựa trên bộ từ vựng $V$ kích thước $\lvert V \rvert$, mỗi văn bản được biểu diễn bằng vector đặc trưng không âm $x \in \mathbb{R}_{\ge 0}^{\lvert V \rvert}$, trong đó thành phần $x_v$ là số lần xuất hiện của từ (hoặc N-gram) $v \in V$ trong văn bản đó (đối với BoW) hoặc trọng số TF-IDF của $v$.

### 1. Multinomial Naive Bayes trong không gian log

Với tập huấn luyện có $n_c$ văn bản thuộc lớp $c$, xác suất tiên nghiệm của lớp $c$ được ước lượng theo tần suất:

$$
\hat{P}(c) = \frac{n_c}{n}
$$

Trong đó $n = \sum_{c=0}^{K-1} n_c$ là tổng số văn bản huấn luyện và giả sử mỗi lớp đều có ít nhất một mẫu ($n_c \ge 1$ với mọi $c \in \mathcal{C}$). Để ước lượng xác suất có điều kiện của từ $v \in V$ khi biết văn bản thuộc lớp $c$, ta cộng thêm tham số làm mịn Laplace hoặc Lidstone $\alpha > 0$ vào tử số và $\alpha \lvert V \rvert$ vào mẫu số:

$$
\hat{P}(v \mid c) = \frac{\text{count}(v, c) + \alpha}{\sum_{v' \in V} \text{count}(v', c) + \alpha |V|}
$$

Trong đó:
- $\text{count}(v, c) = \sum_{i: y^{(i)} = c} x_v^{(i)}$ là tổng tần suất (hoặc tổng trọng số) của đặc trưng $v$ trên toàn bộ các văn bản thuộc lớp $c$.
- $\sum_{v' \in V} \text{count}(v', c)$ là tổng độ dài quy đổi theo từ vựng của mọi văn bản thuộc lớp $c$.
- $\lvert V \rvert$ là kích thước bộ từ vựng chỉ thu thập từ tập huấn luyện.
- $\alpha > 0$ là siêu tham số làm mịn (mặc định $\alpha = 1.0$, gọi là làm mịn Laplace; khi $0 < \alpha < 1$ thường gọi là làm mịn Lidstone). Nếu không có $\alpha > 0$, chỉ cần một từ xuất hiện trong văn bản kiểm tra nhưng vắng mặt ở lớp $c$ ($\text{count}(v, c) = 0$) sẽ làm $\hat{P}(v \mid c) = 0$, kéo toàn bộ tích xác suất của lớp $c$ về `0`.

Khi suy luận cho một văn bản mới $x$, mọi từ ngoài từ vựng $V$ (OOV) đều bị bỏ qua vì mô hình không có thống kê cho chúng. Để tránh tràn số dưới khi nhân nhiều xác suất nhỏ, ta tính điểm log hợp lý đồng thời cho từng lớp $c$ trong không gian logarit tự nhiên ($\ln$):

$$
\ell_c(x) = \ln \hat{P}(c) + \sum_{v \in V} x_v \ln \hat{P}(v \mid c)
$$

Nhãn dự đoán là $\hat{y} = \arg\max_{c \in \mathcal{C}} \ell_c(x)$. Để khôi phục phân phối xác suất hậu nghiệm $\hat{P}(y = c \mid x)$ có tổng bằng `1` mà vẫn ổn định số học, ta trừ đi $m = \max_{k \in \mathcal{C}} \ell_k(x)$ trước khi lấy hàm mũ (thủ thuật Log-Sum-Exp):

$$
\hat{P}(y = c \mid x) = \frac{\exp\big(\ell_c(x) - m\big)}{\sum_{k=0}^{K-1} \exp\big(\ell_k(x) - m\big)}
$$

### 2. Logistic Regression đa lớp (Softmax Regression) và điều chuẩn L2

Với bài toán $K$ lớp, Logistic Regression đa lớp dùng ma trận trọng số $W \in \mathbb{R}^{K \times \lvert V \rvert}$ (hàng $W_c \in \mathbb{R}^{\lvert V \rvert}$ ứng với lớp $c$) và vector hệ số chặn $b \in \mathbb{R}^K$. Đầu tiên, mô hình tính vector điểm số thô (logits) $z = Wx + b \in \mathbb{R}^K$, sau đó chuẩn hóa qua hàm Softmax:

$$
\hat{p}_c = P(y = c \mid x) = \frac{\exp(W_c^\top x + b_c)}{\sum_{k=0}^{K-1} \exp(W_k^\top x + b_k)}
$$

Tham số $(W, b)$ được học bằng cách cực tiểu hóa hàm mất mát Cross-Entropy đa lớp cộng điều chuẩn L2 lên ma trận trọng số $W$ (không phạt $b$):

$$
J(W, b) = -\frac{1}{n} \sum_{i=1}^{n} \sum_{c=0}^{K-1} \mathbb{I}(y^{(i)} = c) \ln \hat{p}_c^{(i)} + \frac{1}{2n C_{\text{reg}}} \|W\|_F^2
$$

Trong đó:
- $\mathbb{I}(y^{(i)} = c)$ bằng `1` nếu nhãn thật của văn bản thứ $i$ là lớp $c$, ngược lại bằng `0`.
- $\lVert W \rVert_F^2 = \sum_{c=0}^{K-1} \sum_{v=1}^{\lvert V \rvert} W_{c, v}^2$ là chuẩn Frobenius bình phương của ma trận trọng số.
- $C_{\text{reg}} > 0$ là siêu tham số `C` trong `scikit-learn`, tỷ lệ nghịch với cường độ phạt L2. Giảm `C` xuống giúp kiềm chế trọng số của những từ hiếm xuất hiện, giảm quá khớp trên tập văn bản nhỏ có $\lvert V \rvert$ lớn.

### 3. Hai mô hình dưới góc nhìn ranh giới tuyến tính

Nếu viết lại biểu thức log điểm số của Multinomial Naive Bayes dưới dạng tích vô hướng của vector trọng số $w_c^{\text{NB}} \in \mathbb{R}^{\lvert V \rvert}$ và $x$:

$$
\ell_c(x) = \big(w_c^{\text{NB}}\big)^\top x + b_c^{\text{NB}}, \qquad w_{c, v}^{\text{NB}} = \ln \hat{P}(v \mid c), \qquad b_c^{\text{NB}} = \ln \hat{P}(c)
$$

Ta thấy một kết quả rất thú vị: cả Multinomial Naive Bayes lẫn Logistic Regression đều phân loại dựa trên **hàm tuyến tính** theo vector đặc trưng $x$. Sự khác biệt không nằm ở dạng hàm dự đoán, mà ở **cách ước lượng trọng số**: Naive Bayes ước lượng từng trọng số theo thống kê đếm độc lập có công thức đóng kín, còn Logistic Regression tối ưu đồng thời toàn bộ $(W, b)$ trên hàm mục tiêu lồi để cực đại hóa xác suất hậu nghiệm có điều kiện.

## Ví dụ tính bằng tay

Xét tập huấn luyện gồm $n = 4$ bình luận tiếng Việt ngắn cho bài toán phân loại $K = 2$ lớp (`0`: Tiêu cực, `1`: Tích cực):

- Mẫu 1 (nhãn `1`): `"giao nhanh hàng tốt"`
- Mẫu 2 (nhãn `1`): `"hàng đẹp giao tốt"`
- Mẫu 3 (nhãn `0`): `"giao chậm hàng lỗi"`
- Mẫu 4 (nhãn `0`): `"hàng tệ giao lỗi"`

Từ tập huấn luyện, ta thu được bộ từ vựng $V$ gồm $\lvert V \rvert = 8$ từ theo thứ tự chữ cái: `["chậm", "giao", "hàng", "lỗi", "nhanh", "tệ", "tốt", "đẹp"]`.

**Bước 1: Đếm tần suất từ và ước lượng tham số Multinomial Naive Bayes ($\alpha = 1.0$).**

- Xác suất tiên nghiệm: có $n_0 = 2$ mẫu lớp `0` và $n_1 = 2$ mẫu lớp `1`, nên $\hat{P}(0) = \hat{P}(1) = \frac{2}{4} = 0.5$.
- Tổng số lượt từ trong lớp `1` là $4 + 4 = 8$, trong lớp `0` cũng là $4 + 4 = 8$. Vì $\lvert V \rvert = 8$ và $\alpha = 1.0$, mẫu số làm mịn Laplace của cả hai lớp đều là $8 + 1 \times 8 = 16$.
- Bảng đếm tần suất và xác suất có điều kiện cho các từ liên quan:
  - Lớp `1`: `giao` (`2` lần $\rightarrow \frac{3}{16}$), `nhanh` (`1` lần $\rightarrow \frac{2}{16}$), `lỗi` (`0` lần $\rightarrow \frac{1}{16}$).
  - Lớp `0`: `giao` (`2` lần $\rightarrow \frac{3}{16}$), `nhanh` (`0` lần $\rightarrow \frac{1}{16}$), `lỗi` (`2` lần $\rightarrow \frac{3}{16}$).

**Bước 2: Suy luận trên câu kiểm tra $d_{\text{test}}$ = `"giao nhanh nhưng lỗi"`.**

Từ `"nhưng"` không có trong từ vựng $V$ (OOV) nên bị bỏ qua. Vector đếm trên $V$ chỉ còn ba từ có mặt một lần là `giao`, `nhanh` và `lỗi`. Tính điểm log không chuẩn hóa cho hai lớp (dùng logarit tự nhiên $\ln$):

$$
\ell_1 = \ln(0.5) + \ln\left(\frac{3}{16}\right) + \ln\left(\frac{2}{16}\right) + \ln\left(\frac{1}{16}\right) = \ln\left(0.5 \times \frac{6}{4096}\right) \approx -7.219155
$$

$$
\ell_0 = \ln(0.5) + \ln\left(\frac{3}{16}\right) + \ln\left(\frac{1}{16}\right) + \ln\left(\frac{3}{16}\right) = \ln\left(0.5 \times \frac{9}{4096}\right) \approx -6.813690
$$

**Bước 3: Chuẩn hóa xác suất hậu nghiệm bằng Log-Sum-Exp.**

Lấy $m = \max(\ell_0, \ell_1) = \ell_0$:

$$
\exp(\ell_0 - m) = 1.0, \qquad \exp(\ell_1 - m) = \exp\big(\ln(3/4.5)\big) = \frac{2}{3}
$$

Suy ra tổng chuẩn hóa bằng $1 + \frac{2}{3} = \frac{5}{3}$, từ đó thu được xác suất hậu nghiệm chính xác:

$$
\hat{P}(y = 0 \mid d_{\text{test}}) = \frac{1}{5/3} = 0.600000, \qquad \hat{P}(y = 1 \mid d_{\text{test}}) = \frac{2/3}{5/3} = 0.400000
$$

Mô hình dự đoán nhãn `0` (Tiêu cực) vì sự xuất hiện của từ `"lỗi"` có tần suất cao ở lớp `0` đã lấn át từ `"nhanh"` ở lớp `1`, trong khi từ `"giao"` xuất hiện đều ở cả hai lớp nên không làm nghiêng cán cân.

## Các bước hoạt động

Quy trình chuẩn để xây dựng một bộ phân loại văn bản truyền thống đáng tin cậy gồm năm bước:

1. **Chia tập dữ liệu phân tầng trước khi tách từ**: Gọi `train_test_split(..., stratify=y)` để giữ nguyên tỷ lệ các lớp giữa tập huấn luyện và tập kiểm tra. Tuyệt đối không khớp `CountVectorizer` hay `TfidfVectorizer` trước bước chia dữ liệu.
2. **Đóng gói Vectorizer và mô hình trong `Pipeline`**: Kết hợp tiền xử lý tách từ, lọc n-gram (`ngram_range=(1, 2)`), chuẩn hóa tần suất (`sublinear_tf=True`) và bộ phân loại (`MultinomialNB`, `LogisticRegression` hoặc `LinearSVC`) vào cùng một `Pipeline`. Nhờ vậy, khi chạy Cross-Validation hoặc dự đoán văn bản mới, từ vựng và trọng số IDF luôn chỉ được học từ tập huấn luyện của từng fold.
3. **Huấn luyện mô hình nền (Baseline) nhanh với Naive Bayes**: Dùng `MultinomialNB` trước để kiểm tra xem dữ liệu có tín hiệu phân biệt rõ hay không và lấy mốc Macro-F1 ban đầu chỉ trong vài mili-giây.
4. **Nâng cấp sang mô hình phân biệt có điều chuẩn**: Thử nghiệm `LogisticRegression` (tinh chỉnh `C`) hoặc `LinearSVC` trên đặc trưng TF-IDF `(1, 2)`-gram để khai thác tốt các cụm từ phủ định và chia sẻ trọng số giữa các từ tương quan.
5. **Đánh giá đa chỉ số, diễn giải trọng số và phân tích lỗi**: Ngoài Accuracy, luôn kiểm tra Macro-F1 (đặc biệt khi các lớp mất cân bằng), đọc ma trận nhầm lẫn, kiểm tra các từ có trọng số cao nhất ở mỗi lớp để phát hiện học vẹt từ nhiễu, và đọc trực tiếp các câu bị dự đoán sai để quyết định bước cải tiến tiếp theo.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-03.py` cài đặt đầy đủ từ đầu và đối chiếu với `scikit-learn` qua ba đoạn mã:

- **Đoạn `scratch_mnb`**: Cài đặt hàm `logsumexp_rows` và lớp `MultinomialNaiveBayesScratch(alpha=1.0)` lưu trữ `class_log_prior_` và `feature_log_prob_` hoàn toàn trong không gian log. Khi chạy hàm `verify_hand_example()` trên 4 câu huấn luyện và câu kiểm tra `"giao nhanh nhưng lỗi"`, chương trình ghi nhận $\lvert V \rvert = 8$, từ `"nhưng"` bị bỏ qua, `X_test = [0, 1, 0, 1, 1, 0, 0, 0]`, và cả bản tự cài đặt lẫn `sklearn.naive_bayes.MultinomialNB(alpha=1.0)` đều cho kết quả trùng khớp tuyệt đối: `P(0|d)=0.600000, P(1|d)=0.400000`.
- **Đoạn `dataset_pipeline`**: Khởi tạo tập dữ liệu `150` câu phản hồi khách hàng tiếng Việt cân bằng trên 3 lớp (`Tiêu cực`, `Trung lập`, `Tích cực`, mỗi lớp `50` câu), chia phân tầng thành `112` câu huấn luyện và `38` câu kiểm tra (`SEED = 42`), rồi đóng gói bốn `Pipeline` khác nhau gồm `Count + MNB (1-gram)`, `TF-IDF + MNB (1,2-gram)`, `TF-IDF + LogReg (1,2-gram)` và `TF-IDF + LinearSVC (1,2-gram)`.
- **Đoạn `comparison_interpret`**: Thực nghiệm cho thấy `Count + MNB (1-gram)` đạt `Accuracy=0.8684, Macro-F1=0.8682`; khi chuyển sang `TF-IDF + MNB (1,2-gram)` với `alpha=0.5`, hiệu năng giảm nhẹ xuống `Accuracy=0.8158, Macro-F1=0.8164` vì vector TF-IDF đã chuẩn hóa L2 có tổng trọng số nhỏ hơn nhiều so với đếm nguyên nên dễ bị làm mịn quá mức. Trong khi đó, hai mô hình phân biệt vượt trội hơn hẳn: `TF-IDF + LogReg (1,2-gram)` đạt `Accuracy=0.8947, Macro-F1=0.8927` và `TF-IDF + LinearSVC (1,2-gram)` đạt `Accuracy=0.9474, Macro-F1=0.9465`. Khi trích xuất top 5 từ khóa trọng số cao nhất của `LogisticRegression`, lớp `Tiêu cực` nổi bật với `kém (+1.164)`, `hỏng (+1.146)`, `lỗi (+1.144)`, `bị lỗi (+0.795)`; lớp `Trung lập` gắn với `bình (+1.381)`, `bình thường (+1.134)`; lớp `Tích cực` gắn với `rất (+1.981)`, `cực (+0.799)`, `nhanh (+0.766)`. Lưu ý rằng vì bộ dữ liệu mẫu tách theo âm tiết khoảng trắng chứ chưa nối gạch dưới, `ngram_range=(1, 2)` đồng thời giúp khôi phục các từ ghép hai âm tiết tiếng Việt thành đặc trưng bigram như `bình thường` hay `bị lỗi`. Đáng chú ý, phân tích lỗi chỉ ra câu `"âm thanh rè nghe rất tệ không đáng tiền mua"` bị `LogReg` đoán nhầm từ `Tiêu cực` sang `Tích cực` vì từ `"rất"` mang trọng số dương quá lớn (`+1.981`) trong các câu khen ở tập huấn luyện, cho thấy hạn chế của mô hình tuyến tính khi thiếu ngữ cảnh sâu.

## Khi nào nên sử dụng?

Các mô hình phân loại văn bản truyền thống vẫn là lựa chọn rất thực tế trong sản xuất phần mềm và luôn nên chạy làm mô hình nền trước khi đầu tư vào mô hình ngôn ngữ lớn:

- **Nên dùng Multinomial Naive Bayes khi**: Tập dữ liệu huấn luyện nhỏ, cần thời gian huấn luyện và suy luận tính bằng mili-giây trên CPU, hoặc cần cập nhật liên tục mô hình khi có thêm dữ liệu mới nhờ phép cộng tần suất đơn giản (`partial_fit`).
- **Nên dùng Logistic Regression hoặc Linear SVM trên TF-IDF khi**: Dữ liệu có kích thước vừa đến lớn (hàng nghìn đến hàng trăm nghìn văn bản), có nhiều từ khóa tương quan mạnh, cần độ chính xác phân loại cao hơn và cần diễn giải trực tiếp trọng số từng n-gram. Trong đó, ưu tiên `LogisticRegression` khi cần xác suất dự đoán tin cậy để chọn ngưỡng quyết định, và ưu tiên `LinearSVC` khi chỉ cần nhãn phân loại với biên tách tối ưu.
- **Không nên chỉ dựa vào mô hình Bag-of-N-grams tuyến tính khi**: Bài toán đòi hỏi hiểu ngữ nghĩa phụ thuộc ngữ cảnh xa, câu có nhiều cấu trúc đảo nghĩa phức tạp (châm biếm, khen chê đan xen trong cùng một đoạn văn dài), hoặc văn bản kiểm tra chứa quá nhiều từ đồng nghĩa mới chưa từng gặp trong tập huấn luyện. Những trường hợp đó là động lực để chuyển sang Word Embeddings và mô hình Transformer ở các bài học tiếp theo.

## Lỗi thường gặp

- **Khớp `TfidfVectorizer` trước khi chia train/test**: Gọi `fit_transform` trên toàn bộ tập văn bản rồi mới tách dữ liệu khiến thông tin từ vựng và giá trị IDF của tập kiểm tra rò rỉ vào quá trình huấn luyện. Luôn gói vectorizer vào `Pipeline`.
- **Áp dụng giá trị `alpha` quá lớn cho `MultinomialNB` trên đặc trưng TF-IDF**: Vì các hàng TF-IDF đã chuẩn hóa L2 có tổng giá trị nhỏ (thường quanh `2` đến `4` thay vì tổng số từ), dùng mặc định `alpha=1.0` đôi khi làm mịn quá mạnh và kéo xác suất về đều. Cần thử tinh chỉnh `alpha` nhỏ hơn (ví dụ `0.1` đến `0.5`) hoặc dùng `ComplementNB` cho dữ liệu mất cân bằng.
- **Dùng `token_pattern` mặc định của `scikit-learn` một cách máy móc cho tiếng Việt**: Mẫu mặc định `r"(?u)\b\w\w+\b"` bỏ qua mọi từ chỉ có `1` ký tự (như `"ý"`, `"ở"` hoặc các ký hiệu ngắn nếu tách không chuẩn) và không ghép các từ ghép tiếng Việt đa âm tiết (`"học_máy"`, `"bảo_hành"`). Cần kiểm tra kỹ đầu ra `get_feature_names_out()` thay vì coi bộ tách từ là hộp đen.
- **Nhầm lẫn giữa xác suất thô và log-likelihood khi tự cài đặt Naive Bayes**: Nhân trực tiếp hàng trăm xác suất nhỏ hơn `1` gây tràn số dưới thành `0.0`, khiến phép chia chuẩn hóa tạo ra `NaN`. Mọi phép cộng dồn đều phải thực hiện trong không gian log và chỉ chuyển về xác suất qua Log-Sum-Exp.
- **Đánh giá hiệu năng chỉ bằng Accuracy trên dữ liệu lệch lớp**: Nếu `90%` bình luận là tích cực, một mô hình đoán bừa luôn ra lớp tích cực vẫn đạt `90%` Accuracy. Luôn dùng Macro-F1 và xem ma trận nhầm lẫn từng lớp.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình cài đặt hàm `train_and_predict_mnb(X_train, y_train, X_test, alpha=1.0)` sử dụng tính toán trong không gian log và chuẩn hóa Log-Sum-Exp ở phần bài tập bên dưới.

## Tóm tắt

- Không gian đặc trưng BoW và TF-IDF của văn bản có số chiều $\lvert V \rvert$ lớn nhưng rất thưa; hai họ mô hình truyền thống hiệu quả nhất là **Multinomial Naive Bayes** (mô hình sinh) và **Logistic Regression / Linear SVM** (mô hình phân biệt).
- Cả Multinomial Naive Bayes và Logistic Regression đều ra quyết định theo dạng tuyến tính $w_c^\top x + b_c$, nhưng Naive Bayes ước lượng đóng kín từng từ độc lập với làm mịn $\alpha > 0$, còn Logistic Regression tối ưu đồng thời toàn bộ trọng số qua Cross-Entropy có điều chuẩn L2.
- Mọi cài đặt Naive Bayes thực tế cần tính trong không gian log và dùng thủ thuật Log-Sum-Exp để tránh tràn số dưới, đồng thời loại bỏ hoàn toàn từ ngoài từ vựng OOV ở bước suy luận.
- Kết hợp `TfidfVectorizer(ngram_range=(1, 2))` với `LogisticRegression` hoặc `LinearSVC` trong `Pipeline` giúp nắm bắt cụm từ phủ định cục bộ, tránh rò rỉ dữ liệu và cho phép diễn giải trực quan các từ khóa quyết định của từng lớp.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (3rd ed. draft, nguồn `slp3`) của Daniel Jurafsky và James H. Martin, Chương 4 (*Naive Bayes, Text Classification, and Sentiment*) và Chương 5 (*Logistic Regression*) tại https://web.stanford.edu/~jurafsky/slp3/.
- Tài liệu chính thức *scikit-learn User Guide* (nguồn `sklearn`), mục *Working With Text Data*, *Naive Bayes* và *Logistic Regression* tại https://scikit-learn.org/stable/modules/naive_bayes.html.
