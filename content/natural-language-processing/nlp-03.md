---
id: nlp-03
slug: traditional-text-classification
course: natural-language-processing
order: 3
title: Phân loại văn bản truyền thống
englishTitle: Traditional Text Classification
difficulty: beginner
estimatedMinutes: 12
prerequisites: [nlp-02, ml-06, ml-08, ml-17]
tags: [text-classification, naive-bayes, logistic]
sources: [slp3, sklearn]
playground: null
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**Multinomial Naive Bayes (MNB)** và **Logistic Regression / Linear SVM** là hai họ mô hình tuyến tính chuẩn mực để phân loại văn bản từ vector thưa BoW hoặc TF-IDF.

Chúng giải quyết nhanh các bài toán phân loại cảm xúc phản hồi tiếng Việt, lọc thư rác và gắn nhãn chủ đề trên CPU khi dữ liệu từ vài trăm đến vài chục nghìn mẫu.

![So sánh quy trình phân loại văn bản truyền thống giữa Multinomial Naive Bayes và Logistic Regression](/diagrams/nlp-03.svg)

**Quan sát hình:** Văn bản tách từ thành vector thưa $\lvert V \rvert$ chiều (từ ngoài từ vựng như `"nhưng"` bị bỏ qua), rồi chia hai nhánh: MNB đếm tần suất theo lớp kèm làm mịn $\alpha$ trong không gian log, còn Logistic Regression tối ưu đồng thời ma trận trọng số $W$ theo Cross-Entropy có phạt L2.

**Công thức quan trọng nhất:** Điểm log-xác suất hậu nghiệm của lớp $c$ trong MNB giúp tránh tràn số dưới:

$$\ell_c(x) = \ln \hat{P}(c) + \sum_{v \in V} x_v \ln \hat{P}(v \mid c)$$

Mỗi từ cộng trực tiếp trọng số vào từng lớp, nên cả MNB lẫn mô hình tuyến tính đều dễ diễn giải từ khóa.

**Khi nào nên sử dụng:** Luôn gộp bước vector hóa vào `Pipeline` khớp trên tập train để tránh rò rỉ dữ liệu, và thêm `ngram_range=(1, 2)` để bắt cụm phủ định tiếng Việt như `"không tốt"`.

| Mô hình | Cơ chế học | Thế mạnh chính | Lưu ý |
| --- | --- | --- | --- |
| **MNB** | Sinh, đếm một lượt | Cực nhanh khi ít mẫu | Giả định các từ độc lập |
| **LogReg** | Phân biệt, Cross-Entropy + L2 | Xác suất tốt, dễ giải thích | Cần chỉnh tham số `C` |
| **Linear SVM** | Tối đa hóa lề thưa | Macro-F1 cao với TF-IDF | Không xuất xác suất trực tiếp |

**Ví dụ đơn giản:** Câu `"giao nhanh nhưng lỗi"` (`|V| = 8`, bỏ qua `"nhưng"`) cho xác suất MNB khớp nhau giữa code tự viết và scikit-learn: $P(0 \mid d) = 0.60$, $P(1 \mid d) = 0.40$. Trên tập phản hồi tiếng Việt (`112` train, `38` test), `TF-IDF + LinearSVC (1,2-gram)` đạt `Macro-F1 = 0.9465`, vượt `LogReg` (`0.8927`) và `MNB` (`0.8682`).

<!-- tier:core -->
## Mô hình sinh và mô hình phân biệt trên không gian thưa

Nối tiếp biểu diễn BoW/TF-IDF ở `nlp-02`, Cross-Entropy và điều chuẩn L2 của Logistic Regression ở `ml-06`, giả định độc lập Naive Bayes ở `ml-08` và đánh giá Macro-F1 ở `ml-17`, ta xây dựng bộ phân loại văn bản hoàn chỉnh trên dữ liệu có số chiều $\lvert V \rvert$ lên tới hàng chục nghìn nhưng chỉ vài chục phần tử khác `0` mỗi câu.

| Tiêu chí | Multinomial Naive Bayes | Logistic Regression đa lớp | Linear SVM (`LinearSVC`) |
| --- | --- | --- | --- |
| Bản chất | Mô hình sinh (Generative) | Mô hình phân biệt (Discriminative) | Mô hình phân biệt tìm biên cực đại |
| Cách học tham số | Công thức đóng kín (1 lượt đếm) | Tối ưu lồi Cross-Entropy + L2 | Tối ưu Hinge Loss bình phương + L2 |
| Xử lý từ tương quan | Nhân dồn xác suất, dễ đẩy sát `0`/`1` | Chia sẻ trọng số giữa từ đồng nghĩa | Chia sẻ trọng số, ít nhạy nhiễu |
| Xác suất hậu nghiệm | Có, nhưng thường quá tự tin | Hiệu chỉnh xác suất tin cậy nhất | Không trực tiếp xuất xác suất |
| Khi nào nên chọn | Tập dữ liệu nhỏ, cần chạy cực nhanh | Dữ liệu vừa/lớn, cần xác suất & ngưỡng | Dữ liệu vừa/lớn, chỉ cần nhãn chuẩn |

Ngoài việc chọn mô hình, mở rộng sang `ngram_range=(1, 2)` đưa cặp từ liền kề (bigram) thành đặc trưng độc lập. Nhờ đó, cụm `"không tốt"` hoặc `"bị lỗi"` nhận trọng số riêng thay vì bị từ `"tốt"` đơn lẻ kéo sang lớp tích cực.

## Công thức Multinomial Naive Bayes và Softmax Regression

Với tập huấn luyện gồm $n$ văn bản thuộc $K \ge 2$ lớp và bộ từ vựng $V$ kích thước $\lvert V \rvert$, mỗi văn bản là vector đặc trưng không âm $x \in \mathbb{R}_{\ge 0}^{\lvert V \rvert}$.

**1. Multinomial Naive Bayes trong không gian log:** Xác suất tiên nghiệm của lớp $c$ là $\hat{P}(c) = n_c / n$ (với $n_c \ge 1$). Xác suất có điều kiện của từ $v \in V$ khi biết lớp $c$ dùng tham số làm mịn Laplace ($\alpha = 1$) hoặc Lidstone ($\alpha > 0$) để tránh xác suất `0`:

$$
\hat{P}(v \mid c) = \frac{\text{count}(v, c) + \alpha}{\sum_{v' \in V} \text{count}(v', c) + \alpha |V|}
$$

Để tránh tràn số dưới khi nhân nhiều xác suất nhỏ, ta cộng trong không gian logarit tự nhiên và khôi phục xác suất hậu nghiệm bằng thủ thuật **Log-Sum-Exp** (với $m = \max_k \ell_k(x)$):

$$
\ell_c(x) = \ln \hat{P}(c) + \sum_{v \in V} x_v \ln \hat{P}(v \mid c), \qquad \hat{P}(y = c \mid x) = \frac{\exp(\ell_c(x) - m)}{\sum_{k=0}^{K-1} \exp(\ell_k(x) - m)}
$$

**2. Logistic Regression đa lớp (Softmax Regression):** Dùng ma trận trọng số $W \in \mathbb{R}^{K \times \lvert V \rvert}$ và bias $b \in \mathbb{R}^K$, chuẩn hóa logits $z_c = W_c^\top x + b_c$ qua Softmax rồi tối ưu Cross-Entropy cộng điều chuẩn L2 lên $W$ (siêu tham số `C` càng nhỏ thì phạt càng mạnh):

$$
\hat{p}_c = \frac{\exp(W_c^\top x + b_c)}{\sum_{k=0}^{K-1} \exp(W_k^\top x + b_k)}, \qquad J(W, b) = -\frac{1}{n} \sum_{i=1}^{n} \sum_{c=0}^{K-1} \mathbb{I}(y^{(i)} = c) \ln \hat{p}_c^{(i)} + \frac{1}{2n C_{\text{reg}}} \|W\|_F^2
$$

**Ví dụ tính bằng tay:** Xét 4 câu huấn luyện thuộc 2 lớp (`1`: Tích cực gồm `"giao nhanh hàng tốt"`, `"hàng đẹp giao tốt"`; `0`: Tiêu cực gồm `"giao chậm hàng lỗi"`, `"hàng tệ giao lỗi"`). Bộ từ vựng theo thứ tự chữ cái là `["chậm", "giao", "hàng", "lỗi", "nhanh", "tệ", "tốt", "đẹp"]` ($\lvert V \rvert = 8$). Có $n_0 = 2, n_1 = 2$ nên $\hat{P}(0) = \hat{P}(1) = 0.5$. Tổng lượt từ trong mỗi lớp đều là $4 + 4 = 8$, nên mẫu số Laplace ($\alpha = 1$) bằng $8 + 1 \times 8 = 16$:
- Ở lớp `1`: `giao` xuất hiện 2 lần ($\hat{P} = \frac{3}{16}$), `nhanh` 1 lần ($\frac{2}{16}$), `lỗi` 0 lần ($\frac{1}{16}$).
- Ở lớp `0`: `giao` xuất hiện 2 lần ($\frac{3}{16}$), `nhanh` 0 lần ($\frac{1}{16}$), `lỗi` 2 lần ($\frac{3}{16}$).

Xét câu kiểm tra `"giao nhanh nhưng lỗi"`: từ `"nhưng"` nằm ngoài từ vựng $V$ (OOV) nên bị bỏ qua, chỉ còn `giao`, `nhanh`, `lỗi`. Tính điểm log cho hai lớp:
- $\ell_1 = \ln(0.5) + \ln(3/16) + \ln(2/16) + \ln(1/16) = \ln(0.5 \times 6/4096) \approx -7.219155$.
- $\ell_0 = \ln(0.5) + \ln(3/16) + \ln(1/16) + \ln(3/16) = \ln(0.5 \times 9/4096) \approx -6.813690$.
- Chuẩn hóa bằng Log-Sum-Exp với $m = \ell_0$: $\exp(\ell_0 - m) = 1.0$ và $\exp(\ell_1 - m) = \exp(\ln(3/4.5)) = 2/3$. Chia cho tổng $1 + 2/3 = 5/3$ cho ra xác suất hậu nghiệm $\hat{P}(y = 0 \mid d) = 0.600000$ và $\hat{P}(y = 1 \mid d) = 0.400000$. Từ `"lỗi"` nghiêng hẳn về lớp Tiêu cực đã thắng `"nhanh"` ở lớp Tích cực, còn `"giao"` xuất hiện đều ở cả hai lớp nên tự triệt tiêu khi so hiệu.

## Code mẫu: Multinomial Naive Bayes trong không gian log

Đoạn trích từ `examples/natural-language-processing/nlp-03.py` cài đặt lớp `MultinomialNaiveBayesScratch` với làm mịn $\alpha$ và chuẩn hóa Log-Sum-Exp ổn định số học:

```python
def logsumexp_rows(logits: np.ndarray) -> np.ndarray:
    max_val = np.max(logits, axis=1, keepdims=True)
    return max_val + np.log(np.sum(np.exp(logits - max_val), axis=1, keepdims=True))

class MultinomialNaiveBayesScratch:
    def fit(self, X: np.ndarray, y: np.ndarray) -> MultinomialNaiveBayesScratch:
        classes, counts = np.unique(y, return_counts=True)
        self.classes_ = classes
        self.class_log_prior_ = np.log(counts / len(y))
        feature_counts = np.array([np.sum(X[y == cls], axis=0) for cls in classes])
        smoothed = feature_counts + self.alpha
        self.feature_log_prob_ = np.log(smoothed) - np.log(np.sum(smoothed, axis=1, keepdims=True))
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        joint_log = X @ self.feature_log_prob_.T + self.class_log_prior_
        return joint_log - logsumexp_rows(joint_log)
```

- **Khớp tuyệt đối với `scikit-learn`:** Trên ví dụ 4 câu ($\lvert V \rvert = 8$), cả bản tự cài đặt lẫn `MultinomialNB(alpha=1.0)` đều trả về chính xác `P(0|d)=0.600000, P(1|d)=0.400000`.
- **Thực nghiệm trên 150 câu phản hồi (`112` train, `38` test):** `Count + MNB (1-gram)` đạt `Accuracy=0.8684, Macro-F1=0.8682`; `TF-IDF + MNB (1,2-gram)` (`alpha=0.5`) đạt `0.8158` do vector chuẩn hóa L2 có tổng nhỏ dễ bị làm mịn quá mức; `TF-IDF + LogReg (1,2-gram)` đạt `0.8947` (`Macro-F1=0.8927`) và `TF-IDF + LinearSVC (1,2-gram)` đạt `0.9474` (`Macro-F1=0.9465`).
- **Diễn giải trọng số và phân tích lỗi:** Trọng số cao nhất của `LogReg` lộ rõ từ khóa đặc trưng (`kém +1.164`, `bình thường +1.134`, `rất +1.981`), nhưng câu `"âm thanh rè nghe rất tệ không đáng tiền mua"` bị đoán nhầm sang `Tích cực` vì từ `"rất"` mang trọng số dương quá lớn (`+1.981`).

## Quy trình Pipeline và lỗi thường gặp

Một quy trình phân loại văn bản truyền thống an toàn gồm năm bước:
1. **Chia tập phân tầng trước khi tách từ:** Gọi `train_test_split(..., stratify=y)` để giữ nguyên tỷ lệ lớp giữa tập huấn luyện và tập kiểm thử.
2. **Đóng gói Vectorizer và bộ phân loại trong `Pipeline`:** Gói `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` cùng bộ phân loại để từ điển và vector IDF luôn chỉ khớp trên tập huấn luyện của từng fold khi chạy Cross-Validation.
3. **Chạy mốc nền Naive Bayes:** Thử `MultinomialNB` trước để kiểm chứng tín hiệu dữ liệu và lấy mốc Macro-F1 trong vài mili-giây.
4. **Nâng cấp sang mô hình phân biệt:** Tinh chỉnh `C` của `LogisticRegression` hoặc `LinearSVC` trên tập validation để khai thác bigram phủ định và chia sẻ trọng số giữa các từ đồng nghĩa.
5. **Đọc ma trận nhầm lẫn và phân tích lỗi:** Kiểm tra các từ có trọng số cao nhất mỗi lớp để phát hiện học vẹt từ nhiễu và xem lại từng câu đoán sai.

Năm lỗi cần tránh trong thực tế: (1) khớp `TfidfVectorizer` trước khi chia train/test gây rò rỉ dữ liệu; (2) dùng mặc định `alpha=1.0` cho `MultinomialNB` trên TF-IDF đã chuẩn hóa L2 (vì tổng hàng nhỏ quanh `2`-`4` nên dễ bị làm mịn quá mức, cần hạ `alpha` xuống `0.1`-`0.5` hoặc dùng `ComplementNB`); (3) giữ `token_pattern` mặc định `r"(?u)\b\w\w+\b"` làm rơi từ 1 ký tự tiếng Việt; (4) nhân trực tiếp xác suất thay vì cộng trong không gian log; (5) chỉ đánh giá bằng Accuracy trên dữ liệu lệch lớp thay vì Macro-F1.

## Kiến thức cần nhớ

- **Multinomial Naive Bayes** (mô hình sinh) học đóng kín chỉ qua một lượt đếm với làm mịn $\alpha > 0$, phù hợp dữ liệu nhỏ nhưng hay đẩy xác suất quá sát `0`/`1` do giả định độc lập.
- **Logistic Regression** và **Linear SVM** (mô hình phân biệt) tối ưu đồng thời toàn bộ trọng số trên Cross-Entropy hoặc Hinge Loss có điều chuẩn L2, chia sẻ trọng số tốt hơn khi dữ liệu đủ lớn.
- Mọi cài đặt Naive Bayes thực tế phải cộng trong không gian log và chuẩn hóa bằng **Log-Sum-Exp** để tránh tràn số dưới, đồng thời bỏ qua từ OOV khi suy luận.
- Đóng gói `TfidfVectorizer(ngram_range=(1, 2))` trong `Pipeline` giúp nắm bắt cụm từ phủ định cục bộ, loại trừ rò rỉ dữ liệu và đánh giá đúng bằng Macro-F1.

<!-- tier:deep -->
## Đào sâu: Tương đương tuyến tính của Naive Bayes và ổn định Log-Sum-Exp

Dù xuất phát từ hai triết lý trái ngược, nếu viết lại log điểm số của Multinomial Naive Bayes dưới dạng tích vô hướng:

$$
\ell_c(x) = \big(w_c^{\text{NB}}\big)^\top x + b_c^{\text{NB}}, \qquad w_{c, v}^{\text{NB}} = \ln \hat{P}(v \mid c), \qquad b_c^{\text{NB}} = \ln \hat{P}(c)
$$

ta thấy cả Multinomial Naive Bayes lẫn Logistic Regression đều phân loại bằng **siêu phẳng tuyến tính** trên cùng không gian đặc trưng $x \in \mathbb{R}^{\lvert V \rvert}$. Khác biệt nằm ở định lý kinh điển về cặp mô hình sinh và phân biệt (Ng & Jordan, 2001): vì MNB ước lượng từng tọa độ $w_{c, v}^{\text{NB}}$ độc lập nhau qua đếm tần suất, nó có phương sai ước lượng thấp và hội tụ nhanh ở cỡ mẫu rất nhỏ ($n$ nhỏ), nhưng khi có tương quan mạnh giữa các từ, giả định độc lập tạo ra độ chệch hệ thống và đếm lặp trọng số. Ngược lại, Logistic Regression tối ưu trực tiếp xác suất có điều kiện $P(y \mid x)$ nên đạt sai số tiệm cận thấp hơn khi dữ liệu lớn, nhưng cần điều chuẩn L2 (`C`) để kiểm soát phương sai trên $\lvert V \rvert$ chiều thưa.

Về mặt số học, phép tính tổng hàm mũ trực tiếp $\sum_k \exp(\ell_k)$ dễ tràn số dưới về `0.0` (khi $\ell_k < -745$ trong `float64`) hoặc tràn số trên thành `inf`. Bằng cách rút $m = \max_k \ell_k$, ta có đồng nhất thức:

$$
\ln \sum_{k=0}^{K-1} e^{\ell_k} = m + \ln \sum_{k=0}^{K-1} e^{\ell_k - m}
$$

Vì $\ell_k - m \le 0$ với mọi $k$ và tồn tại ít nhất một lớp có $\ell_{k^*} - m = 0 \implies e^0 = 1$, tổng trong dấu logarit luôn nằm trong $[1, K]$, bảo đảm không bao giờ tràn số trên hay chia cho `0`.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (3rd ed. draft, nguồn `slp3`) của Daniel Jurafsky và James H. Martin, Chương 4 (*Naive Bayes, Text Classification, and Sentiment*) và Chương 5 (*Logistic Regression*) tại https://web.stanford.edu/~jurafsky/slp3/.
- Tài liệu chính thức *scikit-learn User Guide* (nguồn `sklearn`), mục *Working With Text Data*, *Naive Bayes* và *Logistic Regression* tại https://scikit-learn.org/stable/modules/naive_bayes.html.
