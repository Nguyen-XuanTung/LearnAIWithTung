---
id: nlp-03
title: "Text Classification và Sentiment Analysis: Truyền thống vs Hiện đại"
format: lecture
---

## Một con số 100% đáng ngờ

Cần phân loại đánh giá thành chê (0) và khen (1). Ghép TF-IDF với Logistic Regression, chia ngẫu nhiên 300 dòng của `product_reviews_vi.csv` thành tập học và tập kiểm tra: đúng 100%, ở cả 50 cách chia.

```figure
/images/fig/nlp/nlp-eval-splits.png | Độ chính xác khi chia ngẫu nhiên trên 300 dòng và khi chia theo câu
caption: Cột cam: chia ngẫu nhiên trên 300 dòng, cả 50 lần đều đúng hết. Cột lam: chia 28 câu khác nhau thành 21 câu học và 7 câu kiểm tra, 200 cách chia; số câu đúng trải từ 1/7 tới 6/7, hay gặp nhất là 4/7. Tính bằng các hàm naive_split_scores và grouped_split_scores của ví dụ.
```

300 dòng chỉ có 28 câu khác nhau. Chia ngẫu nhiên thì 24/28 câu có mặt ở cả hai tập, nên mô hình chỉ cần nhớ câu. Chia theo câu, để mỗi câu chỉ ở một bên, mới đo được khả năng đoán câu chưa gặp.

## Đánh giá khi chỉ có 28 câu

Với 7 câu kiểm tra, mỗi câu là 14 điểm phần trăm, và kết quả nhảy theo cách chia. Khi dữ liệu nhỏ như vậy, để riêng lần lượt từng câu (leave-one-out): học trên 27 câu, đoán câu còn lại, lặp 28 lần.

```output
Để riêng từng câu (leave-one-out):
  luôn đoán lớp đông  16/28
  MultinomialNB       19/28
  LogisticRegression  16/28
  LinearSVC           16/28
```

Trong 28 câu có 16 câu khen, nên luôn đoán "khen" đã được 16/28. Logistic Regression và LinearSVC không hơn mốc đó; MultinomialNB hơn 3 câu. Đó là những con số trung thực, khác hẳn 100%.

## Mô hình học được gì

Logistic Regression cho mỗi đặc trưng một hệ số: âm kéo về chê, dương kéo về khen. Học trên cả 28 câu rồi xem các hệ số lớn nhất:

```figure
/images/fig/nlp/nlp-lr-weights.png | Sáu đặc trưng kéo mạnh nhất về mỗi nhãn
caption: loi, bi, cham đúng là từ chê. Nhưng ho (từ đồng hồ và hỗ trợ), chan (chắc chắn, êm chân) và dung hai (ba câu chê cùng mẫu dùng hai ngày) chỉ là dấu vết của 28 câu này. Tính bằng hàm top_weights của ví dụ.
```

Đọc hệ số là cách nhanh nhất để biết mô hình học ý nghĩa hay học thuộc mẫu câu của tập dữ liệu.

## Tính tay điểm của một câu

Điểm của câu là tổng giá trị TF-IDF nhân hệ số, cộng hệ số chặn $b$:

$$
s = b + \sum_t x_t w_t
$$

$$
p(y = 1) = \sigma(s) = \frac{1}{1 + e^{-s}}
$$

Câu tự viết "giao hang nhanh nhung san pham ben trong bi loi nang", nhãn đúng là chê:

```output
loi    0.298 x -0.441 = -0.131
bi     0.322 x -0.405 = -0.130
trong  0.322 x  0.288 =  0.093
ben    0.396 x  0.143 =  0.057
7 đặc trưng còn lại: 0.140
Tổng 0.028, cộng b 0.208: 0.235
Xác suất khen: 0.559
Không có trong từ điển: nhung, nang
```

"loi" và "bi" kéo về chê được $-0{,}261$. Nhưng "trong" kéo về khen chỉ vì các câu khen "am thanh trong tre", "giao hang trong ngay"; cộng "ben", "giao hang", "nhanh" và $b$, điểm thành 0,235, đoán là khen. "nhung" (nhưng) không có trong 28 câu nên đóng góp 0: mô hình không biết vế sau "nhưng" mới là ý chính.

## Khi nào dùng: TF-IDF hay mô hình pretrained

- TF-IDF với mô hình tuyến tính: làm đầu tiên. Chạy nhanh trên CPU, hệ số đọc được, đủ tốt khi từ khóa quyết định nhãn và có nhiều câu có nhãn.
- Mô hình pretrained như PhoBERT hay XLM-R, tinh chỉnh trên dữ liệu của mình: khi nghĩa phụ thuộc cấu trúc câu ("nhanh nhưng lỗi"), từ đồng nghĩa, hay câu dạng chưa có trong tập học. Mô hình đã học từ rất nhiều văn bản trước đó. Bài này không chạy mô hình pretrained; xem bài [BERT và Transformer cho NLP ứng dụng](/#/lesson/nlp-10).
- Với cả hai: chia theo câu khác nhau, báo cáo trên nhiều cách chia hoặc leave-one-out khi dữ liệu ít, và giữ một bộ câu tự viết khó để thử.

## Tự kiểm tra

**1.** Hai mô hình chênh nhau đúng một câu trên tập 7 câu kiểm tra. Độ chính xác chênh bao nhiêu, và có nên chọn mô hình hơn?

> [!solution] Lời giải
> $1/7 \approx 14{,}3$ điểm phần trăm. Con số trông lớn, nhưng chỉ là một câu; đổi cách chia là thứ tự có thể đảo. Cần thêm dữ liệu hoặc đánh giá trên nhiều cách chia.

**2.** Bỏ hệ số chặn $b$, câu ở mục tính tay được đoán là gì?

> [!solution] Lời giải
> Vẫn là khen, vì tổng các đặc trưng là 0,028, vẫn dương. $b$ chỉ làm điểm dương thêm; các đặc trưng như "trong", "ben", "giao hang", "nhanh" đã đủ thắng "bi" và "loi".

**3.** Tám câu tự viết, mô hình học trên 28 câu đoán đúng 6. Hai câu sai đều có "nhung". Muốn mô hình tuyến tính đoán đúng, tập học cần có gì?

> [!solution] Lời giải
> Những câu có "nhưng" mà vế sau quyết định nhãn, đủ nhiều để các bigram như "nhung san" hay "nhung mac" có hệ số. Một mô hình pretrained thì đã gặp "nhưng" trong rất nhiều văn bản trước khi tinh chỉnh.
>
> ```output
> Đúng 6/8
> Ma trận nhầm lẫn: [[2, 2], [0, 4]]
> ```

## Thực hành với code

Ví dụ: `examples/nlp/nlp-03.py`. Vectorizer nằm trong `Pipeline`, nên khi chia hay chạy leave-one-out nó chỉ học trên phần được fit:

```snippet
sklearn_pipelines
```

Chia ngẫu nhiên trên dòng trùng lặp, và đánh giá trên câu khác nhau:

```snippet
split_audit
```

```output
Câu có ở cả hai tập (seed 42): 24/28
50 lần chia: độ chính xác thấp nhất 1.000
```

Đọc hệ số và tách điểm của một câu:

```snippet
read_weights
```

```snippet
challenge_audit
```

```snippet
main_run
```

> [!deep] Đào sâu: 19/28 và 16/28 có khác nhau thật không
> Tỷ lệ đúng trên $n$ câu dao động cỡ $\sqrt{p(1 - p)/n}$. Với $p \approx 0{,}6$ và $n = 28$, con số đó là $\sqrt{0{,}24/28} \approx 0{,}093$, tức khoảng 9 điểm phần trăm. MultinomialNB hơn Logistic Regression 3 câu, khoảng 11 điểm, chỉ hơn một độ lệch như vậy một chút: chưa đủ để nói mô hình nào tốt hơn.
>
> Hai mô hình được chấm trên cùng 28 câu, nên cách so đúng hơn là chỉ nhìn những câu hai mô hình đoán khác nhau (kiểm định McNemar). Dù cách nào, 28 câu là quá ít để chọn mô hình; việc cần làm trước là thu thêm dữ liệu.

> [!sources]
> - scikit-learn User Guide: `Pipeline`, `TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`, `LinearSVC`, `LeaveOneOut`, `GroupShuffleSplit`.
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, các chương về Naive Bayes và hồi quy logistic cho phân loại văn bản.
