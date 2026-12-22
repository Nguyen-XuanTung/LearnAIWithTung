---
id: nlp-02
title: Bag of Words và TF-IDF với scikit-learn
format: lecture
---

## Biến câu thành vector

Logistic Regression cần mỗi câu là một vector cùng độ dài. Cách đơn giản nhất: lập từ điển, rồi đếm mỗi từ có mấy lần trong câu. Cách đó gọi là túi từ (bag of words): bỏ trật tự, chỉ giữ số lần.

```figure
/images/fig/nlp/nlp-bow-tfidf-toy.png | Bảng đếm từ và bảng TF-IDF của ba câu ngắn
caption: Mỗi hàng là một câu, mỗi cột một từ của từ điển. Ở bảng đếm, "và" nặng ngang "nhanh"; ở bảng TF-IDF nó nhẹ nhất trong mỗi hàng. Tính bằng hàm toy_tables của ví dụ, khớp scikit-learn.
```

"và" có trong cả ba câu nên không giúp phân biệt câu nào với câu nào. TF-IDF giữ phần đếm (tf, term frequency) nhưng nhân thêm idf (inverse document frequency), nhỏ với từ có ở nhiều câu và lớn với từ hiếm.

## Tính tay trên ba câu

Có $N = 3$ câu. Theo cách của scikit-learn:

- "và" có trong 3 câu: $\ln(4/4) + 1 = 1$.
- "tốt" có trong 2 câu: $\ln(4/3) + 1 \approx 1{,}288$.
- "nhanh" có trong 1 câu: $\ln(4/2) + 1 \approx 1{,}693$.

Câu 1 "nhanh và tốt" có vector $(1{,}693;\ 1{,}288;\ 1)$, dài $\sqrt{1{,}693^2 + 1{,}288^2 + 1^2} \approx 2{,}351$. Chia cho độ dài được $(0{,}720;\ 0{,}548;\ 0{,}425)$:

```output
idf: nhanh 1.693 tốt 1.288 và 1.000
câu 1: nhanh 0.720 tốt 0.548 và 0.425
NumPy khớp scikit-learn: True
```

## Công thức

Với $N$ văn bản, $\mathrm{df}(t)$ là số văn bản chứa từ $t$ và $\mathrm{tf}_{t,d}$ là số lần $t$ có trong văn bản $d$:

$$
\mathrm{idf}(t) = \ln \frac{1 + N}{1 + \mathrm{df}(t)} + 1
$$

$$
x_{t,d} = \mathrm{tf}_{t,d} \cdot \mathrm{idf}(t)
$$

Sau đó mỗi hàng $x_d$ được chia cho độ dài $\lVert x_d \rVert$, để câu dài và câu ngắn so được với nhau.

## Trên một đánh giá thật

Học idf trên 28 câu khác nhau của `product_reviews_vi.csv`, rồi xem từng từ của một câu chê:

```figure
/images/fig/nlp/nlp-tfidf-review.png | Trọng số TF-IDF của 12 từ trong câu Giao hang qua cham, hop bi mop meo va thieu phu kien
caption: Chỉ đếm rồi chuẩn hóa, 12 từ nặng như nhau, 0,289 (vạch đứt). TF-IDF đẩy năm từ chỉ có trong câu này lên 0,334 và hạ "va", có trong 9/28 câu, xuống 0,188. Tính bằng hàm review_weights của ví dụ.
```

TF-IDF đo độ hiếm, không đo ý nghĩa. "cham" (chậm), từ nói lên lời chê, thấp hơn "meo". Ở câu "Nhan tin hoi bao hanh khong thay phan hoi", "khong" chỉ được 0,195. Việc học từ nào quan trọng cho nhãn là của mô hình phân loại, ở bài [Text Classification và Sentiment Analysis: Truyền thống vs Hiện đại](/#/lesson/nlp-03).

## Trật tự từ: thêm bigram

"sản phẩm tốt không tệ" và "sản phẩm tệ không tốt" có cùng năm từ, nên vector unigram trùng nhau, cosine bằng 1. Thêm cặp từ liền nhau (bigram) thì khác:

- Chung: 5 unigram và bigram "sản phẩm", cả hai câu đều có, idf bằng 1.
- Riêng mỗi câu: 3 bigram (như "tốt không", "không tệ"), idf $\ln(3/2) + 1 \approx 1{,}405$.

Hai hàng đã chia độ dài, nên cosine là tích vô hướng: $6 / (6 + 3 \cdot 1{,}405^2) \approx 6 / 11{,}92 \approx 0{,}503$.

```output
cosine unigram 1.0000
cosine (1, 2)-gram 0.5031
```

## Khi nào dùng

- Phân loại văn bản có nhãn (cảm xúc, spam, chủ đề), hay nhánh từ khóa trong tìm kiếm: TF-IDF với mô hình tuyến tính là mốc so sánh nhanh và dễ giải thích.
- Hai cách nói cùng nghĩa nhưng khác chữ ("hết pin" và "tụt pin" chỉ chung chữ "pin"): TF-IDF chỉ thấy chữ chung, cần embedding như bài [Embeddings và Semantic Similarity](/#/lesson/nlp-05).
- Bỏ trùng rồi mới chia; `fit` chỉ trên tập học, tập kiểm tra chỉ `transform`, như bài [Tiền xử lý văn bản và tiếng Việt thực chiến](/#/lesson/nlp-01).
- Ma trận rất thưa: giữ dạng thưa, không gọi `.toarray()` trên cả tập lớn.

## Tự kiểm tra

**1.** Tính TF-IDF của "bền" trong câu 3 "tốt và bền".

> [!solution] Lời giải
> "bền" chỉ có trong một câu nên idf là 1,693, giống "nhanh" ở câu 1. Câu 3 có vector $(1{,}693;\ 1{,}288;\ 1)$ như câu 1, nên "bền" được 0,720, khớp hàng cuối của hình đầu bài.

**2.** Thêm câu thứ tư "giao nhanh". idf của "và" tăng, giảm hay giữ nguyên?

> [!solution] Lời giải
> Tăng. Giờ $N = 4$ và "và" có trong 3 câu: $\ln(5/4) + 1 \approx 1{,}223$. "và" không còn có mặt ở mọi câu nên idf của nó lớn hơn 1.
>
> ```output
> Thêm câu 'giao nhanh': idf và 1.223
> ```

**3.** Trong câu "Nhan tin hoi bao hanh khong thay phan hoi, rat that vong", vì sao "hoi" nặng nhất?

> [!solution] Lời giải
> "hoi" có hai lần trong câu, một là "hỏi", một là "hồi" đã mất dấu, nên tf bằng 2 và trọng số gần gấp đôi các từ khác. Đây là cái giá của dữ liệu viết không dấu.
>
> ```output
> Nhan tin hoi bao hanh khong thay phan hoi, rat that vong
>   lớn nhất: hoi 0.555, bao 0.278
>   khong 0.195
> ```

## Thực hành với code

Ví dụ: `examples/nlp/nlp-02.py`. BoW và TF-IDF viết bằng NumPy, đối chiếu `CountVectorizer` và `TfidfVectorizer`:

```snippet
bow_tfidf_scratch
```

So unigram với bigram:

```snippet
ngram_cosine
```

Trên tập đánh giá: bỏ trùng, học trên 20 câu, áp lên 8 câu còn lại:

```snippet
sklearn_tfidf_reviews
```

```output
Tập học (20, 376), kiểm tra (8, 376)
Số 0 trong ma trận học: 93.8%
Ô khác 0: 463
CSR 5640 byte, mảng đầy 60160 byte
```

```snippet
main_run
```

> [!deep] Đào sâu: các biến thể idf và bộ nhớ của ma trận thưa
> Sách Jurafsky và Martin dùng $\log_{10}(N / \mathrm{df})$. scikit-learn mặc định `smooth_idf=True`: cộng 1 vào cả $N$ và df, như có thêm một văn bản chứa mọi từ, nên không bao giờ chia cho 0. Số 1 cộng thêm ở cuối giữ cho từ có ở mọi văn bản vẫn có trọng số khác 0. Với `sublinear_tf=True`, tf được thay bằng $1 + \ln \mathrm{tf}$, để một từ lặp 20 lần không lấn hết cả câu.
>
> Dạng CSR chỉ lưu ba mảng: giá trị khác 0 (float64, 8 byte mỗi số), chỉ số cột của chúng (int32, 4 byte) và vị trí đầu mỗi hàng. Ma trận học có 463 ô khác 0 và 20 hàng: $463 \cdot 12 + 21 \cdot 4 = 5640$ byte, so với $20 \cdot 376 \cdot 8 = 60160$ byte nếu lưu đầy. Từ điển càng lớn thì chênh lệch càng lớn, vì mỗi câu chỉ dùng vài chục ô.

> [!sources]
> - scikit-learn User Guide: Text feature extraction, `CountVectorizer`, `TfidfVectorizer`.
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, chương về vector ngữ nghĩa và tf-idf.
