---
id: nlp-02
slug: bag-of-words-tfidf
course: natural-language-processing
order: 2
title: Bag of Words và TF-IDF
englishTitle: Bag of Words and TF-IDF
difficulty: beginner
estimatedMinutes: 11
prerequisites: [nlp-01, fnd-04, ml-02]
tags: [bow, tfidf, cosine-similarity]
sources: [slp3, sklearn]
playground: tfidf-explorer
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**Bag of Words (BoW)** và **TF-IDF** biến văn bản có độ dài bất kỳ thành vector số thực cùng số chiều, kết hợp **Cosine Similarity** để đo độ tương đồng theo hướng.

Cả hai đưa văn bản thô vào mô hình học máy cổ điển và hệ thống tìm kiếm từ khóa. Trong tiếng Việt, nếu chỉ đếm tần suất thô, các từ phổ biến xuất hiện ở mọi tài liệu sẽ lấn át từ khóa đặc trưng, còn văn bản dài dễ làm lệch phép so sánh so với văn bản ngắn cùng chủ đề.

![Sơ đồ đường ống chuyển văn bản thành vector Bag of Words, tính trọng số TF-IDF chuẩn hóa L2 và đo độ tương đồng Cosine](/diagrams/nlp-02.svg)

**Quan sát hình:** Trên ba tài liệu (`V = 5`), quy trình đi qua ba bước: đếm ma trận BoW, nhân trọng số `smooth_idf` kèm chuẩn hóa $\ell_2$ ($\lVert \hat{v} \rVert_2 = 1$) lưu dạng thưa CSR, và xếp hạng truy vấn `q` bằng tích vô hướng.

**Công thức quan trọng nhất:** Trọng số TF-IDF làm mịn và Cosine Similarity được tính theo:

$$w_{t, d} = \text{tf}(t, d) \cdot \left(\ln\frac{1 + N}{1 + \text{df}(t)} + 1\right), \qquad \cos(u, v) = \frac{u^\top v}{\lVert u \rVert_2 \, \lVert v \rVert_2}$$

Từ lặp lại nhiều trong $d$ nhưng ít xuất hiện trên kho $N$ văn bản ($\text{df}(t)$ nhỏ) nhận trọng số cao, còn chuẩn hóa $\ell_2$ giữ phép đo bất biến với độ dài.

**Khi nào nên sử dụng:** Chọn TF-IDF + Cosine cho tìm kiếm từ khóa và phân loại tuyến tính; dùng BoW khi cần đếm tần suất thô cho Naive Bayes (`nlp-03`). Cả hai mất trật tự từ với unigram (`"đúng không hề sai"` trùng `"sai không hề đúng"`), cần thêm bigram.

| Phương pháp | Trọng số | Phù hợp cho | Hạn chế |
| --- | --- | --- | --- |
| **BoW** | Đếm tần suất nguyên | Baseline đơn giản, Naive Bayes | Từ đại trà lấn át, nhạy độ dài |
| **TF-IDF** | $\text{tf}\cdot\text{idf}$ chuẩn $\ell_2$ | Tìm kiếm từ khóa, phân loại | Mất trật tự từ nếu chỉ 1-gram |

**Ví dụ đơn giản:** Với `V = 5`, từ phổ biến `học_máy` (`df = 3`) có `smooth_idf = 1.00`, còn `dữ_liệu` (`df = 1`) đạt `1.6931`. Truy vấn `"tìm_kiếm vector"` đạt Cosine `0.905` với tài liệu khớp chủ đề, và giữ nguyên `1.0000` khi nhân đôi văn bản (trái với Euclid vọt lên `2.2361`).

<!-- tier:core -->
## Từ túi từ rời rạc đến trọng số TF-IDF

Nối tiếp bước chuẩn hóa Unicode `NFC` và tách từ ghép ở `nlp-01` cùng kiến thức không gian vector, chuẩn $\ell_2$ và tích vô hướng ở `fnd-04`, bài toán đặt ra là ánh xạ các văn bản dài ngắn khác nhau vào cùng không gian $\mathbb{R}^V$ để tính toán hoặc đưa vào mô hình tuyến tính (`ml-02`).

Nếu chỉ đếm thô (BoW), hai sai lệch xảy ra ngay lập tức: các từ xuất hiện ở hầu hết tài liệu mang ít thông tin phân biệt nhưng lại có tần suất lớn, và việc lặp lại toàn bộ một văn bản làm khoảng cách Euclid tăng vọt dù chủ đề không đổi. Bảng dưới đây đối chiếu trực tiếp hai biểu diễn:

| Tiêu chí | Bag of Words (BoW) | TF-IDF (Term Frequency - Inverse Document Frequency) |
| --- | --- | --- |
| Giá trị mỗi phần tử | Số nguyên đếm thô $\text{count}(t, d)$ | Trọng số thực $\text{tf}(t, d) \cdot \text{idf}(t)$, thường kèm chuẩn hóa $\ell_2$ |
| Xử lý từ phổ biến toàn kho | Không giảm trọng số; từ xuất hiện dày đặc dễ chi phối vector | Hạ trọng số mạnh các từ có $\text{df}(t)$ lớn, tôn vinh từ khóa hiếm |
| Ảnh hưởng độ dài văn bản | Vector dài hơn có chuẩn $\ell_2$ lớn hơn, lệch khoảng cách Euclid | Chuẩn hóa $\ell_2$ triệt tiêu ảnh hưởng độ dài khi đo Cosine |
| Kiểm soát nhồi nhét từ khóa | Tăng tuyến tính theo số lần lặp lại | Tùy chọn `sublinear_tf=True` nén theo logarit $1 + \ln(\text{count})$ |
| Thứ tự từ và từ đồng nghĩa | Bỏ qua thứ tự từ (trừ khi thêm N-gram); không nhận ra từ đồng nghĩa | Vẫn bỏ qua thứ tự từ; cần `ngram_range=(1, 2)` hoặc Embedding |

Bạn có thể thử thay đổi tần suất từ và quan sát điểm số ngay trên công cụ tương tác `tfidf-explorer`.

## Công thức TF-IDF, chuẩn hóa $\ell_2$ và Cosine Similarity

Cho kho gồm $N$ văn bản $\mathcal{D}$ và từ vựng $\mathcal{V}$ kích thước $V = \lvert \mathcal{V} \rvert$. Gọi $\text{count}(t_j, d_i) \in \mathbb{Z}_{\ge 0}$ là số lần xuất hiện của token $t_j$ trong văn bản $d_i$, tạo nên ma trận đếm thưa $X_{\text{BoW}} \in \mathbb{R}^{N \times V}$.

Thành phần **TF** có hai dạng phổ biến: TF tuyến tính $\text{tf}(t, d) = \text{count}(t, d)$ và TF dưới tuyến tính (`sublinear_tf=True`) giúp giảm tác động khi một từ bị lặp quá nhiều lần:

$$
\text{tf}_{\text{sub}}(t, d) = \begin{cases} 1 + \ln\big(\text{count}(t, d)\big), & \text{nếu } \text{count}(t, d) > 0 \\ 0, & \text{ngược lại} \end{cases}
$$

Thành phần **IDF** dựa trên số văn bản chứa từ $t$, ký hiệu $\text{df}(t) = \lvert \{d \in \mathcal{D} : t \in d\} \rvert$. Công thức sách giáo khoa $\log_{10}(N / \text{df}(t))$ đưa từ xuất hiện ở mọi văn bản ($\text{df} = N$) về `0` và lỗi nếu $\text{df} = 0$. Do đó `scikit-learn` mặc định dùng `smooth_idf=True`:

$$
\text{idf}_{\text{sklearn}}(t) = \ln\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1, \qquad v_{d, j} = \text{tf}(t_j, d) \cdot \text{idf}(t_j)
$$

Sau đó, chuẩn hóa từng vector tài liệu theo chuẩn $\ell_2$ (giữ nguyên vector $0$ nếu chuẩn bằng $0$) giúp **Cosine Similarity** giữa hai vector bất kỳ rút gọn thành tích vô hướng đơn giản trên mặt cầu đơn vị:

$$
\hat{v}_d = \frac{v_d}{\|v_d\|_2}, \qquad \cos(u, v) = \frac{u^\top v}{\|u\|_2 \, \|v\|_2} = \hat{u}^\top \hat{v} \in [0, 1]
$$

**Ví dụ tính bằng tay:** Với $N = 3$ văn bản: $d_1$: `"học_máy dữ_liệu dữ_liệu"`, $d_2$: `"học_máy mô_hình vector"`, $d_3$: `"học_máy tìm_kiếm vector"` và truy vấn $q$: `"tìm_kiếm vector"`. Theo thứ tự từ điển `V = [dữ_liệu, học_máy, mô_hình, tìm_kiếm, vector]`, ta có $\text{df} = [1, 3, 1, 1, 2]$, cho $\text{idf}_{\text{sklearn}} = [1.6931, 1.0000, 1.6931, 1.6931, 1.2877]$. Nhân $\text{tf} \cdot \text{idf}$ rồi chia chuẩn $\ell_2$:
- $\hat{v}_{d_1} \approx [0.9591, 0.2832, 0, 0, 0]$, $\hat{v}_{d_2} \approx [0, 0.4254, 0.7203, 0, 0.5478]$, $\hat{v}_{d_3} \approx [0, 0.4254, 0, 0.7203, 0.5478]$.
- Dùng lại IDF đã học cho truy vấn $q$ (`tf = [0, 0, 0, 1, 1]`), chuẩn hóa thu được $\hat{v}_q \approx [0, 0, 0, 0.7960, 0.6053]$. Nhân vô hướng cho $\cos(q, d_1) = 0$, $\cos(q, d_2) \approx 0.3316$ và $\cos(q, d_3) \approx 0.9050$.

## Code mẫu: Tính BoW và TF-IDF từ đầu

Đoạn trích từ `examples/natural-language-processing/nlp-02.py` cài đặt hoàn chỉnh công thức `smooth_idf=True`, tùy chọn `sublinear_tf` và chuẩn hóa $\ell_2$ bằng NumPy:

```python
def build_bow_and_tfidf_from_scratch(
    tokenized_docs: list[list[str]],
    sublinear_tf: bool = False,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    vocab = sorted({tok for doc in tokenized_docs for tok in doc})
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    bow = np.zeros((len(tokenized_docs), len(vocab)), dtype=np.float64)
    for row_idx, doc in enumerate(tokenized_docs):
        for tok in doc:
            bow[row_idx, token_to_idx[tok]] += 1.0

    df = np.sum(bow > 0.0, axis=0).astype(np.float64)
    idf = np.log((1.0 + len(tokenized_docs)) / (1.0 + df)) + 1.0
    tf = np.where(bow > 0.0, 1.0 + np.log(np.maximum(bow, 1.0)), 0.0) if sublinear_tf else bow.copy()

    raw_tfidf = tf * idf
    norms = np.linalg.norm(raw_tfidf, axis=1, keepdims=True)
    tfidf_l2 = np.divide(raw_tfidf, norms, out=np.zeros_like(raw_tfidf), where=norms > 0.0)
    return vocab, bow, idf, tfidf_l2
```

- **Khớp tuyệt đối `scikit-learn`:** Kiểm chứng với `CountVectorizer` và `TfidfVectorizer(norm="l2", smooth_idf=True)` cho `np.allclose(..., atol=1e-12) == True` trên cả BoW, IDF (`[1.6931, 1.0, 1.6931, 1.6931, 1.2877]`) và điểm Cosine (`[0.0, 0.3316, 0.905]`).
- **Chuẩn hóa an toàn `where=norms > 0.0`:** Tránh lỗi chia cho `0` sinh `NaN` khi văn bản chỉ chứa toàn từ ngoài từ vựng.
- **Bất biến độ dài và tiết kiệm RAM:** Khi nhân đôi $d_1$, khoảng cách Euclid BoW thô tăng lên `2.2361` nhưng Cosine giữ nguyên `1.0000`. Trên kho 12 văn bản (`(12, 83)`), độ thưa đạt `89.76%`, nên ma trận thưa CSR chỉ tốn `1276 bytes` thay vì `7968 bytes` dạng đặc.
- **Giảm lặp từ và giữ cụm từ:** Khi nhồi từ `python` 20 lần so với 2 lần, `sublinear_tf=True` nén tỷ lệ trọng số từ `10.00x` xuống `2.36x`; còn bổ sung `ngram_range=(1, 2)` kéo Cosine giữa hai câu đảo nghĩa từ `1.0000` xuống `0.5745`.

## Quy trình chuẩn và lỗi thường gặp

Trong thực tế, luôn tiền xử lý nhất quán như `nlp-01`, gọi `fit_transform` **duy nhất trên tập huấn luyện**, chỉ dùng `transform` trên validation/test/truy vấn, giữ ma trận dưới dạng `csr_matrix` và truyền vào tìm kiếm Cosine hoặc mô hình phân loại tuyến tính (`nlp-03`).

Bốn lỗi hay gặp nhất: (1) dùng `token_pattern` mặc định `r"(?u)\b\w\w+\b"` của `scikit-learn` làm rơi mất từ tiếng Việt 1 ký tự như `"ý"`, `"ở"` (nên đặt `r"(?u)\b\w+\b"` hoặc `tokenizer=str.split`); (2) gọi `fit_transform` trước khi chia train/test gây rò rỉ dữ liệu qua từ vựng và IDF; (3) so sánh BoW thô bằng khoảng cách Euclid; (4) gọi `.toarray()` trên ma trận lớn gây tràn RAM.

## Kiến thức cần nhớ

- **Bag of Words** tạo ma trận đếm thưa $X \in \mathbb{R}^{N \times V}$, đơn giản nhưng bỏ qua thứ tự từ và nhạy cảm với độ dài lẫn từ phổ biến.
- **TF-IDF** kết hợp tần suất cục bộ và độ hiếm toàn kho; công thức `smooth_idf=True` của `scikit-learn` dùng $\ln((1+N)/(1+\text{df})) + 1$ để tránh chia cho `0` và không xóa sạch từ có $\text{df} = N$.
- **Chuẩn hóa $\ell_2$ và Cosine Similarity** giúp so sánh văn bản bất biến theo độ dài và rút gọn thành tích vô hướng $\hat{u}^\top \hat{v}$.
- Dùng `ngram_range=(1, 2)` để nắm bắt cụm từ đảo nghĩa cục bộ và `sublinear_tf=True` để giảm nhiễu do lặp từ khóa.
- Luôn khớp vectorizer trên tập huấn luyện, giữ ở dạng ma trận thưa CSR và chọn sang Embedding/Transformer khi bài toán cần hiểu từ đồng nghĩa hoặc ngữ cảnh sâu.

<!-- tier:deep -->
## Đào sâu: Hình học siêu cầu, Sublinear TF và ma trận thưa CSR

Sau khi chuẩn hóa $\ell_2$, mọi vector TF-IDF khác không đều nằm trên phần góc phần tư không âm của mặt cầu đơn vị $S^{V-1} \subset \mathbb{R}^V$. Trên mặt cầu đơn vị này, khoảng cách Euclid bình phương và độ tương đồng Cosine liên hệ chặt chẽ qua đồng nhất thức:

$$
\|\hat{u} - \hat{v}\|_2^2 = \|\hat{u}\|_2^2 + \|\hat{v}\|_2^2 - 2\hat{u}^\top \hat{v} = 2\big(1 - \cos(u, v)\big)
$$

Vì vậy, xếp hạng láng giềng gần nhất theo khoảng cách Euclid **sau khi chuẩn hóa $\ell_2$** hoàn toàn tương đương với xếp hạng giảm dần theo Cosine Similarity. Tuy nhiên, nếu bỏ qua bước chuẩn hóa $\ell_2$, chuẩn Euclidean $\lVert u - v \rVert_2$ sẽ bị chi phối bởi biến thiên độ dài văn bản.

Ở góc độ thống kê ngôn ngữ, phân phối tần suất từ trong một văn bản mang tính **bùng nổ (burstiness)**: một từ chủ đề một khi đã xuất hiện thường có xu hướng lặp lại nhiều lần, nhưng mức độ thông tin mà lần xuất hiện thứ 20 mang lại không hề gấp 10 lần lần thứ 2. Hàm `sublinear_tf` với $\text{tf}_{\text{sub}} = 1 + \ln(\text{count})$ đóng vai trò nén phi tuyến dạng logarit, ngăn một vài từ lặp dày đặc chiếm trọn hướng của vector trên mặt cầu $S^{V-1}$.

Cuối cùng, về mặt hệ thống, ma trận văn bản $N \times V$ thường có tỷ lệ phần tử khác không dưới 1%. Cấu trúc **CSR (Compressed Sparse Row)** lưu ma trận bằng đúng ba mảng 1 chiều: `data` (các giá trị khác 0), `indices` (chỉ số cột tương ứng) và `indptr` (vị trí bắt đầu mỗi hàng trong `data`, độ dài $N + 1$). Khi nhân ma trận-vector hoặc tính tích vô hướng $\hat{u}^\top \hat{v}$, độ phức tạp thời gian giảm từ $O(N \cdot V)$ xuống $O(\text{nnz})$ (số phần tử khác 0), cho phép truy xuất hàng trăm nghìn tài liệu trên CPU trong vài mili-giây mà không cần `.toarray()`.

## Tài liệu tham khảo

- Daniel Jurafsky, James H. Martin (nguồn `slp3`), *Speech and Language Processing* (3rd Edition Web Draft, 2025/2026), Chương 6 (Vector Semantics and Embeddings: Words and Vectors, TF-IDF, Cosine Similarity).
- scikit-learn Developers (nguồn `sklearn`), *scikit-learn User Guide: Text Feature Extraction (`CountVectorizer`, `TfidfVectorizer`, `TfidfTransformer`)* và tài liệu hàm `sklearn.metrics.pairwise.cosine_similarity`.
