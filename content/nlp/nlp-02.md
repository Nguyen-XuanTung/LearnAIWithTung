---
id: nlp-02
slug: bag-of-words-tfidf
course: nlp
order: 2
title: Bag of Words và TF-IDF với scikit-learn
englishTitle: BoW & TF-IDF with scikit-learn
difficulty: beginner
estimatedMinutes: 12
prerequisites:
  - nlp-01
  - ml-02
tags:
  - bow
  - tfidf
  - cosine-similarity
sources:
  - slp3
  - sklearn
libraries:
  - pandas
  - scikit-learn
playground: tfidf-explorer
objectives:
  - Hiểu bản chất biến đổi văn bản thành vector đếm tần suất (Bag of Words) và trọng số TF-IDF kèm chuẩn hóa L2.
  - Hiểu công thức smooth_idf của scikit-learn và kiểm chứng khớp tuyệt đối giữa tự cài đặt NumPy với TfidfVectorizer.
  - Khai thác ma trận thưa CSR và N-gram (1,2) trên product_reviews_vi.csv để tiết kiệm RAM và phân biệt cặp từ đảo trật tự.
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Sau khi tiền xử lý bình luận khách hàng ở bài `nlp-01`, các thuật toán học máy như Logistic Regression hay LinearSVC vẫn chưa thể đọc danh sách chữ `['giao', 'hang', 'nhanh']`. Chúng ta cần biến mỗi câu văn bản có độ dài khác nhau thành một vector số có kích thước cố định $\lvert V \rvert$.

Nếu chỉ đếm số lần xuất hiện của từ (Bag of Words), các từ phổ biến nhưng ít giá trị phân biệt như *"và"*, *"tôi"*, *"sản phẩm"* sẽ có giá trị lớn và lấn át các từ mang tín hiệu mạnh như *"vỡ"*, *"lỗi"*, *"xuất sắc"*. TF-IDF ra đời để dìm trọng số những từ quá phổ biến trên toàn tập tài liệu và tôn trọng những từ đặc trưng giúp phân loại chính xác.

## Lý thuyết đủ dùng

![Từ văn bản sang Bag of Words, TF-IDF và ma trận thưa CSR](/diagrams/nlp-02.svg)

**Quan sát hình:** Văn bản sau khi tách từ được ánh xạ qua từ điển Train để đếm tần suất (BoW), nhân với nghịch đảo tần suất văn bản (IDF) nhằm giảm trọng số từ phổ thông, rồi chuẩn hóa L2 đưa vector về đơn vị độ dài. Toàn bộ tập vector được lưu gọn trong ma trận thưa CSR thay vì cấp phát mảng dày đặc chứa toàn số 0.

Trong `scikit-learn`, công thức mặc định (`smooth_idf=True`, `norm="l2"`) tính trọng số của từ $t$ trong văn bản $d$ trên tập huấn luyện gồm $N$ văn bản có $\text{df}(t)$ văn bản chứa từ $t$:

$$
\text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1
$$

$$
w_{t, d} = \frac{\text{tf}_{t, d} \cdot \text{idf}(t)}{\sqrt{\sum_{k \in d} \left(\text{tf}_{k, d} \cdot \text{idf}(k)\right)^2}}
$$

Ba khái niệm cốt lõi khi dùng `TfidfVectorizer`:
1. **Giảm nhiễu độ dài văn bản nhờ chuẩn hóa L2**: một bình luận viết lặp đi lặp lại dài 10 dòng và bình luận ngắn 1 dòng cùng nói về sản phẩm tốt có thể so sánh công bằng nhờ `norm="l2"`.
2. **Unigram vs Bigram `(1, 2)`**: Unigram (1-gram) coi `"không tốt"` và `"tốt không"` hoặc `"học máy thích tôi"` như nhau (Cosine bằng `1.0`). Dùng `ngram_range=(1, 2)` tạo thêm các cặp từ liền nhau (`"không tốt"`), giữ lại phần lớn thông tin trật tự cục bộ.
3. **Ma trận thưa CSR (Compressed Sparse Row)**: mỗi bình luận chỉ chứa ~10 từ trong từ điển vài trăm hoặc vài vạn từ, nghĩa là trên 93% phần tử là số `0`. Tuyệt đối không gọi `.toarray()` bừa bãi trên tập dữ liệu lớn kẻo tràn RAM.

**Khi nào nên dùng và không nên dùng:**

| Phương pháp | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| BoW / TF-IDF + `ngram_range=(1, 2)` | Phân loại văn bản, phát hiện spam, phân tích cảm xúc có sẵn nhãn Train, hoặc làm nhánh từ khóa cho RAG Hybrid | Cần hiểu sâu đồng nghĩa khác hoàn toàn mặt chữ ("tụt điện" vs "hết pin") hoặc hiểu ngữ cảnh phụ thuộc xa qua nhiều câu |
| Ma trận thưa CSR (`fit_transform`) | Lưu trữ và đưa thẳng vào `LogisticRegression`, `LinearSVC`, `MultinomialNB` | Gọi `.toarray()` trên hàng trăm nghìn văn bản có từ điển vài chục nghìn từ |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scikit-learn` | Trích xuất Bag of Words, TF-IDF, N-gram và tính tương đồng Cosine | `CountVectorizer`, `TfidfVectorizer`, `cosine_similarity` | Input: `list[str]`; Output: ma trận thưa `scipy.sparse.csr_matrix` | Gọi `fit_transform` lên cả Test gây leakage; quên chỉnh `min_df` làm từ điển phình to bởi lỗi chính tả hiếm | `HashingVectorizer` (không cần lưu vocab cố định trong RAM) |
| `pandas` | Nạp và tách Train/Test theo nhóm văn bản từ `product_reviews_vi.csv` | `pd.read_csv()` | Input: CSV; Output: `DataFrame` | Quên loại trùng hoặc dùng ngẫu nhiên thuần khi có câu mẫu lặp | `numpy` |
| `scipy.sparse` | Lưu trữ và tính toán tuyến tính hiệu quả trên ma trận thưa | `csr_matrix`, `.nnz` | Input: ma trận CSR; Output: mức độ thưa và dung lượng byte | Gọi `.toarray()` biến CSR 65 KB thành mảng Dense gấp hàng chục lần dung lượng | `torch.sparse_csr_tensor` |

## Workflow thực tế

1. **Tách tập Train/Test trước tiên**: tuyệt đối không `fit` `TfidfVectorizer` trên toàn bộ tập dữ liệu hay tập Test.
2. **Thử baseline `ngram_range=(1, 2)` + `min_df=2`**: loại bỏ từ xuất hiện quá hiếm (< 2 dòng) vừa giảm kích thước ma trận thưa CSR vừa hạn chế overfit từ lỗi gõ nhầm.
3. **Bật `sublinear_tf=True` khi văn bản dài không đều**: dùng $1 + \ln(\text{tf})$ để tránh một từ bị spam lặp 20 lần trong một bài review áp đảo toàn bộ câu.
4. **Kiểm tra độ thưa CSR và Top n-gram**: xem kích thước ma trận, số phần tử khác 0 (`nnz`) và danh sách n-gram có trọng số TF-IDF trung bình cao nhất để kiểm soát rò rỉ dữ liệu hoặc ký tự rác.
5. **Giữ nguyên dạng `csr_matrix` đưa vào mô hình tuyến tính**: chỉ chuyển sang numpy dense cho một vài mẫu nhỏ khi cần in bảng minh họa.

## Tổng kết nhanh

- Bag of Words đếm tần suất thô, còn TF-IDF kết hợp công thức $\ln(\frac{1+N}{1+\text{df}(t)}) + 1$ cùng chuẩn hóa L2 giúp giảm trọng số từ quá phổ biến và cân bằng độ dài văn bản.
- Dùng `ngram_range=(1, 2)` khắc phục điểm mù của unigram khi hai câu có cùng từ nhưng đảo trật tự mang nghĩa khác nhau.
- Ma trận thưa CSR giúp giảm hàng chục lần RAM so với mảng Dense (trong thực nghiệm: `65,144 bytes` so với `673,040 bytes`).
- Luôn giữ quy tắc sắt: `fit_transform` chỉ chạy trên tập Train, tập Test và dữ liệu mới chỉ được gọi `.transform()`.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-02.py](file:///examples/nlp/nlp-02.py) thực hiện hai phần kiểm chứng từ toán học nền tảng đến áp dụng trên dữ liệu thật:

- **Khối `bow_tfidf_scratch`**: hàm `build_bow_and_tfidf_from_scratch` tự tính ma trận đếm BoW, công thức `smooth_idf`, nhân TF với IDF và chuẩn hóa L2 bằng NumPy thuần trên 3 câu tiếng Việt mẫu, sau đó so khớp sai số tuyệt đối (`np.allclose(..., atol=1e-12)`) với `CountVectorizer` và `TfidfVectorizer` của `scikit-learn`.
- **Khối `sklearn_tfidf_reviews`**: nạp `datasets/product_reviews_vi.csv` (có fallback URL GitHub cho Colab), chia tập Train/Test bằng `GroupShuffleSplit` theo `df["text"]` để không rò rỉ câu trùng, so sánh `CountVectorizer (1-gram)`, `TfidfVectorizer (1-gram)` và `TfidfVectorizer (1,2)-gram` (`min_df=2`). Cuối cùng đo tỷ lệ thưa CSR, dung lượng bộ nhớ thực tế và thử nghiệm độ nhạy của Bigram trên hai câu đảo trật tự từ.

## Đọc kết quả thực tế

Khi chạy `examples/nlp/nlp-02.py`, toàn bộ phép kiểm chứng cho kết quả:

```text
=== 1. Đối chiếu NumPy tự viết vs scikit-learn CountVectorizer / TfidfVectorizer ===
|V| = 9 | BoW khớp: True | IDF khớp: True | TF-IDF khớp: True
```

Số liệu thực nghiệm trên `product_reviews_vi.csv` (chỉ fit trên Train):
- `CountVectorizer (1-gram) shape : (235, 160)`
- `TfidfVectorizer (1-gram) shape : (235, 160)`
- `TfidfVectorizer (1,2)-gram min_df=2: Train=(235, 358) | Test=(65, 358)`
- `Độ thưa CSR: 93.64% | RAM CSR=65144 bytes vs Dense=673040 bytes` (ma trận thưa CSR tiết kiệm hơn 10 lần bộ nhớ RAM).
- Top 8 n-gram TF-IDF trung bình cao nhất trên Train gồm `va (0.0433)`, `khong (0.0413)`, `dung (0.0302)`, `nhan (0.0277)`, `dong (0.0270)`, `may (0.0262)`, `tra (0.0260)`, `nhanh (0.0258)`.
- Phép thử đảo trật tự hai câu *"học máy rất tốt không hề tệ"* vs *"tệ không hề tốt máy rất học"*: `Cosine câu đảo nghĩa: Unigram=1.0000 vs Bigram=0.5031`, chứng tỏ thêm Bigram giúp bộ vector phân biệt ngay sự thay đổi cấu trúc cụm từ.

## AI Coding Practice

Dùng prompt sau khi muốn AI tạo bước vector hóa văn bản cho bài toán phân loại hoặc tìm kiếm từ khóa:

```text
Viết script Python sử dụng scikit-learn TfidfVectorizer (ngram_range=(1, 2), min_df=2, sublinear_tf=True) trên dữ liệu bình luận sản phẩm CSV (chia Train/Test bằng GroupShuffleSplit để tránh trùng text). Hãy in ra shape, tỷ lệ độ thưa CSR, so sánh dung lượng byte giữa sparse CSR và dense float64, và liệt kê Top 10 n-gram có điểm TF-IDF trung bình cao nhất trên Train.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] `TfidfVectorizer` có chắc chắn chỉ gọi `.fit_transform()` trên `train_texts` và `.transform()` trên `test_texts` không?
- [ ] Code có tránh gọi `.toarray()` trực tiếp trên toàn bộ tập lớn mà tính độ thưa qua `X.nnz / (X.shape[0] * X.shape[1])` không?
- [ ] Tham số `token_pattern` mặc định của `TfidfVectorizer` (`r"(?u)\b\w\w+\b"`) có vô tình bỏ rơi các từ đơn ký tự quan trọng hay dấu gạch dưới khi cần không?
- [ ] Nếu dữ liệu có các câu giống hệt nhau bị lặp, đã tách theo nhóm trước khi vector hóa chưa?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Giải mã bộ nhớ thực sự của Ma trận thưa CSR

Ma trận `scipy.sparse.csr_matrix` không lưu 93.64% ô số `0`, mà chỉ lưu đúng 3 mảng một chiều:
1. `data`: danh sách giá trị khác 0 (`float64`, kích thước `nnz`).
2. `indices`: chỉ số cột tương ứng của từng giá trị khác 0 (`int32`, kích thước `nnz`).
3. `indptr`: mảng đánh dấu vị trí bắt đầu của từng hàng (`int32`, kích thước `n_rows + 1`).

Vì vậy chi phí RAM thật bằng `data.nbytes + indices.nbytes + indptr.nbytes` = `65,144 bytes` thay vì `235 * 358 * 8 = 673,040 bytes`. Càng nhiều dữ liệu và từ điển hàng chục nghìn từ, chênh lệch này càng lên tới hàng trăm lần.

### Character N-grams (`analyzer="char_wb"`) cho tiếng Việt nhiễu và viết tắt

Trong bình luận thực tế tiếng Việt, người dùng hay viết không dấu, viết tắt hoặc sai chính tả nhẹ (ví dụ `"sp dep qua"`, `"sản phẩn"`). Ngoài N-gram ở mức từ, `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))` tách các chuỗi ký tự con bên trong biên từ, giúp hai biến thể gần giống mặt chữ vẫn chia sẻ phần lớn đặc trưng số học và cải thiện đáng kể khả năng khái quát hóa khi tập huấn luyện nhỏ.

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chapter 6: Vector Semantics and TF-IDF Weighting.
- `sklearn`: Tài liệu chính thức scikit-learn về Text Feature Extraction (`CountVectorizer`, `TfidfVectorizer`, công thức `smooth_idf` và `sublinear_tf`).
