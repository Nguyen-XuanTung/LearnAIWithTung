---
id: nlp-03
slug: traditional-text-classification
course: nlp
order: 3
title: "Text Classification và Sentiment Analysis: Truyền thống vs Hiện đại"
englishTitle: Text Classification & Sentiment Analysis
difficulty: beginner
estimatedMinutes: 14
prerequisites:
  - nlp-02
  - ml-06
  - ml-08
tags:
  - text-classification
  - sentiment-analysis
  - pipeline
sources:
  - slp3
  - sklearn
libraries:
  - pandas
  - scikit-learn
  - matplotlib
objectives:
  - Phát hiện bẫy rò rỉ dữ liệu trùng lặp trong product_reviews_vi.csv và khắc phục bằng GroupShuffleSplit.
  - Đóng gói TfidfVectorizer cùng MultinomialNB, LogisticRegression và LinearSVC vào scikit-learn Pipeline chống leakage.
  - Thực hiện phân tích lỗi (Error Analysis) qua Confusion Matrix, kiểm tra trên unseen challenge set và đối chiếu khi nào cần nâng cấp lên Transformer/LLM.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Bộ phận vận hành sàn thương mại điện tử cần phân loại tự động hàng chục nghìn đánh giá tiếng Việt mỗi ngày trong `datasets/product_reviews_vi.csv` thành Hai nhãn: Tiêu cực (`0`) để ưu tiên CSKH xử lý sớm và Tích cực (`1`) để thống kê uy tín gian hàng.

Nhiều dự án mới làm thường gặp hai ảo giác nguy hiểm:
1. Dùng `train_test_split` ngẫu nhiên trên tập dữ liệu có câu mẫu lặp lại (như `product_reviews_vi.csv` có 300 dòng nhưng xuất phát từ 28 câu duy nhất), khiến độ chính xác báo cáo trên Test lên tới ~99% giả tạo vì mô hình học thuộc lòng câu cũ đã thấy lúc Train.
2. Nghĩ rằng bài toán nào cũng phải dùng ngay mô hình LLM hoặc PhoBERT nặng hàng trăm MB dù `TF-IDF + LinearSVC` chạy trên CPU trong chưa đầy 10 mili-giây đã có thể giải quyết phần lớn đánh giá rõ nghĩa.

## Lý thuyết đủ dùng

![So sánh đường chạy Text Classification Truyền thống (TF-IDF + LinearSVC) vs Hiện đại (Transformer)](/diagrams/nlp-03.svg)

**Quan sát hình:** Nhánh truyền thống đưa văn bản sạch qua `Pipeline([('tfidf', TfidfVectorizer), ('clf', LinearSVC/LogisticRegression)])` cho tốc độ huấn luyện và dự đoán tính bằng mili-giây trên CPU. Nhánh hiện đại mã hóa ngữ cảnh hai chiều qua Transformer (BERT/PhoBERT) hoặc LLM giúp nắm bắt cấu trúc tương phản tinh tế ("giao nhanh nhưng sản phẩm lỗi") khi có đủ dữ liệu hoặc mô hình tiền huấn luyện lớn.

Hai nguyên tắc đánh giá phân loại văn bản thực chiến:
1. **Chống Data Leakage bằng `GroupShuffleSplit` và `Pipeline`**:
   - Nhóm các dòng trùng nội dung `groups=df["text"]` để chắc chắn một câu đánh giá chỉ nằm trọn ở Train hoặc trọn ở Test (`0 câu trùng`).
   - Đặt `TfidfVectorizer` bên trong `sklearn.pipeline.Pipeline` để đảm bảo mỗi bước cross-validation hay inference chỉ `fit` bộ từ điển trên phần Train tương ứng.
2. **Đọc trọng số (Model Interpretability) và Ma trận nhầm lẫn (Confusion Matrix)**:
   - Với `LogisticRegression` hoặc `LinearSVC`, ta trích xuất trực tiếp trọng số `coef_[0]` ứng với từng n-gram để kiểm tra mô hình đang học đúng từ khóa cảm xúc (`bi`, `loi`, `cham` kéo về âm; `dep`, `tot` kéo về dương) hay học nhầm từ nhiễu danh mục.
   - Đánh giá thêm trên tập câu mới hoàn toàn (`Challenge Set`) có cấu trúc tương phản `"nhưng"` để nhìn thấy rõ giới hạn của Bag-of-N-grams.

**Khi nào nên dùng và không nên dùng:**

| Kiến trúc | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| `TF-IDF(1,2-gram)` + `LogisticRegression` / `LinearSVC` | Cần baseline nhanh dưới 10 ms trên CPU, văn bản ngắn gọn mang từ khóa rõ, ngân sách phần cứng thấp | Câu dài có mệnh đề tương phản phức tạp (*"Giao hàng siêu nhanh nhưng máy hỏng ngay ngày đầu"*), mỉa mai, hoặc dữ liệu đa miền nhiều từ đồng nghĩa |
| Pretrained Transformer (PhoBERT / XLM-R) hoặc LLM | Có câu đảo nghĩa phức tạp, cần phân tích khía cạnh tinh tế và có GPU/ngân sách suy luận | Tập dữ liệu quá nhỏ không qua tinh chỉnh hợp lý hoặc bài toán thuần lọc từ khóa tốc độ cao |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scikit-learn` (`Pipeline`) | Đóng gói đồng bộ vectorizer và bộ phân loại chống leakage | `Pipeline`, `TfidfVectorizer`, `LinearSVC`, `LogisticRegression`, `MultinomialNB` | Input: `list[str]`, `y`; Output: nhãn dự đoán và xác suất/điểm quyết định | Dùng `MultinomialNB` với đặc trưng có giá trị âm (sẽ lỗi) hoặc quên chuẩn hóa nhãn trùng trước `train_test_split` | `SGDClassifier(loss="log_loss")` cho dữ liệu streaming lớn |
| `scikit-learn` (`model_selection`, `metrics`) | Chia nhóm không rò rỉ và chấm Confusion Matrix, Macro-F1 | `GroupShuffleSplit`, `confusion_matrix`, `classification_report`, `f1_score` | Input: `y_true`, `y_pred`; Output: ma trận nhầm lẫn và Macro-F1 | Chỉ nhìn `accuracy` khi dữ liệu lệch lớp; bỏ qua `Challenge Set` ngoài phân phối | `StratifiedGroupKFold` khi vừa muốn cân bằng lớp vừa giữ nhóm |
| `pandas` + `matplotlib` | Thống kê phân bố nhãn, xuất bảng so sánh và vẽ Confusion Matrix | `pd.DataFrame`, `plt.imshow` | Input: CSV và kết quả đánh giá; Output: bảng metrics và biểu đồ | Hardcode đường dẫn file nội bộ mà không giữ fallback URL cho Colab | `seaborn.heatmap` |

## Workflow thực tế

1. **Kiểm toán trùng lặp ngay lúc nạp CSV**: đếm số dòng vs `nunique()` trên cột `text`. Dùng `GroupShuffleSplit(groups=df["text"])` để chia Train/Test mà không lọt bản sao giữa hai tập.
2. **Xây 3 Pipeline cơ sở trong cùng một khung đánh giá**: so sánh `TF-IDF(1g) + MultinomialNB`, `TF-IDF(1,2g) + LogisticRegression` và `TF-IDF(1,2g) + LinearSVC`.
3. **Thiết kế tập Challenge Set thực tế chưa từng thấy**: tự viết 6-10 câu mới ngoài CSV chứa phủ định (`"không tốt"`), tương phản (`"giao nhanh nhưng sản phẩm lỗi"`) và từ đồng nghĩa mới.
4. **Kiểm tra lỗi bằng Confusion Matrix & Từ khóa `coef_`**: đọc từng câu dự đoán sai trên Challenge Set để biết lỗi đến từ thiếu Bigram, thiếu từ vựng OOV hay hạn chế cộng tuyến tính trọng số của mô hình tuyến tính.
5. **Quyết định giữ hay nâng cấp**: dùng mô hình truyền thống làm tầng lọc nhanh tuyến đầu nếu đạt yêu cầu SLA, chỉ chuyển các ca phân vân (điểm quyết định gần 0) sang Transformer/LLM ở tầng 2.

## Tổng kết nhanh

- Đánh giá trên `product_reviews_vi.csv` bằng `train_test_split` ngẫu nhiên làm rò rỉ tới `24` câu trùng giữa Train và Test; dùng `GroupShuffleSplit` đưa số câu trùng về `0`.
- Đóng gói `TfidfVectorizer` + mô hình phân loại vào `Pipeline` giúp huấn luyện trên CPU chỉ mất vài mili-giây và đảm bảo công bằng khi đánh giá.
- `TF-IDF + LogisticRegression / LinearSVC` dễ giải thích nhờ kiểm tra trực tiếp từ khóa có trọng số âm/dương mạnh nhất (`coef_`).
- Khi gặp câu có cấu trúc tương phản hai vế (*"Giao hàng nhanh nhưng sản phẩm bên trong bị lỗi nặng"*), mô hình tuyến tính dựa trên tổng trọng số n-gram dễ bị kéo sai về Tích cực, đánh dấu điểm chuyển giao hợp lý sang Transformer/LLM.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-03.py](file:///examples/nlp/nlp-03.py) thực hành quy trình phân loại cảm xúc tiếng Việt chuẩn công nghiệp trên `datasets/product_reviews_vi.csv`:

- **Khối `split_audit`**: nạp CSV với cơ chế fallback GitHub, sau đó đặt phép chia `train_test_split` ngẫu nhiên cạnh `GroupShuffleSplit(groups=df["text"])` để đo số câu văn bản bị trùng chéo giữa Train và Test.
- **Khối `sklearn_pipelines`**: đóng gói 3 biến thể cổ điển (`MultinomialNB`, `LogisticRegression`, `LinearSVC`) vào `Pipeline`, huấn luyện đo thời gian `time_ms` và đánh giá đồng thời trên cả Group Test lẫn tập Challenge Set.
- **Khối `challenge_audit`**: chạy 8 câu chưa từng thấy (gồm câu đảo ý và cấu trúc `"nhưng"`), xuất `Confusion Matrix`, `classification_report`, in ra đúng các câu bị dự đoán nhầm cùng Top 5 từ khóa kéo mạnh nhất về hai cực Tiêu cực / Tích cực.

## Đọc kết quả thực tế

Khi chạy `examples/nlp/nlp-03.py`, kết quả thực nghiệm ghi nhận như sau:

```text
=== 1. Kiểm toán dữ liệu và chống trùng lặp mẫu ===
CSV: 300 dòng (28 câu duy nhất)
Naive split bị trùng văn bản giữa Train/Test: 24 câu
GroupShuffleSplit trùng văn bản           : 0 câu
Train=235 dòng (21 câu) | Test=65 dòng (7 câu)
```

So sánh hiệu năng 3 mô hình trên Group Test và unseen Challenge Set:
- `TF-IDF(1g) + MultinomialNB`: `group_test_acc = 0.7692`, `group_test_f1 = 0.7636`, `challenge_acc = 0.75`, `challenge_f1 = 0.75`, `time_ms = 6.57`.
- `TF-IDF(1,2g) + LogisticRegression`: `group_test_acc = 0.7692`, `group_test_f1 = 0.7636`, `challenge_acc = 0.75`, `challenge_f1 = 0.75`, `time_ms = 7.62`.
- `TF-IDF(1,2g) + LinearSVC`: `group_test_acc = 0.7692`, `group_test_f1 = 0.7636`, `challenge_acc = 0.75`, `challenge_f1 = 0.75`, `time_ms = 6.71`.

Phần kiểm toán lỗi (Error Analysis) trên 8 câu Challenge Set (`Confusion Matrix = [[3, 1], [1, 3]]`):
- Hai ca bị đoán nhầm lộ rõ giới hạn của mô hình đếm từ truyền thống:
  - `[Gold=0, Pred=1] Giao hang nhanh nhung san pham ben trong bi loi nang` (vế đầu `"Giao hang nhanh"` kéo điểm dương cộng dồn áp đảo vế sau `"bi loi"`).
  - `[Gold=1, Pred=0] Gia hop ly so voi chat luong, dong goi can than` (nhiều từ vựng mới ít xuất hiện trong 21 câu Train).
- Top từ khóa trọng số từ `LogisticRegression`:
  - Kéo về Tiêu cực: `['bi', 'bat', 'loi', 'hoi', 'cham']`.
  - Kéo về Tích cực: `['noi', 'dep', 'ho', 'tay', 'ro']`.

## AI Coding Practice

Dùng prompt dưới đây để AI xây dựng pipeline phân loại văn bản chống leakage:

```text
Viết script Python sử dụng scikit-learn Pipeline gồm TfidfVectorizer (ngram_range=(1, 2)) và LinearSVC / LogisticRegression để phân loại cảm xúc trên datasets/product_reviews_vi.csv (có fallback URL GitHub). Yêu cầu bắt buộc: chia Train/Test bằng GroupShuffleSplit trên cột text để chống trùng câu, in Confusion Matrix, liệt kê các mẫu dự đoán sai và trích Top 5 đặc trưng có trọng số coef_ dương/âm mạnh nhất.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Code có dùng `GroupShuffleSplit` hoặc lọc `drop_duplicates(subset=["text"])` trước khi chia tập thay vì `train_test_split` thô trên CSV có câu lặp không?
- [ ] `TfidfVectorizer` và bộ phân loại có nằm chung trong `Pipeline` thay vì fit rời bên ngoài không?
- [ ] Bảng đánh giá có báo cáo `Macro-F1` và `Confusion Matrix` thay vì chỉ in mỗi `Accuracy` không?
- [ ] Có đoạn kiểm tra các câu dự đoán sai thực tế (`Gold != Pred`) và trọng số `coef_` để giải thích mô hình không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Khi nào nâng cấp từ LinearSVC/LogisticRegression lên PhoBERT hoặc LLM

Phân tích lỗi ở trên giải thích chính xác hai ngưỡng chuyển giao kiến trúc:
1. **Bài toán cấu trúc tương phản (Contrast / Concession)**: câu `"Giao hang nhanh nhung san pham ben trong bi loi nang"` chứa cả tín hiệu tốt và xấu. Mô hình tuyến tính cộng điểm độc lập $\sum w_i x_i$ không hiểu liên từ `"nhưng"` làm vế sau mang trọng số quyết định cao hơn vế trước; trong khi cơ chế Self-Attention đa tầng của Transformer có thể chú ý trực tiếp vào tương tác giữa `"nhưng"` và `"lỗi nặng"`.
2. **Chiến lược Hybrid Cascade (Rẻ + Chính xác)**: trong thực tế vận hành khối lượng lớn, giữ `TF-IDF + LogisticRegression` ở tầng 1 (~7 ms CPU) để tự động phân loại các ca có độ tự tin cao (ví dụ xác suất $> 0.85$ hoặc $< 0.15$), và chỉ chuyển vùng phân vân `0.15..0.85` sang mô hình Transformer/LLM ở tầng 2 giúp tiết kiệm phần lớn chi phí GPU/API.

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chapter 4 (Naive Bayes, Sentiment) & Chapter 5 (Logistic Regression for Text Classification).
- `sklearn`: Tài liệu scikit-learn về `Pipeline`, `GroupShuffleSplit`, `LinearSVC`, `LogisticRegression` và Working With Text Data.
