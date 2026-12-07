---
id: nlp-12
slug: end-to-end-nlp-project
course: nlp
order: 9
title: Dự án NLP hoàn chỉnh tiếng Việt
englishTitle: End-to-End Vietnamese NLP Project
difficulty: intermediate
estimatedMinutes: 16
prerequisites:
  - nlp-03
  - nlp-09
  - nlp-11
tags:
  - project
  - vietnamese-nlp
  - sentiment
  - semantic-search
sources:
  - slp3
  - sklearn
  - hf-nlp
libraries:
  - pandas
  - scikit-learn
  - torch
playground: null
objectives:
  - Tổng hợp toàn bộ kỹ thuật NLP ứng dụng (NFC, chống trùng GroupShuffleSplit, subword/char-ngram, đối chiếu đa mô hình) vào một dự án phân tích phản hồi tiếng Việt hoàn chỉnh trên product_reviews_vi.csv.
  - Phân tích lỗi định lượng và định tính bằng Confusion Matrix trên unseen Challenge Set có cấu trúc tương phản và phủ định.
  - Lưu mô hình tốt nhất bằng joblib, kiểm chứng tính nhất quán lúc phục vụ (train-serve parity) và mở rộng tìm phản hồi tương tự cho CSKH.
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Sau 8 bài học bắt buộc từ tiền xử lý tiếng Việt, TF-IDF, phân loại, Embeddings, NER, BPE, BERT đến tìm kiếm ngữ nghĩa, đây là dự án tổng hợp cuối Module 10 giải quyết trọn vẹn bài toán thực tế cho doanh nghiệp thương mại điện tử: xây dựng hệ thống **Phân loại cảm xúc + Gợi ý phản hồi tương tự cho đội CSKH** từ `datasets/product_reviews_vi.csv`.

Một dự án NLP thực thụ trong sản xuất không dừng lại ở việc gọi `.fit()` xong rồi in một con số Accuracy. Nó phải giải quyết trọn 5 khâu liên hoàn:
1. Chuẩn hóa Unicode NFC + tách tập chống trùng lặp `GroupShuffleSplit`.
2. Tạo đặc trưng lai giữa từ và ký tự con (`word + char_wb`) để giảm tác động của từ lạ (OOV) và lỗi chính tả/không dấu.
3. Đối chiếu công bằng tốc độ và chất lượng giữa mô hình truyền thống (`TF-IDF + LogisticRegression / LinearSVC`) và mạng nơ-ron PyTorch (`NeuralSubwordClassifier`).
4. Phân tích lỗi (Error Analysis) qua Confusion Matrix trên Challenge Set mới ngoài CSV.
5. Đóng gói lưu đĩa bằng `joblib`, kiểm tra **Train-Serve Parity** (nạp lại dự đoán khớp tuyệt đối bản gốc) và xây công cụ tra cứu ca CSKH tương tự.

## Lý thuyết đủ dùng

![Kiến trúc dự án NLP hoàn chỉnh tiếng Việt: Tiền xử lý, đa mô hình, joblib và tìm kiếm tương tự](/diagrams/nlp-12.svg)

**Quan sát hình:** Luồng dự án đi từ nạp và lọc chống trùng `product_reviews_vi.csv`, qua khối tiền xử lý NFC + đặc trưng hỗn hợp từ/subword, rẽ sang nhánh huấn luyện so sánh (`TF-IDF + LogReg/LinearSVC` vs `PyTorch Neural Subword`), tổng hợp Error Analysis trên Challenge Set, xuất tệp triển khai `.joblib` bảo đảm trùng khớp dự đoán, và kết hợp tìm kiếm Cosine để gợi ý các ca khiếu nại tương tự cho nhân viên CSKH.

Ba nguyên tắc kỹ thuật hợp nhất cả Module 10 vào dự án này:
1. **Biểu diễn từ và Subword 3-gram (`word + c3`)**: mô hình tuyến tính khai thác `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)`, còn mạng `NeuralSubwordClassifier` kết hợp song song từ đơn và chuỗi ký tự con 3-gram có dấu biên (`c3:<w>`) để giữ sức chống chịu với từ mới OOV và biến thể không dấu.
2. **Tiêu chuẩn chọn mô hình triển khai (Accuracy vs Latency Trade-off)**: khi `TF-IDF + LogisticRegression` hoặc `LinearSVC` đạt cùng mức `Group Test F1 = 0.7636` và `Challenge F1 = 1.0` như mạng nơ-ron nhưng huấn luyện nhanh hơn **200-300 lần** (`5-8 ms` vs `1630 ms`) và chỉ nặng `11 KB`, ta ưu tiên đóng gói Pipeline tuyến tính nhẹ cho hệ thống CPU trước.
3. **Train-Serve Parity Check**: bất kỳ lỗi nhỏ nào trong hàm tiền xử lý ở khâu phục vụ (như quên chuẩn hóa NFC hoặc thiếu dấu gạch dưới) đều làm tụt chất lượng âm thầm. Đóng gói toàn bộ vào một file `joblib` duy nhất và assert chênh lệch xác suất bằng `0.000000` trước khi xuất xưởng giúp khóa chặt sự đồng nhất giữa lúc train và lúc serve.

**Khi nào nên dùng và không nên dùng:**

| Chiến lược triển khai | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| `joblib` `Pipeline` (`TfidfVectorizer(1,2)` + `LogisticRegression`) | Cần triển khai nhanh trên CPU/Docker nhẹ, độ trễ mili-giây, kích thước artifact vài chục KB và kiểm soát được mọi feature | Cần sinh câu trả lời tự do cho khách hàng hay phân tích tài liệu dài đa trang (khi đó chuyển sang Module 11 GenAI & RAG) |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scikit-learn` (`Pipeline`) | Đóng gói `TfidfVectorizer` và mô hình phân loại tuyến tính, đo Macro-F1 và Cosine | `Pipeline`, `TfidfVectorizer`, `LogisticRegression`, `LinearSVC`, `confusion_matrix` | Input: văn bản sạch; Output: nhãn, xác suất, cosine similarity | Tách rời khâu trích xuất đặc trưng khỏi mô hình lúc lưu đĩa dẫn tới lệch vectorizer khi phục vụ | `FeatureUnion` + `ColumnTransformer` (khi ghép thêm `char_wb` hoặc `category`) |
| `joblib` | Tuần tự hóa toàn bộ `Pipeline` thành tệp `.joblib` và kiểm tra Train-Serve Parity | `joblib.dump()`, `joblib.load()` | Input: sklearn `Pipeline`; Output: file nhị phân `.joblib` | Lưu trực tiếp hàm lambda ẩn danh không tuần tự hóa được qua pickle/joblib (nên dùng `FunctionTransformer` với hàm top-level hoặc vector hóa chuẩn) | `onnx` (`skl2onnx`) để chạy đa ngôn ngữ lập trình |
| `torch` | Xây dựng mạng `NeuralSubwordClassifier` (Embedding `word + c3` + Mean Pooling chuẩn hóa L2) | `nn.Embedding`, `F.normalize`, `F.cross_entropy` | Input: tensor ID subword 3-gram; Output: logits 2 lớp | Tăng kích thước mô hình quá lớn cho tập 21 câu mẫu làm overfit nhanh và chậm gấp hàng trăm lần | `PhoBERT` fine-tuned trên Colab GPU |
| `pandas` | Nạp và kiểm toán `product_reviews_vi.csv` kèm fallback GitHub URL | `pd.read_csv()`, `GroupShuffleSplit` | Input: CSV; Output: Train/Test không trùng lặp | Chạy trên Colab mà quên fallback URL khi không clone nguyên repo | `datasets` |

## Workflow thực tế

1. **Nạp & Kiểm toán dữ liệu**: dùng fallback URL cho Colab, tách Train/Test theo nhóm `df["text"]` để bảo đảm 0 câu rò rỉ.
2. **Thiết kế bộ đặc trưng chống OOV**: chuẩn hóa NFC + `sublinear_tf=True` ở Sklearn và kết hợp `word + c3` subword 3-gram ở Neural Subword Classifier.
3. **Huấn luyện & Lập bảng Benchmark**: ghi nhận đủ `group_test_f1`, `challenge_f1` và `train_ms` cho cả `TF-IDF + LogisticRegression`, `TF-IDF + LinearSVC` và `PyTorch Neural Subword`.
4. **Error Analysis trên Challenge Set**: chạy `confusion_matrix`, xem xét các ca phân loại đúng/sai để đánh giá độ bao phủ đối với câu chứa từ `"nhưng"` và phủ định.
5. **Xuất xưởng an toàn với `joblib` & Truy vấn CSKH tương tự**: lưu model xuống file tạm, tải lại và đối chiếu `P_orig == P_loaded`, kết hợp tra cứu Top-k phản hồi lịch sử tương tự giúp nhân viên phản hồi nhanh.

## Tổng kết nhanh

- Dự án kết hợp toàn bộ kiến thức Module 10: chuẩn hóa NFC, tách dữ liệu `GroupShuffleSplit`, biểu diễn `word + c3` subword giảm OOV, đối chiếu Sklearn vs PyTorch và phân tích lỗi.
- Trên `product_reviews_vi.csv`, cả 3 kiến trúc (`LogisticRegression`, `LinearSVC`, `Neural Subword`) cùng đạt `group_test_f1 = 0.7636` và `challenge_f1 = 1.0`, nhưng mô hình Sklearn chạy nhanh hơn hơn 200 lần (`5.03 - 8.32 ms` so với `1630.43 ms`).
- Đóng gói trọn bộ tiền xử lý và bộ phân loại bằng `joblib` tạo ra artifact gọn nhẹ `11,310 bytes` và đạt sự nhất quán tuyệt đối lúc nạp lại (`P_orig=0.321226 vs P_loaded=0.321226`).
- Hệ thống sẵn sàng kết nối tiếp sang Module 11 (`genai-llm`) để biến kết quả phân loại và tìm kiếm tương tự thành câu trả lời tự động có kiểm chứng bởi LLM + RAG.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-12.py](file:///examples/nlp/nlp-12.py) tập hợp trọn vẹn dự án cuối khóa trong 3 khối mô-đun rõ ràng:

- **Khối `vi_preprocessor`**: `preprocess_vietnamese_review` chuẩn hóa Unicode NFC, hạ chữ thường, làm sạch ký tự nhiễu nhưng giữ nguyên âm tiết và dấu tiếng Việt; `extract_word_and_char3` tách danh sách thống nhất gồm cả từ đơn lẫn mảnh ký tự 3-gram dạng `c3:<w>`.
- **Khối `neural_encoder`**: định nghĩa mạng PyTorch `NeuralSubwordClassifier` (mã hóa chuỗi token `word + c3` qua `nn.Embedding`, Masked Mean Pooling bỏ đệm `0`, chuẩn hóa L2 và lớp tuyến tính 2 đầu ra) cùng hàm `encode_subword_ids`.
- **Khối `train_compare_save`**: hoàn tất toàn bộ pipeline thực chiến từ nạp `datasets/product_reviews_vi.csv` (có fallback URL GitHub), huấn luyện so sánh 3 mô hình trên Group Test và 8 câu `Challenge Set`, in `Confusion Matrix`, đóng gói và nạp kiểm chứng lại qua `joblib.dump`/`joblib.load`, rồi dùng vector hóa tìm Top-2 phản hồi lịch sử tương tự cho ca CSKH mới.

## Đọc kết quả thực tế

Khi chạy `examples/nlp/nlp-12.py`, toàn bộ chỉ số từng giai đoạn thu được như sau:

```text
=== 1. Tổng quan dữ liệu product_reviews_vi.csv ===
CSV: (300, 5) | Train=235 (21 câu) | Test=65 (7 câu)

=== 2. So sánh mô hình trên Group Test & Challenge Set ===
                      model  group_test_f1  challenge_f1  train_ms
TF-IDF + LogisticRegression         0.7636           1.0      8.32
         TF-IDF + LinearSVC         0.7636           1.0      5.03
     PyTorch Neural Subword         0.7636           1.0   1630.43
```

Các kết quả kiểm chứng triển khai và phục vụ:
- Trên 8 câu Challenge Set (gồm câu đảo ý và phủ định), các mô hình đạt `Confusion Matrix = [[4, 0], [0, 4]]` (`challenge_f1 = 1.0`).
- Kiểm chứng lưu trữ và nạp lại (`Train-Serve Parity`): tệp `sentiment_vi_pipeline.joblib` chỉ nặng `11,310 bytes`, xác suất dự đoán trên câu mới trước khi lưu và sau khi nạp khớp chính xác tuyệt đối: `P_orig=0.321226 vs P_loaded=0.321226`.
- Khi nhân viên CSKH nhận phản hồi mới về lỗi pin/sạc, tính năng tìm kiếm phản hồi tương tự trả về hai ca lịch sử phù hợp nhất: `[score=0.5028] Pin tut nhanh, sac khong vao dien sau mot tuan su dung` và `[score=0.1143] Giao hang sieu nhanh, dong goi can than, san pham xuat sac`.

## AI Coding Practice

Dùng prompt sau để AI dựng khung dự án phân loại tiếng Việt hoàn chỉnh sẵn sàng đóng gói deploy:

```text
Viết dự án NLP hoàn chỉnh bằng Python sử dụng datasets/product_reviews_vi.csv (có fallback URL GitHub cho Colab): (1) tách Train/Test bằng GroupShuffleSplit trên cột text; (2) xây dựng Pipeline gồm FeatureUnion giữa word TfidfVectorizer(1,2) và char_wb TfidfVectorizer(3,4) đưa vào LogisticRegression và LinearSVC; (3) so sánh thêm với một NeuralSubwordClassifier PyTorch; (4) xuất file .joblib và viết unit test kiểm tra xác suất trước và sau khi joblib.load khớp 1e-9.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Có tách nhóm bằng `GroupShuffleSplit` trên `df["text"]` thay vì `train_test_split` thông thường không?
- [ ] Toàn bộ bước biến đổi `TfidfVectorizer` (`FeatureUnion`) có nằm bên trong đối tượng `Pipeline` trước khi gọi `joblib.dump` không (tránh lỗi quên lưu vectorizer)?
- [ ] Đã chạy bài kiểm tra xác suất `np.isclose(p_orig, p_loaded)` ngay sau `joblib.load` để bảo đảm Train-Serve Parity chưa?
- [ ] Có sử dụng thư mục tạm (`tempfile.TemporaryDirectory`) hoặc đường dẫn tương đối an toàn khi test xuất tệp `.joblib` thay vì xả rác vào thư mục gốc dự án không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Mở rộng từ `Product Reviews` sang Kiến trúc Hybrid CSKH + GenAI (Cầu nối Module 11)

Trong thực tế vận hành, hệ thống bạn vừa xây ở `nlp-12` đóng vai trò **bộ định tuyến tốc độ cao (Fast Router)** đặt ở cửa ngõ CSKH:
1. Hàng chục nghìn bình luận mỗi ngày đi qua `sentiment_vi_pipeline.joblib` trong chưa đầy 10 ms CPU, tự động phân loại cảm xúc (`0` / `1`) và gắn cờ ưu tiên các ca tiêu cực.
2. Những ca có xác suất nằm vùng biên không chắc chắn (ví dụ `0.35 <= p <= 0.65`) hoặc cần viết thư xin lỗi cá nhân hóa mới được chuyển tiếp sang đường ống GenAI (`gen-01`: Structured Output + `gen-03`: RAG chính sách hoàn tiền + `gen-05`: Output PII Guardrail).
3. Nhờ vậy doanh nghiệp vừa tối ưu 70%-80% chi phí gọi API LLM, vừa bảo đảm phản hồi tức thì cho đa số khách hàng.

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), tổng hợp quy trình tiền xử lý, biểu diễn văn bản, phân loại và đánh giá hệ thống NLP.
- `sklearn`: Tài liệu scikit-learn về `FeatureUnion`, `Pipeline`, `GroupShuffleSplit` và Model Persistence (`joblib`).
- `hf-nlp`: Hugging Face NLP Course, quy trình xây dựng dự án NLP thực tiễn và chuẩn bị bước chuyển tiếp sang mô hình LLM.
