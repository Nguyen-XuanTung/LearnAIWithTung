---
id: nlp-06
slug: sequence-labeling
course: nlp
order: 5
title: Named Entity Recognition (NER) thực hành
englishTitle: Practical Named Entity Recognition
difficulty: intermediate
estimatedMinutes: 14
prerequisites:
  - nlp-01
  - dl-17
tags:
  - ner
  - bio-tagging
  - sequence-labeling
sources:
  - slp3
  - hf-nlp
libraries:
  - torch
  - scikit-learn
playground: null
objectives:
  - Hiểu lược đồ gán nhãn BIO (Begin, Inside, Outside) trong bài toán nhận diện thực thể tên riêng NER.
  - Phân biệt rõ bẫy Token Accuracy cao giả tạo với thước đo chuẩn Span-level Entity F1 và đếm chuyển nhãn BIO bất hợp lệ.
  - Đối chiếu trực tiếp mô hình đặc trưng ngữ cảnh lân cận (sklearn LogReg), PyTorch UniLSTM và PyTorch BiLSTM trong nhận diện thực thể phụ thuộc ngữ cảnh hai chiều.
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Trong trích xuất thông tin từ hóa đơn, tin nhắn đặt hàng hay hợp đồng, doanh nghiệp cần tự động bóc tách đúng **cụm thực thể** (như `[PER Nguyễn Văn An]`, `[ORG Công ty ABC]`, `[LOC Hà Nội]`) chứ không chỉ phân loại cả câu. Khác với bài `nlp-03` gán 1 nhãn cho cả câu, bài toán **NER (Named Entity Recognition)** phải gán 1 nhãn cho từng vị trí từ $t$ và giữ nguyên ranh giới bắt đầu/kết thúc của cụm nhiều từ.

Nếu đánh giá mô hình NER bằng tỷ lệ đúng từng từ (`Token Accuracy`), bạn rất dễ bị đánh lừa: vì phần lớn các từ trong câu đều mang nhãn `O` (`Outside`), một mô hình đoán sai ranh giới `[PER Nguyễn] [PER Văn An]` thành hai thực thể rời rạc hoặc bỏ sót từ cuối vẫn đạt `Token Accuracy` trên 70% trong khi toàn bộ thực thể rút trích đều hỏng!

## Lý thuyết đủ dùng

![Lược đồ BIO tagging, Span F1 và kiến trúc BiLSTM trong NER](/diagrams/nlp-06.svg)

**Quan sát hình:** Mỗi thực thể nhiều từ được mã hóa theo chuẩn **BIO**: từ đầu cụm gán `B-TYPE` (Begin), các từ tiếp theo cùng thực thể gán `I-TYPE` (Inside), và các từ ngoài thực thể gán `O` (Outside). Khi giải mã ngược lại thành span thực thể `(start, end, TYPE)`, cả cặp ranh giới lẫn loại thực thể đều phải khớp chính xác 100% mới được tính là đúng.

Hai điểm cốt lõi khi làm NER thực hành:
1. **Token Accuracy vs Span-level Entity F1 & Lỗi chuyển tiếp BIO**:
   - **Span F1** đối chiếu tập các bộ ba `(start, end, entity_type)` giữa nhãn chuẩn và dự đoán:

$$
\text{Span F1} = \frac{2 \cdot \text{Precision}_{\text{span}} \cdot \text{Recall}_{\text{span}}}{\text{Precision}_{\text{span}} + \text{Recall}_{\text{span}}}
$$

   - **Illegal BIO Transitions**: các chuyển nhãn như `O -> I-PER` (nhảy thẳng vào `I-` mà không có `B-`) hoặc `B-ORG -> I-PER` (đổi loại thực thể giữa chừng) là lỗi cấu trúc cần theo dõi (trong sản xuất dùng tầng CRF hoặc giải mã có ràng buộc để triệt tiêu).
2. **Tại sao ngữ cảnh bên phải quan trọng (`UniLSTM` vs `BiLSTM`)**:
   - Xét cụm *"Nam làm ở Ngân hàng ABC"* vs *"Nam đi du lịch ở Nam Định"*: chỉ đọc bên trái từ đầu câu tới từ *"Nam"* không đủ phân biệt người (`PER`) hay địa danh (`LOC`), mà phải đọc cả từ đứng sau nó.
   - **UniLSTM** chỉ đọc từ trái sang phải nên mù ngữ cảnh bên phải; **BiLSTM** (hoặc Encoder 2 chiều như BERT/PhoBERT) ghép trạng thái ẩn $\overrightarrow{h}_t$ và $\overleftarrow{h}_t$ tại mỗi bước $t$, nhìn trọn cả câu trước khi quyết định nhãn.

**Khi nào nên dùng và không nên dùng:**

| Kiến trúc | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| `Sklearn` Feature Baseline (`+-1` token context) | Cần mô hình siêu nhanh chạy CPU cho mẫu câu quy tắc gọn, ít lệ thuộc khoảng cách xa | Thực thể phức tạp cần phụ thuộc ngữ cảnh dài hơn cửa sổ +-1 |
| `BiLSTM` / Pretrained `PhoBERT` Token Classification | Cần khai thác đầy đủ ngữ cảnh hai chiều trái và phải, xử lý tốt ranh giới BIO thực thể tiếng Việt | Chưa chuẩn hóa tách từ đồng bộ với bộ gán nhãn khiến ranh giới span bị lệch |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `torch` (`nn.LSTM`) | Xây dựng mô hình UniLSTM và BiLSTM (`bidirectional=True`) | `nn.Embedding(..., padding_idx=0)`, `nn.LSTM(..., bidirectional=True)` | Input: tensor ID câu `(B, T)`; Output: logits `(B, T, num_tags)` | Dùng `CrossEntropyLoss()` mà quên đặt `ignore_index=PAD_TAG_ID` làm mất cân bằng gradient ở phần đệm | `transformers` `AutoModelForTokenClassification` (PhoBERT NER) |
| `scikit-learn` | Tạo mô hình cơ sở phân loại từng token với đặc trưng ngữ cảnh lân cận `+-1` | `DictVectorizer`, `LogisticRegression`, `make_pipeline` | Input: danh sách dict đặc trưng token; Output: chuỗi nhãn BIO | Rò rỉ câu giữa Train/Test hoặc không dùng `+-1` ngữ cảnh làm mô hình đoán mù theo từ đơn | `sklearn-crfsuite` |
| `seqeval` (Môi trường thực tế) | Tính chuẩn xác Precision, Recall, Span-level F1 theo từng loại thực thể từ chuỗi BIO | `f1_score(y_true, y_pred)`, `classification_report` | Input: `list[list[str]]` nhãn BIO; Output: Span F1 từng lớp | Dùng nhầm `sklearn.metrics.f1_score` theo từng token thay vì chấm toàn bộ span thực thể | Hàm `compute_span_f1` tự cài trong bài |

## Workflow thực tế

1. **Chuyển span sang chuỗi nhãn BIO**: kiểm tra kỹ xem các cụm có chồng chéo hoặc dính khoảng trắng đầu/cuối trước khi gán `B-` / `I-` không.
2. **Thiết kế hàm chấm Span F1 và bộ đếm Illegal BIO**: luôn dùng hai chỉ số này thay cho `Token Accuracy` trong suốt quá trình thí nghiệm.
3. **Chạy Baseline nhanh với ngữ cảnh `+-1` (`DictVectorizer` + `LogReg`)**: đánh giá mức sàn tốc độ cao trước khi huấn luyện mạng nơ-ron.
4. **Huấn luyện PyTorch `BiLSTM` kèm `ignore_index=PAD_TAG_ID`**: kiểm soát không để token `<PAD>` làm nhiễu hàm mất mát và đối chiếu trực tiếp với `UniLSTM` trên tập có nhập nhằng ngữ cảnh bên phải.
5. **Kiểm tra định tính ca lỗi BIO**: phát hiện các chuỗi chuyển nhãn `O -> I-` để cân nhắc thêm tầng hậu kiểm ràng buộc hợp lệ hoặc nâng cấp lên PhoBERT NER.

## Tổng kết nhanh

- Đừng bao giờ tin tưởng riêng `Token Accuracy` trong NER: một dự đoán sai lệch ranh giới thực thể vẫn cho Token Accuracy cao (`0.7143`) trong khi `Span F1` tụt thê thảm (`0.3333`).
- Chuẩn BIO (`B-`, `I-`, `O`) cho phép tách rạch ròi hai thực thể cùng loại đứng sát nhau và phát hiện chuyển nhãn bất hợp lệ (`O -> I-`).
- `UniLSTM` mù ngữ cảnh tương lai bên phải nên sụt giảm mạnh xuống `SpanF1 = 0.6452` và sinh tới `33` lỗi chuyển nhãn bất hợp lệ trên tập kiểm chứng, trong khi `BiLSTM` đạt `SpanF1 = 1.0000` và `0` lỗi chuyển nhãn.
- Ở bài toán thật tiếng Việt có từ vựng mở rộng ngoài từ điển, nâng cấp trực tiếp từ BiLSTM sang `AutoModelForTokenClassification` (PhoBERT / XLM-R) ở bài `nlp-10` là bước tiếp theo tự nhiên.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-06.py](file:///examples/nlp/nlp-06.py) cài đặt đầy đủ vòng đời thực hành NER trên CPU:

- **Khối `bio_span_metrics`**: viết hai chiều chuyển đổi `spans_to_bio` <-> `bio_to_spans`, hàm đếm chuyển nhãn lỗi `count_illegal_bio_transitions` (nhảy thẳng `O -> I-` hoặc đổi loại `B-A -> I-B`), và hai thước đo `compute_token_accuracy` vs `compute_span_f1` để chứng minh sự chênh lệch trên ví dụ chuẩn đoán sai ranh giới.
- **Khối `ner_dataset`**: tạo tập dữ liệu NER tiếng Việt gồm nhiều mẫu câu chứa tên riêng nhập nhằng ngữ cảnh bên phải (ví dụ từ *"Nam"* hay *"Bình"* có thể là `PER` hoặc `LOC`/`ORG` tùy cụm từ đi ngay sau nó), tách chuẩn Train/Val (108 câu Val).
- **Khối `bilstm_vs_sklearn`**: so sánh công bằng 3 mô hình trên cùng tập Validation: `Sklearn LogReg (+-1)` dùng `DictVectorizer` với cửa sổ từ trái/phải, `PyTorch UniLSTM` (`bidirectional=False`) và `PyTorch BiLSTM` (`bidirectional=True`, `ignore_index=PAD_TAG_ID`).

## Đọc kết quả thực tế

Kết quả chạy `examples/nlp/nlp-06.py` minh họa sắc nét hai bài học quan trọng nhất của NER:

```text
=== 1. Kiểm chứng Token Accuracy vs Span F1 ===
Token Accuracy=0.7143 (cao giả tạo!) vs Span F1={'precision': 0.3333, 'recall': 0.3333, 'span_f1': 0.3333}

=== 2. So sánh trên tập Validation (108 câu) ===
  Sklearn LogReg (+-1)   | TokenAcc=1.0000 | SpanF1=1.0000 | IllegalBIO=0
  PyTorch UniLSTM        | TokenAcc=0.8986 | SpanF1=0.6452 | IllegalBIO=33
  PyTorch BiLSTM         | TokenAcc=1.0000 | SpanF1=1.0000 | IllegalBIO=0
```

Nhìn vào bảng đối chiếu trên 108 câu Validation:
- `PyTorch UniLSTM` chỉ đạt `TokenAcc = 0.8986` (nhìn thoáng tưởng gần 90% là tốt!), nhưng khi chấm đúng thước đo thực thể thì `SpanF1` chỉ còn `0.6452` và phát sinh `33` chuyển nhãn BIO bất hợp lệ do không nhìn được từ đứng sau để giải mã nhập nhằng.
- Cả `Sklearn LogReg (+-1)` (nhờ nhận được đặc trưng từ kế tiếp `+1`) lẫn `PyTorch BiLSTM` (nhờ chạy hai chiều trái-phải) đều đạt `TokenAcc = 1.0000`, `SpanF1 = 1.0000` và `IllegalBIO = 0` trên bộ kiểm chứng này.

## AI Coding Practice

Dùng prompt dưới đây để nhờ AI tạo khung chấm điểm Span F1 và mô hình NER BiLSTM sạch lỗi padding:

```text
Viết script Python cài đặt: (1) hàm chuyển đổi BIO sang tập span (start, end, type) và tính Span-level F1 cùng số lượng chuyển nhãn BIO bất hợp lệ (O -> I- hoặc đổi loại); (2) lớp PyTorch BiLSTMTagger (nn.Embedding có padding_idx=0, nn.LSTM bidirectional=True) huấn luyện với CrossEntropyLoss(ignore_index=PAD_TAG_ID) và loại bỏ hoàn toàn vị trí đệm khi giải mã nhãn trên tập validation.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Có tách rạch ròi thước đo `Span F1` khỏi `Token Accuracy` không?
- [ ] Hàm `CrossEntropyLoss` có đặt đúng `ignore_index=PAD_TAG_ID` và lúc dự đoán trên Validation có cắt đúng theo độ dài câu thật thay vì tính cả `<PAD>` không?
- [ ] Khi chạy `bio_to_spans`, mô hình có xử lý trường hợp đang mở một thực thể `B-PER` rồi gặp ngay `B-PER` khác đứng sát cạnh mà không bị gộp thành một thực thể lớn không?
- [ ] Trong lớp BiLSTM, đã bật `batch_first=True` nhất quán với hình dạng tensor `(B, T)` chưa?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Giải phẫu ràng buộc CRF trên đỉnh BiLSTM / PhoBERT

Ngay cả với BiLSTM rất tốt trên câu ngắn, đầu ra softmax độc lập tại mỗi bước $t$ vẫn có thể sinh ra chuỗi lỗi như `B-PER -> I-LOC` ở những câu dài nhiễu. Lớp **Conditional Random Field (BiLSTM-CRF)** bổ sung ma trận điểm chuyển tiếp $T \in \mathbb{R}^{K \times K}$ học xác suất hợp lệ giữa nhãn $y_{t-1}$ và $y_t$, rồi dùng thuật toán Viterbi tìm chuỗi nhãn toàn cục có tổng điểm cao nhất. Trong thực tế với Transformer lớn như PhoBERT, chỉ cần lớp Linear trên từng token đã cho tỷ lệ lỗi chuyển BIO cực thấp nhưng vẫn thường kèm một bước hậu kiểm hoặc ép `I-` hợp lệ khi giải mã.

### Từ BiLSTM đến Fine-tuning PhoBERT NER

Mô hình BiLSTM tự train từ đầu bị giới hạn trong từ điển nhỏ học từ tập gán nhãn NER (thường chỉ vài nghìn câu, rất đắt công gán nhãn). Khi đưa vào dữ liệu doanh nghiệp thật nhiều tên riêng mới chưa thấy bao giờ, cách làm chuẩn là thay tầng nhúng + BiLSTM bằng **PhoBERT / XLM-RoBERTa** + lớp `nn.Linear(hidden_size, num_tags)`. Vì bài toán lúc này chia theo *subword*, lưu ý phải chỉ định đúng quy tắc căn nhãn: thường chỉ chấm loss trên subword đầu tiên của mỗi từ (các subword theo sau gán `ignore_index = -100`).

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chapter 8: Sequence Labeling for Parts of Speech and Named Entities (BIO tagging, BiLSTM, CRF, Span F1).
- `hf-nlp`: Hugging Face NLP Course, Chapter 7: Token Classification (NER pipeline, chuẩn bị nhãn subword và thư viện `seqeval`).
