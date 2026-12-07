---
id: nlp-01
slug: text-representation-preprocessing
course: nlp
order: 1
title: Tiền xử lý văn bản và tiếng Việt thực chiến
englishTitle: Text & Vietnamese Preprocessing
difficulty: beginner
estimatedMinutes: 11
prerequisites:
  - fnd-03
tags:
  - unicode
  - nfc
  - vietnamese-nlp
  - text-cleaning
sources:
  - slp3
  - hf-nlp
libraries:
  - pandas
  - python
objectives:
  - Hiểu bản chất bảng mã Unicode NFC vs NFD trong tiếng Việt và chuẩn hóa nhất quán trước khi tách từ.
  - Xử lý làm sạch HTML, URL, khoảng trắng, ghép từ cơ bản và nhận diện bẫy stopword làm mất tín hiệu phủ định ("không").
  - Kiểm toán chất lượng tập dữ liệu thật product_reviews_vi.csv (null, trùng lặp mẫu) và dựng từ điển chỉ fit trên tập Train.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khi thu thập bình luận từ sàn thương mại điện tử hoặc hệ thống hỗ trợ khách hàng (`datasets/product_reviews_vi.csv`), văn bản thực tế không hề sạch như sách giáo khoa: cùng một chữ *"hòa"* gõ từ bàn phím Windows và macOS có thể mang hai mã Unicode khác nhau khiến từ điển không nhận ra là cùng một từ; bình luận có thể dính thẻ HTML, URL, khoảng trắng thừa, hoặc lặp đi lặp lại cùng một mẫu câu.

Nếu chạy thẳng bộ lọc stopword tiếng Việt có sẵn trên mạng mà xóa nhầm từ `"không"`, câu tiêu cực *"không thấy phản hồi rất thất vọng"* lập tức biến thành nghĩa hoàn toàn sai lệch. Tiền xử lý đúng cách là bước quyết định độ tin cậy của toàn bộ pipeline NLP phía sau.

## Lý thuyết đủ dùng

![Pipeline tiền xử lý văn bản tiếng Việt: Unicode NFC, tách từ và xây dựng từ điển](/diagrams/nlp-01.svg)

**Quan sát hình:** Văn bản thô đi qua chuẩn hóa **Unicode NFC** để gom các dấu tách rời thành ký tự dựng sẵn duy nhất, tiếp theo là làm sạch regex (HTML, URL, khoảng trắng), rồi phân tách đơn vị từ (hoặc cụm từ ghép) và cuối cùng chuyển sang chuỗi ID theo bộ từ điển chỉ được học từ tập huấn luyện.

Ba nguyên tắc quan trọng trong tiền xử lý tiếng Việt thực chiến:
1. **Unicode NFC vs NFD**:
   - **NFC** (Normalization Form Canonical Composition): chữ `"à"` được biểu diễn bằng 1 code point `U+00E0`.
   - **NFD** (Normalization Form Canonical Decomposition): chữ `"à"` bị tách thành 2 code point `'a'` (`U+0061`) + dấu huyền tổ hợp (`U+0300`). Nhìn trên màn hình hoàn toàn giống nhau nhưng phép so sánh `==` trả về `False` và tách từ bị vỡ vụn.
2. **Tách từ tiếng Việt (Word Segmentation) theo bài toán**:
   - Tiếng Việt phân tách khoảng trắng theo *âm tiết*, không theo *từ* (`"giao hàng"` gồm 2 âm tiết tạo nên 1 từ ghép).
   - Với các mô hình cổ điển (TF-IDF, LinearSVC) hay PhoBERT vốn huấn luyện trên văn bản đã nối dấu gạch dưới (`giao_hàng`, `thất_vọng`), bước tách từ ghép rất hữu ích. Ngược lại, với các mô hình đa ngôn ngữ subword (XLM-RoBERTa, LLM BPE), thường giữ nguyên văn bản đã chuẩn hóa NFC mà không nối `_`.
3. **Cẩn trọng khi lọc Stopword & Chống rò rỉ từ điển**:
   - Tuyệt đối không xóa mù quáng nhóm từ phủ định (`"không"`, `"chưa"`, `"chẳng"`, `"ít"`) trong bài toán Sentiment Analysis.
   - Bộ từ điển `word2id` chỉ được **fit trên Train**; mọi từ lạ ở Test/Production phải ánh xạ về `<UNK>` (`1`), còn vị trí đệm dùng `<PAD>` (`0`).

**Khi nào nên dùng và không nên dùng:**

| Bước tiền xử lý | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| `unicodedata.normalize("NFC", text)` | Mọi hệ thống NLP tiếng Việt từ thu thập web, chat, đến đánh giá sản phẩm | Không có ngoại lệ, luôn bật làm bước đầu tiên |
| Xóa dấu / bỏ từ phủ định | Không bao giờ bỏ từ phủ định trong phân tích cảm xúc | Khi xây dựng tìm kiếm không dấu chuyên biệt thì mới tạo thêm một cột không dấu song song thay vì ghi đè bản gốc |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| Python `unicodedata` + `re` | Chuẩn hóa NFC và làm sạch thẻ HTML, URL, khoảng trắng | `unicodedata.normalize("NFC", text)`, `re.sub()` | Input: `str` thô; Output: `str` sạch | Quên chuẩn hóa NFC trước bước regex hoặc tách từ khiến chuỗi NFD bị rớt dấu | Thư viện `ftfy` sửa lỗi mã hóa hỏng nặng |
| `underthesea` / `pyvi` (Môi trường thực tế) | Tách từ tiếng Việt chính xác theo ngữ cảnh (`giao hàng` -> `giao_hàng`) | `underthesea.word_tokenize(..., format="text")`, `ViTokenizer.tokenize()` | Input: câu NFC; Output: câu đã nối `_` | Tốc độ chậm hơn tách âm tiết thuần; phải kiểm tra đồng bộ với tokenizer mô hình (PhoBERT cần nối `_`, còn XLM-R thì không) | Thuật toán Longest Matching tự cài bằng từ điển miền |
| `pandas` | Đọc CSV, phát hiện giá trị thiếu (`isna`) và kiểm toán trùng lặp mẫu (`nunique`) | `pd.read_csv()`, `drop_duplicates()`, `isna().sum()` | Input: file CSV; Output: `DataFrame` đã làm sạch/gắn cờ | Chia Train/Test trước khi kiểm tra trùng mẫu làm lọt cùng một đánh giá vào cả hai tập | Thư viện `polars`, `datasets` |

## Workflow thực tế

1. **Khảo sát dữ liệu ngay từ đầu**: kiểm tra số dòng, `Nulls`, số câu duy nhất (`nunique`) trên `datasets/product_reviews_vi.csv` để phát hiện mẫu lặp.
2. **Chuẩn hóa Unicode NFC và làm sạch nhiễu**: đưa toàn bộ văn bản về NFC, xóa HTML tag, URL và chuẩn hóa khoảng trắng.
3. **Quyết định giữ dấu và từ phủ định**: nếu bài toán là Sentiment Analysis, giữ nguyên `"không"`, `"chưa"`, `"ít"` trong từ điển; tách từ ghép có kiểm soát bằng thư viện (`underthesea`/`pyvi`) hoặc Longest Matching.
4. **Fit `TextTokenizer` chỉ trên Train**: gán `<PAD>=0`, `<UNK>=1`, biến đổi tập Train và Test thành tensor ID có chiều dài chuẩn `max_len`.
5. **Kiểm tra Top token và ngoại lệ**: in ra các câu sau xử lý và danh sách Top token phổ biến nhất để chắc chắn không có nhiễu sót lại (như `</br>`, `http`, hay mã lỗi định dạng).

## Tổng kết nhanh

- Luôn chuẩn hóa Unicode **NFC** ở đầu mọi pipeline NLP tiếng Việt để thống nhất độ dài chuỗi và khớp từ điển.
- Chỉ xóa stopword không mang sắc thái; giữ nguyên các từ phủ định (`"không"`, `"chưa"`, `"chẳng"`) trong phân tích cảm xúc.
- Khảo sát kỹ `product_reviews_vi.csv` cho thấy có nhiều dòng lặp mẫu, cần kiểm toán trước khi chia tập huấn luyện.
- Chỉ fit từ điển `word2id` trên tập Train, dùng `<UNK>` cho từ lạ ở tập Test để tránh rò rỉ dữ liệu.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-01.py](file:///examples/nlp/nlp-01.py) minh họa đầy đủ 3 bước tiền xử lý tiếng Việt trên CPU không cần cài thêm thư viện nặng bên ngoài:

- **Khối `unicode_norm`**: `inspect_unicode_forms` so sánh trực tiếp độ dài mã `len()` và phép bằng giữa bản NFC và NFD của cùng chữ *"hòa"*, đồng thời `clean_vietnamese_text` khử thẻ HTML (`<b>...</b>`), URL và dấu câu nhiễu sau khi chuẩn hóa NFC.
- **Khối `segmentation_stopwords`**: tự cài bộ tách từ tham lam `longest_matching_segment` cho cụm từ ghép (như `giao_hàng`, `thất_vọng`, `bảo_hành`) và chứng minh trực quan sự khác biệt giữa việc giữ từ phủ định (`keep_negations=True`) với việc lọc nhầm `"khong"` khỏi câu.
- **Khối `vocab_audit`**: đọc `datasets/product_reviews_vi.csv` (có fallback URL GitHub cho Colab), thống kê số dòng, số giá trị null, số mẫu câu duy nhất, sau đó chỉ `fit` lớp `TextTokenizer` trên 20 câu duy nhất đầu tiên và `encode` một câu Test thực tế.

## Đọc kết quả thực tế

Khi chạy `examples/nlp/nlp-01.py`, đầu ra xác thực cho thấy:

```text
=== 1. Kiểm tra Unicode NFC vs NFD cho tiếng Việt ===
NFC len=5, NFD len=7, equal_raw=False, after_nfc=True
Chuỗi nhiễu NFD -> Token sạch: ['giao_hàng', 'quá', 'chậm', 'tại', 'rất', 'thất_vọng']
```

- Khi chưa chuẩn hóa, `"hòa"` dạng NFC và NFD khác độ dài chuỗi (`5` vs `7` code point) và `equal_raw = False`; sau `unicodedata.normalize("NFC", ...)` chúng khớp hoàn toàn (`after_nfc = True`).
- Ở phép thử bẫy stopword trên câu *"nhắn tin hỏi bảo hành không thấy phản hồi rất thất vọng"*: giữ từ phủ định vẫn còn nguyên tín hiệu `'khong'`, còn xóa nhầm `'khong'` biến câu thành `'nhan tin hoi bao_hanh thay phan hoi rat that_vong'`, đảo ngược ý nghĩa câu gốc.

Kết quả kiểm toán tập `datasets/product_reviews_vi.csv`:
- `Shape: (300, 5) | Nulls: 0 | Câu duy nhất: 28 | Trùng lặp mẫu: 272`.
- Độ dài token trung bình trên 28 câu duy nhất là `10.07` (`min=8, max=13`).
- Bộ từ điển fit trên 20 câu duy nhất đầu có kích thước `|V| = 152`.
- Ví dụ mã hóa câu Test `[21]` (`'giao_hang trong ngay dong_goi can than san_pham xuat sac'`) cho chuỗi 14 ID đã đệm `<PAD>=0` ở cuối: `[10, 34, 12, 9, 5, 32, 15, 37, 14, 0, 0, 0, 0, 0]`.

## AI Coding Practice

Sử dụng prompt sau để AI sinh hàm tiền xử lý tiếng Việt an toàn:

```text
Viết module Python tiền xử lý bình luận tiếng Việt gồm: (1) hàm clean_text chuẩn hóa Unicode NFC, xóa HTML/URL và chuẩn hóa khoảng trắng; (2) hàm lọc stopword nhưng bắt buộc giữ lại danh sách từ phủ định tiếng Việt ('không', 'chưa', 'chẳng', 'ít', 'khong'); (3) lớp TextTokenizer đặt <PAD>=0, <UNK>=1 và chỉ fit trên dữ liệu Train, kèm code kiểm toán số dòng trùng lặp khi đọc file CSV.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Bước `unicodedata.normalize("NFC", ...)` có chạy đầu tiên trước các hàm regex và tách từ không?
- [ ] Danh sách stopword có lỡ chứa các từ phủ định (`không`, `chưa`, `chẳng`, `ít`) không?
- [ ] Phương thức `fit` của từ điển có bị gọi nhầm trên toàn bộ tập dữ liệu trước khi tách Train/Test không?
- [ ] Khi mã hóa văn bản có từ lạ ở tập Test, code có map an toàn về `unk_id` thay vì ném `KeyError` không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Giải phẫu cấu tạo âm tiết tiếng Việt và tách từ tham lam (Longest Matching)

Một chuỗi tiếng Việt không có khoảng trắng ranh giới giữa hai từ ghép mà dùng khoảng trắng ngăn cách từng **âm tiết** (morphosyllable). Ví dụ `"tôi học trí tuệ nhân tạo"` gồm 6 âm tiết nhưng chỉ có 4 đơn vị nghĩa: `tôi`, `học`, `trí_tuệ`, `nhân_tạo`. Thuật toán **Maximum Matching / Longest Matching** quét từ trái sang phải (Forward) hoặc phải sang trái (Backward), ưu tiên ghép cửa sổ dài tối đa $k$ âm tiết (thường $k = 3$ hoặc $4$) nếu cụm đó nằm trong từ điển ghép. Tuy nhiên khi gặp câu nhập nhằng ngữ nghĩa như *"tốc độ truyền thông tin"*, mô hình học máy xác suất (CRF hoặc BiLSTM trong `underthesea`) cần xét ngữ cảnh để chọn `"truyền thông" + "tin"` hay `"truyền" + "thông tin"`.

### Khi nào KHÔNG nên nối dấu gạch dưới cho tiếng Việt

Nối dấu gạch dưới (`giao_hàng`) rất tốt cho Bag-of-Words, TF-IDF và PhoBERT (`vinai/phobert-base-v2`, vốn được pretrain trên ngữ liệu đã tách từ bằng `VnCoreNLP`). Ngược lại, nếu bạn dùng mô hình đa ngôn ngữ hiện đại như `xlm-roberta-base`, `Qwen`, `Llama`, `Gemini` hoặc `GPT`, vốn được huấn luyện trên văn bản tiếng Việt tự nhiên **có dấu cách bình thường**, việc chèn thêm hàng loạt dấu `_` sẽ làm các subword quen thuộc bị phá vỡ thành những token lạ, làm tăng vọt số token và giảm chất lượng suy luận.

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chapter 2: Regular Expressions, Normalization, Word Tokenization and Edit Distance.
- `hf-nlp`: Hugging Face NLP Course, phần Normalization, Pre-tokenization và chuẩn bị dữ liệu văn bản trước khi đưa vào mô hình.
