---
id: nlp-01
slug: text-representation-preprocessing
course: natural-language-processing
order: 1
title: Biểu diễn và tiền xử lý văn bản tiếng Việt
englishTitle: Text Representation and Preprocessing
difficulty: beginner
estimatedMinutes: 25
prerequisites: [fnd-01]
tags: [unicode, tokenization, vietnamese-nlp]
sources: [slp3, hf-nlp]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững quy trình biến đổi văn bản tiếng Việt thô thành chuỗi chỉ số sạch sẵn sàng cho các mô hình xử lý ngôn ngữ tự nhiên:

1. Phân biệt rõ hai dạng chuẩn hóa Unicode `NFC` và `NFD` đối với dấu thanh tiếng Việt và biết cách đồng bộ dữ liệu trước khi xử lý.
2. Giải thích vì sao tách chuỗi theo khoảng trắng (`str.split()`) chỉ tách ở mức âm tiết mà không đủ cho từ ghép đa âm tiết tiếng Việt như `học_máy` hay `sinh_viên`.
3. Cài đặt pipeline làm sạch văn bản kết hợp bộ tách từ ghép bằng thuật toán khớp dài nhất (Longest Matching) từ trái sang phải.
4. Xây dựng từ điển ánh xạ token sang chỉ số nguyên (`token_to_id`), xử lý từ ngoài từ điển bằng `[UNK]`, đệm độ dài cố định bằng `[PAD]` và tránh rò rỉ dữ liệu từ tập kiểm thử.

## Kiến thức cần biết

Bài học này kế thừa kiến thức lập trình Python cơ bản ở bài `fnd-01`: bạn cần biết thao tác với `list`, `dict`, `set`, viết hàm `def` và tổ chức lớp mô hình theo giao diện `fit` rồi mới gọi phương thức biến đổi dữ liệu.

## Bài toán cần giải quyết

Giả sử bạn xây dựng hệ thống phân loại phản hồi sinh viên hoặc tìm kiếm tài liệu học phần bằng tiếng Việt. Dữ liệu thu thập về thường đến từ nhiều nguồn lẫn lộn như biểu mẫu web trên Windows, tệp văn bản xuất từ macOS, hay trích xuất từ file PDF. Hai cụm từ nhìn bằng mắt hoàn toàn giống nhau là `"tiếng Việt"` và `"tiếng Việt"` có thể cho kết quả so sánh `==` bằng `False` và độ dài `len()` khác nhau, khiến bộ lọc từ khóa bỏ sót dữ liệu một cách âm thầm.

Ngay cả khi bảng mã đã đồng nhất, một câu như `"Sinh viên nghiên cứu học máy"` nếu chỉ gọi `text.split()` sẽ bị cắt thành 6 mảnh rời `["Sinh", "viên", "nghiên", "cứu", "học", "máy"]`. Cách tách này xé lẻ nghĩa nguyên vẹn của `"sinh_viên"` và `"học_máy"`, làm mô hình dễ nhầm âm tiết `"máy"` trong `"học máy"` với `"máy tính"` hay `"máy móc"`. Tiền xử lý văn bản tiếng Việt giải quyết đồng thời cả hai nút thắt này trước khi chuyển chữ thành số.

## Ý tưởng cốt lõi

Quy trình đưa văn bản tiếng Việt vào máy tính gồm hai tầng biến đổi nối tiếp nhau: đồng bộ biểu diễn ký tự ở tầng mã hóa, rồi xác định đúng ranh giới đơn vị mang nghĩa ở tầng từ vựng.

### 1. Chuẩn hóa Unicode NFC và NFD cho dấu thanh tiếng Việt

Trong bảng mã Unicode, một chữ cái tiếng Việt có dấu như `"ế"` có hai cách lưu trữ hợp lệ về mặt kỹ thuật:

- **Dạng tổ hợp sẵn NFC (Normalization Form Canonical Composition)**: Gộp chữ cái gốc và toàn bộ dấu mũ, dấu thanh thành một code point duy nhất. Ví dụ, chữ `"ế"` được lưu bằng đúng một mã `U+1EBF`, nên từ `"tiếng"` có độ dài bằng `5`. Đây là chuẩn mặc định trên hầu hết trình duyệt web và hệ điều hành Windows.
- **Dạng tách rời NFD (Normalization Form Canonical Decomposition)**: Lưu chữ cái cơ sở ở dạng không dấu rồi nối tiếp phía sau các dấu tổ hợp riêng lẻ. Ví dụ, `"ế"` bị tách thành 3 code point nối tiếp nhau gồm chữ `'e'` (`U+0065`), dấu mũ (`U+0302`) và dấu sắc (`U+0301`), khiến từ `"tiếng"` dài tới `7` code point. Dạng này thường xuất hiện khi đọc tên tệp hoặc dữ liệu sao chép từ một số bộ gõ và hệ thống tệp trên macOS.

Vì mắt người thấy hai chuỗi NFC và NFD hiển thị giống hệt nhau, lỗi trộn lẫn bảng mã rất khó phát hiện bằng mắt thường. Nếu bạn lưu từ điển ở dạng NFC nhưng câu truy vấn của người dùng ở dạng NFD, phép tra cứu từ điển sẽ khớp trượt hoàn toàn, còn các biểu thức chính quy phổ biến như `\b\w+\b` hoặc nhóm ký tự tổ hợp sẵn `[a-zA-ZÀ-ÿĂăĐđĨĩŨũƠơƯưẠ-ỹ]+` sẽ cắt đứt âm tiết `"tiếng"` (NFD) ngay tại các dấu tổ hợp thành các mảnh rời `["tie", "ng"]`. Do đó, bước đầu tiên không thể thiếu trong mọi pipeline NLP tiếng Việt là ép toàn bộ văn bản đầu vào lẫn từ điển về chuẩn `NFC` bằng `unicodedata.normalize("NFC", text)`.

### 2. Vì sao tách khoảng trắng chưa đủ với tiếng Việt?

Trong tiếng Anh, khoảng trắng gần như trùng với ranh giới của từ, ngoại trừ một số cụm tên riêng hoặc cụm động từ. Ngược lại, tiếng Việt là ngôn ngữ đơn lập có đơn vị cơ sở ngăn cách bởi khoảng trắng là **tiếng** (âm tiết), chứ không phải **từ**. Khoảng bảy đến tám phần mười vốn từ tiếng Việt thông dụng là từ ghép hoặc từ láy gồm hai âm tiết trở lên, chẳng hạn `sinh_viên`, `học_máy`, `nghiên_cứu`, `xử_lý_ngôn_ngữ_tự_nhiên`.

Nếu tách câu bằng `str.split()`, ta chỉ thu được danh sách các âm tiết đơn lẻ. Chẳng hạn trong câu `"Sinh viên học máy"`, âm tiết `"sinh"` đứng một mình có thể mang nghĩa sinh đẻ hoặc học sinh, âm tiết `"máy"` có thể chỉ thiết bị cơ khí. Khi ghép lại bằng bước **tách từ tiếng Việt** (Vietnamese word segmentation) để nối các âm tiết thành `"sinh_viên"` và `"học_máy"`, mô hình học máy nhận được các đơn vị ngữ nghĩa rõ ràng hơn nhiều, giảm hẳn sự nhập nhằng cho các mô hình thống kê ở bài kế tiếp.

Một cách tiếp cận kinh điển, dễ cài đặt và chạy rất nhanh là thuật toán **khớp dài nhất (Longest Matching)** từ trái sang phải: tại mỗi vị trí âm tiết, ta thử ghép tối đa $M$ âm tiết liên tiếp để tra trong từ điển từ ghép; nếu khớp thì gom thành một token nối bằng dấu gạch dưới `_`, ngược lại giữ nguyên âm tiết đơn hiện tại và dịch sang phải một vị trí.

## Công thức toán học liên quan

Quá trình tiền xử lý và mã hóa văn bản có thể mô tả gọn qua ba phép ánh xạ nối tiếp:

### 1. Chuẩn hóa và tách token

Cho văn bản thô $s \in \Sigma^*$ là chuỗi ký tự trên bảng chữ cái Unicode $\Sigma$. Hàm chuẩn hóa $\phi_{\text{NFC}}$ đưa chuỗi về dạng tổ hợp chuẩn và làm sạch khoảng trắng, dấu câu; sau đó bộ tách từ $T$ biến đổi chuỗi đã làm sạch thành dãy token có độ dài $L$:

$$
w = (w_1, w_2, \dots, w_L) = T(\phi_{\text{NFC}}(s))
$$

Trong đó:
- $s$ là chuỗi văn bản thô đầu vào.
- $\phi_{\text{NFC}}$ là hàm chuẩn hóa Unicode NFC, hạ chữ thường (khi bài toán không cần phân biệt hoa thường) và tách dấu câu.
- $w_t$ là token thứ $t$ sau khi tách từ ghép, với $1 \le t \le L$ và $L \ge 0$ là số token của câu.

### 2. Ánh xạ sang chỉ số và độ dài cố định

Gọi $\mathcal{V}$ là tập từ điển xây dựng trên tập huấn luyện, kích thước $\lvert \mathcal{V} \rvert \ge 2$, luôn chứa tối thiểu hai token đặc biệt là `[PAD]` (chỉ số $0$) để đệm độ dài và `[UNK]` (chỉ số $1$) cho từ ngoài từ điển. Hàm mã hóa ánh xạ từng token $w_t$ thành số nguyên không âm:

$$
\text{id}(w_t) = \begin{cases} \text{idx}(w_t) & \text{nếu } w_t \in \mathcal{V} \\ \text{idx}(\text{[UNK]}) & \text{nếu } w_t \notin \mathcal{V} \end{cases}
$$

Để đưa một lô gồm $N$ văn bản vào mô hình dưới dạng ma trận $X \in \mathbb{Z}_{\ge 0}^{N \times T_{\max}}$, mọi chuỗi ngắn hơn ngưỡng $T_{\max} \ge 1$ được đệm thêm `0` (`[PAD]`) ở cuối, còn chuỗi dài hơn $T_{\max}$ bị cắt bớt ở vị trí $T_{\max}$.

### 3. Tỉ lệ từ ngoài từ điển (OOV rate)

Để đo mức độ phủ của từ điển $\mathcal{V}$ trên một văn bản $w = (w_1, \dots, w_L)$ với $L \ge 1$, ta tính tỉ lệ từ ngoài từ điển (Out-Of-Vocabulary rate):

$$
\text{OOV}(w) = \frac{1}{L} \sum_{t=1}^{L} \mathbb{I}(w_t \notin \mathcal{V}) \in [0, 1]
$$

Trong đó $\mathbb{I}(w_t \notin \mathcal{V})$ là hàm chỉ báo bằng $1$ nếu token $w_t$ không có trong $\mathcal{V}$ và bằng $0$ nếu ngược lại. Giả định $L \ge 1$ để tránh phép chia cho $0$. Tỉ lệ OOV càng cao chứng tỏ từ điển tập huấn luyện thiếu nhiều từ mới ở tập kiểm thử, làm mô hình mất thông tin do nhiều từ bị gộp chung vào `[UNK]`.

## Ví dụ tính bằng tay

**Ví dụ 1: So sánh mã Unicode NFC và NFD của từ `"tiếng"`**

1. Dạng `NFC`: gồm 5 code point `['U+0074', 'U+0069', 'U+1EBF', 'U+006E', 'U+0067']`. Ở đây nguyên âm `'ế'` là một ký tự tổ hợp sẵn duy nhất `U+1EBF`, nên độ dài chuỗi là $5$.
2. Dạng `NFD`: gồm 7 code point `['U+0074', 'U+0069', 'U+0065', 'U+0302', 'U+0301', 'U+006E', 'U+0067']`. Ký tự `'ế'` bị tách làm 3 phần: `'e'` (`U+0065`), dấu mũ (`U+0302`) và dấu sắc (`U+0301`), nên độ dài tăng lên $7$.
3. Khi kiểm tra trong Python, phép so sánh `"tiếng" == unicodedata.normalize("NFD", "tiếng")` trả về `False`. Chỉ sau khi áp dụng `unicodedata.normalize("NFC", ...)` thì hai chuỗi mới bằng nhau (`True`).

**Ví dụ 2: Tách từ Longest Matching và mã hóa sang vector chỉ số**

Xét câu `"Sinh viên học máy"` và tập từ điển ghép $D = \{\text{"sinh viên"}, \text{"học máy"}, \text{"nghiên cứu"}\}$ với độ dài ghép tối đa $M = 6$:

1. Sau khi chuẩn hóa NFC và hạ chữ thường, ta có dãy 4 âm tiết: `["sinh", "viên", "học", "máy"]`.
2. Tại vị trí $i = 0$ (`"sinh"`), kiểm tra cụm dài giảm dần từ $4$ xuống $2$:
   - Cụm 4 âm tiết `"sinh viên học máy"` không có trong $D$.
   - Cụm 3 âm tiết `"sinh viên học"` không có trong $D$.
   - Cụm 2 âm tiết `"sinh viên"` có trong $D$, nên ghi nhận token `"sinh_viên"` và nhảy tới vị trí $i = 2$.
3. Tại vị trí $i = 2$ (`"học"`), cụm 2 âm tiết `"học máy"` có trong $D$, nên ghi nhận token `"học_máy"` và kết thúc. Kết quả thu được gồm $L = 2$ token: `["sinh_viên", "học_máy"]`.

Tiếp tục giả sử từ điển $\mathcal{V}$ xây từ tập huấn luyện có các mục tiêu biểu `{"[PAD]": 0, "[UNK]": 1, "sinh_viên": 3, "tiếng_việt": 10, "văn_bản": 11}` (các chỉ số trung gian như `2` hay từ `4` đến `9` tương ứng với dấu câu và những từ khác trong 14 mục của từ điển mẫu) và câu kiểm thử sau khi tách từ là `["sinh_viên", "học_máy", "trên", "văn_bản", "tiếng_việt"]` ($L = 5$) với $T_{\max} = 8$:

- `"sinh_viên"` $\to 3$, `"học_máy"` $\notin \mathcal{V} \to 1$, `"trên"` $\notin \mathcal{V} \to 1$, `"văn_bản"` $\to 11$, `"tiếng_việt"` $\to 10$.
- Đệm thêm $8 - 5 = 3$ số `0` vào cuối để đạt độ dài cố định $T_{\max} = 8$: ta được vector `[3, 1, 1, 11, 10, 0, 0, 0]`.
- Có 2 token ngoài từ điển (`"học_máy"` và `"trên"`) trên tổng số 5 token, nên $\text{OOV} = \frac{2}{5} = 0.4000$.

## Các bước hoạt động

Một pipeline tiền xử lý văn bản tiếng Việt tiêu chuẩn gồm bốn bước tuần tự:

1. **Chuẩn hóa bảng mã và khoảng trắng**: Gọi `unicodedata.normalize("NFC", text)` ngay đầu pipeline để đưa toàn bộ văn bản về dạng tổ hợp chuẩn, sau đó thu gọn nhiều khoảng trắng liên tiếp thành một dấu cách duy nhất.
2. **Làm sạch bề mặt và tách dấu câu**: Đưa về chữ thường nếu bài toán không nhạy cảm với chữ hoa, chèn khoảng trắng quanh dấu câu phổ biến (như `. , ! ? ; :`) để dấu câu không dính liền vào âm tiết cuối.
3. **Tách từ ghép tiếng Việt**: Áp dụng Longest Matching dựa trên từ điển từ ghép (hoặc dùng thư viện tách từ tiếng Việt đã huấn luyện sẵn trên tập dữ liệu thực tế) để nối các âm tiết thuộc cùng một từ ghép bằng dấu gạch dưới `_`.
4. **Xây dựng từ điển trên tập huấn luyện và mã hóa**: Chỉ gọi `fit()` trên tập huấn luyện để tạo `token_to_id_`, lọc bỏ từ quá hiếm nếu tần suất nhỏ hơn `min_freq`, rồi mới gọi `encode()` cho cả tập huấn luyện, tập kiểm định và tập kiểm thử.

## Đọc hiểu code mẫu

Trong file `examples/natural-language-processing/nlp-01.py`, toàn bộ quy trình trên được cài đặt bằng Python thuần và chia làm ba khối:

- **Khối `unicode_norm`**: Hàm `inspect_unicode_forms` chuyển cùng một chuỗi sang `NFC` và `NFD`, liệt kê mã `U+XXXX` của từng code point để bạn quan sát trực tiếp từ `"tiếng"` tăng từ `5` lên `7` ký tự như thế nào. Hàm `normalize_vietnamese_unicode` dùng `unicodedata.normalize("NFC", text)` kết hợp `re.sub(r"\s+", " ", ...)` để chuẩn hóa an toàn mọi chuỗi đầu vào.
- **Khối `vietnamese_segment`**: Hàm `clean_text` tách dấu câu khỏi âm tiết bằng `re.sub(r"([.,!?;:()\"'])", r" \1 ", normalized)` nhưng vẫn giữ nguyên dấu gạch nối bên trong từ ghép như `"nơ-ron"`. Sau đó `longest_matching_segment` duyệt từ trái sang phải với `max_ngram = 6`, giúp nhận diện trọn vẹn cả các cụm dài như `"xử_lý_ngôn_ngữ_tự_nhiên"` thay vì chặt nhỏ thành từng âm tiết rời.
- **Khối `vocab_encode`**: Lớp `TextTokenizer` tuân theo giao diện `fit` của `scikit-learn`. Khi gọi `fit()`, bộ đếm `Counter` sắp xếp các token theo tần suất giảm dần rồi theo thứ tự bảng chữ cái để bảng `token_to_id_` hoàn toàn tất định giữa các lần chạy. Trên tập huấn luyện mẫu gồm 3 câu, từ điển thu được kích thước $\lvert \mathcal{V} \rvert = 14$ (gồm `[PAD]`, `[UNK]` và 12 token từ vựng/dấu câu), câu kiểm thử 5 token được mã hóa thành `[3, 1, 1, 11, 10, 0, 0, 0]` với tỉ lệ OOV bằng `0.4000`, khớp chính xác với phần tính bằng tay.

## Khi nào dùng tách từ ghép và khi nào dùng Subword?

Không phải mọi mô hình NLP tiếng Việt đều yêu cầu tách từ ghép bằng dấu gạch dưới `_`. Việc lựa chọn đơn vị token phụ thuộc vào kiến trúc mô hình bạn sử dụng:

- **Mô hình thống kê và mạng nông (Bag-of-Words, TF-IDF, Naive Bayes, Logistic Regression, Word2Vec)**: Nên tách từ ghép tiếng Việt (`học_máy`, `sinh_viên`) trước khi đếm tần suất hoặc học embedding. Điều này giúp mô hình giữ được ngữ nghĩa của cụm từ ghép mà không làm bùng nổ số lượng N-gram một cách lãng phí.
- **Mô hình Transformer hiện đại dùng Subword (BPE, WordPiece, SentencePiece)**: Các mô hình đa ngôn ngữ như mBERT hay XLM-RoBERTa thường tách trực tiếp chuỗi NFC thành các mảnh subword nhỏ hơn từ, nên không cần bước nối dấu gạch dưới. Ngược lại, một số mô hình chuyên biệt cho tiếng Việt như PhoBERT vẫn thực hiện bước tách từ ghép trước khi chạy BPE để giữ ranh giới từ tiếng Việt rõ ràng hơn. Dù dùng phương pháp nào, bước **chuẩn hóa Unicode NFC** vẫn luôn là yêu cầu bắt buộc.

## Lỗi thường gặp

- **Quên chuẩn hóa NFC trước khi xử lý regex hoặc tra từ điển**: Chuỗi NFD làm cho ký tự có dấu tách thành ký tự gốc cộng ký tự dấu tổ hợp, dẫn tới trượt regex, tính sai độ dài chuỗi hoặc làm tăng tỉ lệ `[UNK]` giả tạo.
- **Dùng trực tiếp `text.split()` cho tiếng Việt**: Vừa không tách được dấu câu dính ở cuối âm tiết (như `"máy,"` khác `"máy"`), vừa phá vỡ toàn bộ từ ghép đa âm tiết.
- **Hạ chữ thường một cách mù quáng cho mọi bài toán**: Với bài toán phân loại chủ đề hoặc phân tích cảm xúc, hạ chữ thường giúp giảm kích thước từ điển; nhưng với bài toán nhận diện thực thể có tên (NER) như phân biệt tên riêng `"Việt Nam"` hay tổ chức `"FPT"`, thông tin viết hoa là dấu hiệu rất quan trọng không nên xóa bỏ.
- **Xây từ điển `fit()` trên cả tập kiểm thử**: Đưa từ vựng của tập kiểm thử vào `token_to_id_` gây ra rò rỉ dữ liệu (data leakage), khiến kết quả đánh giá không phản ánh đúng tình huống thực tế khi mô hình gặp từ mới hoàn toàn.

## Bài tập

Hãy hoàn thành 4 câu hỏi trắc nghiệm và bài tập lập trình `preprocess_and_segment` ở phần thực hành bên dưới để kiểm tra khả năng chuẩn hóa Unicode NFC, làm sạch dấu câu và cài đặt thuật toán Longest Matching bằng Python.

## Tóm tắt

- Luôn chuẩn hóa văn bản tiếng Việt về dạng **Unicode NFC** ngay đầu pipeline để tránh lỗi sai khác mã ký tự giữa `NFC` và `NFD`.
- Khoảng trắng trong tiếng Việt phân tách âm tiết chứ không phân tách từ; cần bước tách từ ghép (như Longest Matching) để giữ trọn nghĩa của từ đa âm tiết (`sinh_viên`, `học_máy`).
- Chỉ gọi `fit()` xây từ điển trên tập huấn luyện, dành sẵn `[PAD]` ($0$) và `[UNK]` ($1$) để đệm độ dài cố định và xử lý từ mới ở tập kiểm thử.

## Tài liệu tham khảo

- Daniel Jurafsky, James H. Martin (nguồn `slp3`), *Speech and Language Processing* (3rd Edition Web Draft, Jan 2025), Chương 2: Regular Expressions, Text Normalization, Edit Distance.
- Hugging Face (nguồn `hf-nlp`), *Hugging Face NLP Course*, Chương 6: The Tokenizers library (Normalization và Pre-tokenization).
