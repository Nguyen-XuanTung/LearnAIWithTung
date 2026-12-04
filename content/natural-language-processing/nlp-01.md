---
id: nlp-01
slug: text-representation-preprocessing
course: natural-language-processing
order: 1
title: Biểu diễn và tiền xử lý văn bản tiếng Việt
englishTitle: Text Representation and Preprocessing
difficulty: beginner
estimatedMinutes: 10
prerequisites: [fnd-01]
tags: [unicode, tokenization, vietnamese-nlp]
sources: [slp3, hf-nlp]
---

<!-- tier:quick -->
## Hiểu nhanh

Tiền xử lý văn bản tiếng Việt là quy trình làm sạch và chuyển chuỗi ký tự thô thành dãy chỉ số nguyên qua hai bước cốt lõi: **chuẩn hóa Unicode NFC** và **tách từ ghép tiếng Việt**.

Dữ liệu từ web, Windows, macOS hay tệp PDF thường trộn lẫn hai cách mã hóa dấu thanh là `NFC` (dấu gộp sẵn trong một ký tự) và `NFD` (dấu tách rời phía sau chữ cái gốc). Với mắt người hai chuỗi trông giống hệt nhau, nhưng máy tính coi chúng khác biệt hoàn toàn. Sau khi đồng bộ về `NFC`, bước tách từ giải quyết đặc thù tiếng Việt: khoảng trắng phân tách **âm tiết** chứ không phải **từ**. Nếu chỉ gọi `str.split()`, các từ ghép như `sinh_viên` hay `học_máy` bị xé lẻ thành từng tiếng rời rạc, làm méo ngữ nghĩa đầu vào.

![Pipeline chuẩn hóa Unicode và tách từ tiếng Việt](/diagrams/nlp-01.svg)

**Quan sát hình:** Đường ống tiền xử lý đi qua bốn chặng liên tiếp:

- **Chặng 1 và 2 (NFD sang NFC):** Đưa mọi chữ cái có dấu về một code point thống nhất rồi tách dấu câu khỏi chữ để không làm bẩn từ vựng.
- **Chặng 3 (Longest Matching):** Ghép các cụm âm tiết liên tiếp khớp từ điển dài nhất thành đơn vị nghĩa trọn vẹn như `sinh_viên`, `học_máy`.
- **Chặng 4 (Mã hóa ID):** Dựng từ điển **chỉ trên tập huấn luyện** (dành `[PAD] -> 0`, `[UNK] -> 1`), chuyển token thành chỉ số và đệm về cùng độ dài.

**Khi nào nên sử dụng:** Áp dụng chuẩn hóa `NFC` ở đầu mọi hệ thống NLP tiếng Việt, kể cả khi dùng tách subword BPE hay WordPiece (`nlp-09`). Tách từ ghép theo từ điển đặc biệt hữu ích cho mô hình đếm từ và RNN (`nlp-02`, `nlp-03`, `nlp-06`), nhưng lưu ý bộ tách từ điển có thể bỏ sót từ ghép mới nếu không cập nhật danh sách từ vựng.

**Ví dụ đơn giản:** Từ `"tiếng"` dạng `NFD` dài `7` code point (`'e' + U+0302 + U+0301`) khiến `NFC == NFD` trả về `False`; sau `unicodedata.normalize("NFC", ...)` chỉ còn `5` code point (`'ế' = U+1EBF`). Câu `"Sinh viên học máy"` được Longest Matching tách thành `['sinh_viên', 'học_máy']` trước khi ánh xạ sang vector ID như `[3, 1, 0, 0]`.

<!-- tier:core -->
## Nút thắt ở mã hóa và ranh giới từ tiếng Việt

Dựa trên nền tảng lập trình Python (`list`, `dict`, `set`, hàm và lớp `fit`/`encode`) ở `fnd-01`, bài học này xử lý hai lỗi thầm lặng nhưng phổ biến nhất khi đưa tiếng Việt vào pipeline NLP:

- **Lệch chuẩn Unicode giữa `NFC` và `NFD`:** Trong Unicode, chữ `"ế"` ở dạng tổ hợp sẵn `NFC` (phổ biến trên Windows và trình duyệt) là một code point `U+1EBF`, nên `"tiếng"` dài `5`. Ở dạng tách rời `NFD` (hay gặp khi sao chép từ một số bộ gõ hoặc tên tệp macOS), `"ế"` tách thành `'e'` (`U+0065`), dấu mũ (`U+0302`) và dấu sắc (`U+0301`), kéo độ dài `"tiếng"` lên `7`. Nếu từ điển lưu `NFC` mà câu truy vấn là `NFD`, phép tra cứu khớp trượt hoàn toàn và regex như `\b\w+\b` sẽ cắt đứt âm tiết ngay tại ký tự dấu tổ hợp.
- **Khoảng trắng không phải ranh giới từ:** Khoảng 70% đến 80% vốn từ tiếng Việt thông dụng là từ ghép hoặc từ láy đa âm tiết (`sinh_viên`, `học_máy`, `xử_lý_ngôn_ngữ_tự_nhiên`). Tách bằng `str.split()` khiến `"máy"` trong `"học máy"` bị trộn nghĩa với `"máy tính"` hay `"máy móc"`, đồng thời để dấu câu dính liền vào cuối chữ (như `"máy,"`).

## Quy trình chuẩn hóa, tách từ và mã hóa

Một pipeline tiền xử lý tiếng Việt chuẩn gồm bốn bước tuần tự từ văn bản thô $s$ trên bảng chữ cái Unicode $\Sigma$:

$$
w = (w_1, w_2, \dots, w_L) = T(\phi_{\text{NFC}}(s))
$$

1. **Chuẩn hóa Unicode và làm sạch ($\phi_{\text{NFC}}$):** Gọi `unicodedata.normalize("NFC", text)`, thu gọn khoảng trắng liên tiếp, tách dấu câu phổ biến (`. , ! ? ; :`) nhưng giữ dấu gạch nối nội từ (như `"nơ-ron"`), và hạ chữ thường nếu bài toán không phân biệt thực thể viết hoa.
2. **Tách từ ghép Longest Matching ($T$):** Duyệt chuỗi âm tiết từ trái sang phải; tại mỗi vị trí thử ghép tối đa `max_ngram` âm tiết giảm dần về `2` để tra từ điển từ ghép. Nếu khớp thì nối bằng `_`, ngược lại giữ nguyên âm tiết đơn và tiến 1 bước.
3. **Xây dựng từ điển chỉ trên tập huấn luyện:** Gọi `fit()` trên tập train để tạo `token_to_id_` (lọc theo `min_freq`), luôn dành chỉ số `0` cho `[PAD]` và `1` cho `[UNK]`:

$$
\text{id}(w_t) = \begin{cases} \text{idx}(w_t) & \text{nếu } w_t \in \mathcal{V} \\ \text{idx}(\text{[UNK]}) & \text{nếu } w_t \notin \mathcal{V} \end{cases}
$$

4. **Đệm độ dài cố định và đo OOV:** Cắt hoặc đệm `0` (`[PAD]`) về ngưỡng `max_len` để ghép batch ma trận nguyên. Tỷ lệ từ ngoài từ điển trên câu độ dài $L \ge 1$ là $\text{OOV}(w) = \frac{1}{L} \sum_{t=1}^{L} \mathbb{I}(w_t \notin \mathcal{V})$.

**Ví dụ minh họa bằng tay:** Xét câu `"Sinh viên học máy"` với từ điển ghép `{"sinh viên", "học máy"}` và câu kiểm thử `["sinh_viên", "học_máy", "trên", "văn_bản", "tiếng_việt"]` (`max_len = 8`). Tại vị trí `0`, cụm 2 âm tiết `"sinh viên"` khớp từ điển thành `"sinh_viên"` rồi nhảy sang vị trí `2` để ghép `"học_máy"`. Nếu tập từ điển mẫu chỉ có `{"[PAD]": 0, "[UNK]": 1, "sinh_viên": 3, "tiếng_việt": 10, "văn_bản": 11}`, câu kiểm thử được mã hóa và đệm thành `[3, 1, 1, 11, 10, 0, 0, 0]` với `OOV = 2/5 = 0.4000`.

## Code mẫu: Tách từ Longest Matching

Đoạn trích dưới đây từ `examples/natural-language-processing/nlp-01.py` cài đặt thuật toán khớp dài nhất từ trái sang phải:

```python
def longest_matching_segment(
    syllables: list[str],
    lexicon: set[str] | None = None,
    max_ngram: int = 6,
) -> list[str]:
    if lexicon is None:
        lexicon = VIETNAMESE_COMPOUND_LEXICON
    norm_lexicon = {unicodedata.normalize("NFC", item).strip().lower() for item in lexicon}
    tokens: list[str] = []
    n, idx = len(syllables), 0
    while idx < n:
        matched = False
        upper = min(max_ngram, n - idx)
        for length in range(upper, 1, -1):
            candidate = " ".join(syllables[idx : idx + length])
            if candidate in norm_lexicon:
                tokens.append("_".join(syllables[idx : idx + length]))
                idx += length
                matched = True
                break
        if not matched:
            tokens.append(syllables[idx])
            idx += 1
    return tokens
```

- **Chuẩn hóa cả từ điển (`norm_lexicon`):** Ép mọi mục trong `lexicon` về `NFC` và chữ thường giúp tránh lệch mã khi từ điển được đọc từ tệp bên ngoài.
- **Ưu tiên cụm dài nhất (`range(upper, 1, -1)`):** Thử độ dài giảm dần từ `min(max_ngram, n - idx)` xuống `2`, nhờ đó cụm dài như `"xử_lý_ngôn_ngữ_tự_nhiên"` không bị cắt vụn thành các cặp 2 âm tiết.
- **Bước nhảy `idx += length`:** Khi khớp một cụm từ ghép, con trỏ nhảy qua toàn bộ cụm đó để tránh ghép chồng lấn; nếu không khớp thì giữ 1 âm tiết đơn và tăng `idx += 1`.
- **Kết quả kiểm chứng từ `nlp-01.py`:** Từ `"tiếng"` ở `NFC` dài `5` code point, `NFD` dài `7` code point (`equal_raw=False`, `equal_after_nfc=True`). Trên 3 câu mẫu (`|V| = 14`), `TextTokenizer` mã hóa câu kiểm thử thành `[3, 1, 1, 11, 10, 0, 0, 0]` với `OOV = 0.4000`, khớp hoàn toàn với phép tính tay.

## Chọn đơn vị token và lỗi thường gặp

Việc có nối từ ghép bằng dấu gạch dưới hay không phụ thuộc vào kiến trúc mô hình phía sau:

- **Mô hình thống kê và embedding tĩnh (BoW, TF-IDF, Naive Bayes, Word2Vec):** Nên tách từ ghép (`học_máy`, `sinh_viên`) trước khi đếm tần suất hoặc học embedding để tránh làm phình bộ N-gram và giữ nguyên ngữ nghĩa cụm từ.
- **Mô hình Transformer dùng Subword (`nlp-09`, `nlp-10`):** Các mô hình đa ngôn ngữ (mBERT, XLM-RoBERTa) thường chạy BPE/WordPiece trực tiếp trên chuỗi `NFC`, trong khi mô hình chuyên biệt tiếng Việt như PhoBERT vẫn tách từ ghép trước khi tách BPE.

Bốn lỗi cần tránh khi triển khai thực tế: quên chuẩn hóa `NFC` trước khi chạy regex hoặc tra từ điển; dùng `text.split()` làm dính dấu câu vào từ; hạ chữ thường mù quáng cho tác vụ nhận diện thực thể NER làm mất tín hiệu viết hoa của tên riêng như `"Việt Nam"` hay `"FPT"`; và gọi `fit()` trên cả tập kiểm thử gây rò rỉ dữ liệu.

## Kiến thức cần nhớ

- Luôn gọi `unicodedata.normalize("NFC", text)` ở đầu mọi pipeline NLP tiếng Việt để tránh lỗi lệch độ dài và khớp trượt giữa `NFC` và `NFD`.
- Khoảng trắng tiếng Việt ngăn cách âm tiết; thuật toán Longest Matching ghép từ trái sang phải theo độ dài giảm dần giúp giữ trọn nghĩa từ ghép đa âm tiết.
- Chỉ xây dựng từ điển `token_to_id` trên tập huấn luyện, dành sẵn `[PAD]` (`0`) để đệm độ dài và `[UNK]` (`1`) cho từ ngoài từ điển ở tập kiểm thử.
- Chuẩn hóa chữ thường hữu ích cho phân loại chủ đề, nhưng cần cân nhắc giữ chữ hoa cho bài toán NER hoặc tên riêng.

<!-- tier:deep -->
## Đào sâu: Các bẫy tinh vi của chuẩn hóa Unicode NFC và NFD

Trong tiêu chuẩn Unicode, khái niệm **tương đương chuẩn tắc (canonical equivalence)** quy định rằng một chữ cái tổ hợp sẵn như `U+1EBF` (`ế`) và chuỗi tách rời `U+0065 U+0302 U+0301` (`e` + dấu mũ + dấu sắc) đại diện cho cùng một ký tự trừu tượng, nhưng Python chỉ so sánh từng code point theo đúng thứ tự lưu trữ trong bộ nhớ.

Điều đáng ngại ở tiếng Việt là **dấu thanh và dấu mũ tạo thành chuỗi nhiều dấu tổ hợp (`Combining Marks`, nhóm `\p{Mn}`)**. Trong chuẩn `NFD`, thứ tự hai dấu tổ hợp được sắp xếp cố định theo lớp kết hợp chuẩn tắc *Canonical Combining Class* (CCC): dấu phụ chữ cái như dấu mũ `U+0302` (`CCC=230`) hay dấu móc `U+031B` cho `ơ`, `ư` (`CCC=216`) đi kèm dấu thanh `U+0300`, `U+0301`, `U+0309`, `U+0303`, `U+0323` (`CCC=220` hoặc `230`). Hệ quả thực tế có ba bẫy kỹ thuật:

1. **Vỡ biểu thức chính quy cổ điển:** Trong thư viện `re` chuẩn của Python, lớp ký tự `\w` khớp chữ cái Unicode nhưng **không khớp dấu tổ hợp thuộc nhóm `Mn`**. Vì vậy trên chuỗi `NFD`, `re.findall(r"\w+", "tiếng")` tách sai thành `['tie', 'ng']` thay vì `['tiếng']`, xóa sạch toàn bộ dấu thanh tiếng Việt một cách âm thầm.
2. **Độ dài chuỗi và chỉ số ký tự không bất biến:** Một mô hình NER cần ánh xạ vị trí ký tự `(char_start, char_end)` sẽ lệch hoàn toàn nếu tập dữ liệu gốc ở dạng `NFC` còn văn bản đầu vào ở dạng `NFD` (một chữ `'ế'` chiếm `1` chỉ số ở `NFC` nhưng chiếm `3` chỉ số ở `NFD`).
3. **Phân biệt `NFC` với `NFKC` và vị trí dấu thanh:** `NFC` giữ nguyên hình thái tương đương chuẩn tắc mà không làm biến dạng ký tự đặc biệt; ngược lại `NFKC` ép thêm các ký tự tương thích (như chữ mũ `²` thành `2` hay phân số `½` thành `1/2`), nên chỉ dùng `NFKC` khi có chủ đích làm sạch dữ liệu web. Ngoài ra, tiếng Việt còn tồn tại hai biến thể gõ dấu kiểu cũ và mới (`"hòa"` so với `"hoà"`): cả hai đều là `NFC` hợp lệ nhưng khác code point, vì vậy bộ tách từ hoặc bước tiền xử lý nâng cao thường cần thêm bước chuẩn hóa quy tắc đặt dấu thanh tiếng Việt thống nhất.

## Tài liệu tham khảo

- Daniel Jurafsky, James H. Martin (nguồn `slp3`), *Speech and Language Processing* (3rd Edition Web Draft, Jan 2025), Chương 2: Regular Expressions, Text Normalization, Edit Distance.
- Hugging Face (nguồn `hf-nlp`), *Hugging Face NLP Course*, Chương 6: The Tokenizers library (Normalization và Pre-tokenization).
