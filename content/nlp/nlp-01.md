---
id: nlp-01
title: Tiền xử lý văn bản và tiếng Việt thực chiến
format: lecture
---

## Một chữ, hai cách lưu

Hai khách cùng gõ "tiếng", nhưng một người dùng bộ gõ đặt chế độ Unicode tổ hợp. Trên màn hình hai chữ giống hệt, còn máy so sánh thì báo khác nhau và đếm thành hai từ.

```figure
/images/fig/nlp/nlp-unicode-forms.png | Chữ tiếng lưu ở dạng NFC và dạng NFD, mỗi ô là một code point
caption: Dạng NFC dùng một ký tự dựng sẵn cho ế (U+1EBF). Dạng NFD tách thành chữ e, dấu mũ và dấu sắc. Số dưới mỗi ô là mã Unicode, tính bằng hàm inspect_unicode_forms của ví dụ.
```

Tiền xử lý (preprocessing) đưa những cách viết khác nhau của cùng một từ về một dạng, trước khi đếm hay mã hóa. Bước đầu tiên luôn là chuẩn hóa Unicode về NFC.

## Mỗi bước gom thêm biến thể

Mười hai câu đánh giá tự viết, bốn câu ở dạng NFD, có thẻ HTML, URL, chữ in hoa và dấu câu. Đếm số từ khác nhau sau mỗi bước:

```figure
/images/fig/nlp/nlp-vocab-steps.png | Số từ khác nhau trên 12 câu sau từng bước tiền xử lý
caption: Tổng số token giữ nguyên ở 95 sau khi bỏ hai URL; chỉ số kiểu viết khác nhau giảm, từ 86 xuống 56. Tính bằng hàm vocab_after_steps của ví dụ.
```

Chữ "chậm" lúc đầu là ba mục riêng: "chậm," dài 5 code point, "chậm," dài 7 (NFD) và "CHẬM". NFC gom hai mục đầu. Chữ thường đổi "CHẬM" thành "chậm", rồi bỏ dấu câu làm "chậm," trùng với nó. Một câu đi qua các bước:

```output
gốc (NFD): 43 code point
sau NFC: 39 code point
bỏ thẻ, URL: Giao hàng CHẬM quá!!
chữ thường: giao hàng chậm quá!!
bỏ dấu câu: giao hàng chậm quá
ghép từ: giao_hàng chậm quá
```

## Ghép từ ghép, tính tay

Tiếng Việt cách nhau theo âm tiết, không theo từ: "giao hàng" là một từ hai âm tiết. Cách ghép đơn giản nhất là khớp dài nhất (longest matching) với một từ điển. Ở vị trí $i$, lấy cụm dài nhất có trong từ điển $D$:

$$
k^* = \max \{\, k \le K : w_i \dots w_{i+k-1} \in D \,\}
$$

Không có cụm nào thì $k^* = 1$, giữ nguyên âm tiết. Thử với "nhân viên tư vấn nhiệt tình", từ điển có "nhân viên" và "nhiệt tình" nhưng thiếu "tư vấn":

1. Tại "nhân": các cụm 6, 5, 4, 3 âm tiết không có, "nhân viên" có. Nhận nhân_viên, nhảy 2.
2. Tại "tư": "tư vấn nhiệt tình", "tư vấn nhiệt", "tư vấn" đều không có. Giữ "tư".
3. Tại "vấn": tương tự, giữ "vấn".
4. Tại "nhiệt": "nhiệt tình" có. Nhận nhiệt_tình.

Kết quả là nhân_viên tư vấn nhiệt_tình. Thiếu một mục trong từ điển là "tư vấn" bị tách đôi: tách từ chỉ tốt bằng từ điển của nó.

## Stopword: bỏ hay giữ

Một danh sách stopword dùng chung có thể chứa cả "không". Bỏ nó trong bài toán cảm xúc là đảo nghĩa câu:

```output
giữ 'không': hàng không giống ảnh
bỏ 'không': hàng giống ảnh
```

Nhưng "không" cũng không phải lúc nào cũng là phủ định. Trong 28 câu khác nhau của tập `product_reviews_vi.csv`, "khong" có trong 5 câu: 3 câu chê, 2 câu khen, và hai câu khen là "chuot khong day" và "noi chien khong dau". Mô hình cần thấy từ đứng cạnh, ví dụ qua cặp từ (bigram) như trong bài [Bag of Words và TF-IDF với scikit-learn](/#/lesson/nlp-02).

## Từ điển chỉ học trên tập huấn luyện

Tập có 300 dòng nhưng chỉ 28 câu khác nhau, nên phải bỏ trùng trước khi chia, như bài [Làm sạch dữ liệu, Encoding, Scaling và chống Data Leakage](/#/lesson/ml-02) đã đo. Từ điển học trên 20 câu đầu; token chưa gặp ở 8 câu còn lại nhận mã `[UNK]` là 1, chỗ trống cuối câu nhận `[PAD]` là 0:

```output
Từ điển học trên 20 câu: 152 mục
8 câu còn lại: 12/78 token chưa gặp
noi_chien khong_dau lam nong nhanh thuc an gion deu
[1, 1, 82, 110, 26, 1, 1, 1, 1, 0]
```

## Khi nào dùng

- TF-IDF và mô hình cổ điển: NFC, bỏ thẻ và URL, chữ thường, ghép từ. Bỏ stopword chỉ khi đã kiểm tra nó không mang nghĩa cho bài toán.
- PhoBERT: NFC, rồi tách từ bằng đúng bộ tách mà mô hình dùng lúc huấn luyện (RDRSegmenter của VnCoreNLP).
- Mô hình dùng tokenizer subword như XLM-R hay các LLM: chỉ NFC; giữ chữ hoa, dấu câu, từ phủ định, và không chèn dấu gạch dưới. Xem bài [Tokenization hiện đại: BPE và WordPiece](/#/lesson/nlp-09).
- Tìm kiếm không dấu: thêm một cột đã bỏ dấu, không ghi đè bản gốc.

## Tự kiểm tra

**1.** Sau khi cùng đưa về NFC, "hoà" và "hòa" có bằng nhau không?

> [!solution] Lời giải
> Không. NFC chỉ gom các cách lưu của cùng một chữ. "hoà" đặt dấu huyền trên chữ a, "hòa" đặt trên chữ o: đó là hai chuỗi chữ khác nhau, nên vẫn khác sau NFC. Muốn gom, cần thêm một bước quy về một kiểu đặt dấu thanh.
>
> ```output
> 'hoà' và 'hòa' sau NFC: False
> ```

**2.** "Việt" ở dạng NFC có 4 code point. Ở dạng NFD có bao nhiêu?

> [!solution] Lời giải
> 6: V, i, rồi chữ ệ tách thành e, dấu nặng, dấu mũ, rồi t. Chữ ệ mang hai dấu nên tách thành ba code point.
>
> ```output
> 'Việt': NFC 4, NFD 6 code point
> 'ệ' NFD: U+0065 U+0323 U+0302
> ```

**3.** Tập `product_reviews_vi.csv` viết không dấu. Token "dung" xuất hiện 9 lần. Nó gộp những từ nào, và NFC có tách ra được không?

> [!solution] Lời giải
> Nó gộp "dùng" (dung hai ngay, sau khi dung, su dung, pin dung lau) với "đúng" (dung hen, dung size). NFC không giúp được vì dấu đã mất từ lúc gõ. Cặp từ như "dung hen" giữ lại một phần ngữ cảnh; tốt nhất là thu dữ liệu có dấu.
>
> ```output
> 'dung' xuất hiện 9 lần:
>   dung hai 3, dung hen 2, dung lau 1
>   dung size 1, khi dung 1, su dung 1
> ```

## Thực hành với code

Ví dụ: `examples/nlp/nlp-01.py`, chỉ dùng thư viện chuẩn của Python và pandas. Chuẩn hóa NFC và làm sạch:

```snippet
unicode_norm
```

Ghép từ ghép và lọc stopword có giữ từ phủ định:

```snippet
segmentation_stopwords
```

Các bước tiền xử lý và số từ khác nhau sau mỗi bước:

```snippet
normalize_steps
```

```output
bước                 khác  tổng
tách theo dấu cách     86    97
+ NFC                  78    97
+ bỏ thẻ, URL          73    95
+ chữ thường           64    95
+ bỏ dấu câu           56    95
```

Từ điển học trên tập huấn luyện, và kiểm tra tập đánh giá:

```snippet
vocab_audit
```

```snippet
main_run
```

> [!deep] Đào sâu: thứ tự dấu trong NFD và giới hạn của khớp dài nhất
> Khi tách một chữ có hai dấu, Unicode xếp các dấu theo lớp kết hợp (canonical combining class): dấu nằm dưới chữ (lớp 220) đứng trước dấu nằm trên (lớp 230). Vì thế ệ thành e, dấu nặng U+0323, rồi dấu mũ U+0302, dù người gõ có thể gõ dấu mũ trước. Nhờ thứ tự cố định này, hai chuỗi tương đương luôn cho cùng một dạng NFD.
>
> Khớp dài nhất từ trái sang phải sai khi hai cách ghép đều có trong từ điển. Câu "học sinh học sinh học" (học sinh học môn sinh học) với từ điển gồm "học sinh" và "sinh học":
>
> ```output
> học_sinh học_sinh học
> ```
>
> Đúng phải là học_sinh học sinh_học. Quét từ phải sang trái cũng sai, ra học sinh_học sinh_học. Các bộ tách từ dùng thật học từ kho văn bản đã tách sẵn để chọn cách ghép theo ngữ cảnh.

> [!sources]
> - Python Documentation: `unicodedata.normalize`, `unicodedata.combining`.
> - Unicode Standard Annex #15: Unicode Normalization Forms.
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, chương 2 về chuẩn hóa và tách từ.
> - Dat Quoc Nguyen, Anh Tuan Nguyen, PhoBERT: Pre-trained language models for Vietnamese, Findings of EMNLP 2020.
> - Hugging Face NLP Course, phần chuẩn hóa và tiền tách từ của tokenizer.
