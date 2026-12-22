---
id: nlp-09
title: "Tokenization hiện đại: BPE và WordPiece"
format: lecture
---

## Từ lạ không còn là [UNK]

Một từ điển chỉ gồm các từ đã gặp sẽ hỏng ngay với từ mới. Học từ điển trên 40 câu nhận xét sản phẩm, rồi đưa vào 5 câu thử: 18 trên 31 từ chưa từng gặp, tất cả thành `[UNK]`.

Tokenizer subword cắt từ lạ thành những mảnh đã biết. Đây là cách BPE học trên 40 câu đó cắt cùng một cụm từ gõ theo bốn kiểu:

```figure
/images/fig/nlp/nlp-bpe-pieces.png | Mảnh BPE của pin trâu gõ đúng, gõ dư chữ, gõ không dấu, và của từ smartphone
caption: Khung xanh là mảnh trùng cả một từ đã gặp; dấu gạch dưới là ký hiệu cuối từ. Gõ dư một chữ u, trâu vỡ thành bốn mảnh; smartphone chưa từng gặp thành chín mảnh, nhưng không mảnh nào là [UNK]. Cắt bằng hàm encode_text của ví dụ, sau 276 phép gộp.
```

Từ hay gặp thành một mảnh, từ lạ thành nhiều mảnh nhỏ. Chỉ ký tự chưa từng gặp mới thành `[UNK]`.

## BPE gộp cặp hay gặp nhất

BPE (byte-pair encoding) bắt đầu từ từng ký tự, thêm ký hiệu cuối từ `</w>`, rồi lặp lại: đếm mọi cặp ký hiệu liền nhau, nhân với tần suất của từ chứa cặp đó, và gộp cặp có tổng lớn nhất thành ký hiệu mới.

Tính tay với bốn từ: code 5 lần, coder 4, coding 2, mode 3. Cặp o+d có trong cả bốn từ: $5 + 4 + 2 + 3 = 14$. Cặp d+e có trong code, coder, mode: $5 + 4 + 3 = 12$. Cặp c+o: $5 + 4 + 2 = 11$. Vậy o+d được gộp trước.

```output
cặp ở bước 1: o+d 14, d+e 12, c+o 11, e+</w> 8
4 phép gộp: o+d, od+e, c+ode, code+</w>
coder -> code r </w>
node -> n ode </w>
```

Bảng gộp được áp lại theo đúng thứ tự đã học. "node" chưa từng gặp vẫn tách được thành n và ode.

## Bao nhiêu phép gộp

Mỗi phép gộp thêm một mục vào từ vựng và làm câu ngắn đi. Trên 31 từ thử:

```output
phép gộp  từ vựng  mảnh/từ  [UNK]
       0       67     5.00      1
      50      117     3.00      1
     200      267     2.52      1
     276      343     2.45      1
```

Không gộp gì là tách từng ký tự: 5 mảnh cho mỗi từ. Sau 276 phép gộp mọi từ trong 40 câu đã thành một mảnh, không còn cặp nào để gộp. Từ vựng lớn hơn thì câu ngắn hơn, nhưng bảng embedding cũng lớn hơn. `[UNK]` duy nhất là chữ "ò" trong "phòng", không có trong 40 câu học.

## WordPiece và đóng gói đầu vào

WordPiece, tokenizer của BERT, đánh dấu mảnh nối tiếp bằng `##` và tách từ theo kiểu khớp dài nhất: lấy tiền tố dài nhất có trong từ điển, rồi làm tiếp với phần còn lại. Với từ điển có "học" và "##tập", "họctập" thành `học ##tập`.

Mô hình kiểu BERT nhận cặp câu dưới dạng `[CLS] A [SEP] B [SEP]`, đệm `[PAD]` cho đủ độ dài, kèm hai dãy: `attention_mask` (1 là token thật) và `token_type_ids` (0 cho câu A, 1 cho câu B):

```output
token: [CLS] sinh viên [SEP] tiếng việt [SEP] [PAD] [PAD] [PAD]
attention_mask: [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
token_type_ids: [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
```

## Khi nào dùng

- Dùng mô hình học sẵn thì dùng đúng tokenizer đi kèm nó. Đổi tokenizer là đổi nghĩa của từng hàng trong bảng embedding.
- Chuẩn hóa NFC trước khi tách, như bài [Tiền xử lý văn bản và tiếng Việt thực chiến](/#/lesson/nlp-01). Ở dạng NFD, "màn hình đẹp" từ 3 mảnh thành 15 mảnh, trong đó 3 `[UNK]`.
- Lỗi gõ và chữ không dấu tốn thêm mảnh, nên tốn thêm chỗ trong giới hạn độ dài và thêm chi phí khi API tính theo token. Bài [Token và tokenizer](/#/lesson/llm-03) có hình tương tác về điểm này.
- 40 câu chỉ đủ để thấy cơ chế. Tokenizer thật học trên kho văn bản lớn hơn rất nhiều, và số mảnh của một câu phụ thuộc vào kho đó: hãy đếm trên chính văn bản của bạn.

## Tự kiểm tra

**1.** Sau bước 1 (gộp o+d), đếm lại cặp od+e và c+od. Cặp nào được gộp ở bước 2?

> [!solution] Lời giải
> od+e có trong code, coder, mode: $5 + 4 + 3 = 12$. c+od có trong code, coder, coding: $5 + 4 + 2 = 11$. Gộp od+e, khớp với phép gộp thứ hai mà ví dụ in ra.

**2.** Vì sao "smartphone" thành 9 mảnh mà không có `[UNK]`, còn "phòng" lại có `[UNK]`?

> [!solution] Lời giải
> Mọi chữ cái của smartphone đều có trong 40 câu học, chỉ là không ghép thành mảnh dài. Chữ "ò" thì chưa từng xuất hiện, nên không có ký hiệu nào cho nó. BPE mức byte tránh được chuyện này: "ò" là hai byte `c3 b2`, và 256 byte luôn có sẵn trong từ vựng.

**3.** Với từ điển WordPiece gồm "nhanh" và "[UNK]", từ "nhanhh" được tách thế nào?

> [!solution] Lời giải
> Tiền tố dài nhất có trong từ điển là "nhanh". Phần còn lại cần "##h", nhưng từ điển không có, nên theo cách làm của ví dụ cả từ thành `[UNK]`. WordPiece không trả về nửa từ: thiếu một mảnh là mất cả từ.
>
> ```output
> nhanhh -> [UNK]
> ```

## Thực hành với code

Ví dụ: `examples/nlp/nlp-09.py`. Học bảng gộp BPE và áp lại theo thứ tự:

```snippet
bpe_trainer
```

Khớp dài nhất kiểu WordPiece và đóng gói cặp câu:

```snippet
wordpiece_and_pack
```

```snippet
main_run
```

Thử cùng thuật toán trên một kho từ tiếng Anh nhỏ khác (low, lower, newest, widest, lowest):

```playground
bpe-tokenizer-explorer
```

> [!deep] Đào sâu: BPE mức byte và tiêu chí gộp của WordPiece
> BPE mức byte coi văn bản là dãy byte UTF-8 thay vì dãy ký tự. Từ vựng gốc chỉ có 256 byte, nên mọi ký tự đều biểu diễn được; khóa học NLP của Hugging Face nêu GPT-2 và RoBERTa dùng cách này, và GPT-2 không có token `[UNK]`. Đổi lại, chữ có dấu chiếm 2 đến 3 byte, nên cần nhiều phép gộp hơn để chữ tiếng Việt thành một mảnh.
>
> WordPiece không chọn cặp hay gặp nhất mà chọn cặp có điểm $f(ab)/(f(a) \cdot f(b))$ cao nhất, với $f$ là tần suất: ưu tiên hai mảnh hiếm khi đứng riêng. Khóa học của Hugging Face ghi rõ Google không công bố mã huấn luyện WordPiece, nên công thức này là cách họ suy ra từ các bài báo.

> [!sources]
> - Rico Sennrich, Barry Haddow, Alexandra Birch, Neural Machine Translation of Rare Words with Subword Units, ACL 2016.
> - Hugging Face NLP Course, chương 6: Byte-Pair Encoding tokenization và WordPiece tokenization.
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, phần tách subword bằng BPE.
> - Hugging Face Transformers Documentation: tokenizer, `attention_mask`, `token_type_ids`.
