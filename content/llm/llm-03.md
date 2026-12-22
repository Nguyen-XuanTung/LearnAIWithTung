---
id: llm-03
title: Token và tokenizer
format: lecture
---

API của các mô hình tính tiền theo token, cửa sổ ngữ cảnh đo bằng token, giới hạn độ dài câu trả lời cũng tính bằng token. Vậy token là gì? Và vì sao cùng một ý, viết bằng tiếng Việt đôi khi tốn nhiều token hơn tiếng Anh?

## Mô hình không đọc chữ cái

Mô hình làm việc với số, không với chữ. Trước khi vào mô hình, văn bản được một chương trình gọi là **tokenizer** cắt thành các mẩu, mỗi mẩu là một **token** và có một số hiệu trong bộ từ vựng. Một token có thể là cả một từ, một phần của từ, một dấu câu hay một dấu cách.

Vì sao không cắt theo từ? Vì bộ từ vựng sẽ phải vô hạn: tên riêng, từ mới, lỗi chính tả, code. Vì sao không cắt theo từng chữ cái? Vì chuỗi sẽ rất dài, mô hình phải xử lý quá nhiều bước. Cách ở giữa là cắt thành những mẩu hay gặp.

## Byte pair encoding, tính tay

Cách phổ biến nhất để học ra các mẩu đó là byte pair encoding (BPE), được Sennrich và cộng sự dùng cho dịch máy năm 2016:

1. Bắt đầu với từng ký tự riêng lẻ.
2. Đếm xem cặp hai mẩu đứng cạnh nhau nào xuất hiện nhiều nhất trong dữ liệu.
3. Gộp cặp đó thành một mẩu mới, thêm vào bộ từ vựng.
4. Lặp lại cho tới khi đủ số mẩu mong muốn.

Ví dụ với vài câu tiếng Việt về học máy, cặp xuất hiện nhiều nhất đầu tiên là "▁n" và "g", tức chữ "ng" ở đầu từ (dấu ▁ đánh dấu chỗ bắt đầu một từ). Sau đó tới "n" với "h", rồi "ọ" với "c", rồi "▁h" với "ọc" thành "▁học". Sau vài chục lần gộp, những từ hay gặp như "▁học", "▁mô", "▁hình" đã thành một token trọn vẹn.

Đếm tay được. Văn bản tiếng Việt của mô phỏng là một đoạn sáu câu lặp 3 lần. Trong một đoạn, từ bắt đầu bằng "ng" có "ngôn" 3 lần, "ngữ" 3 lần, "ngày" 1 lần, tổng 7. Nhân 3 lần lặp được 21, đúng số lần cặp "▁n" và "g" xuất hiện. "học" có 5 lần trong một đoạn, nên cặp "ọ" và "c" gặp 15 lần.

Thử ngay. Kéo thanh số phép ghép về 0 để thấy mỗi ký tự là một token, rồi tăng dần:

```sim
tokenizer
```

## Vì sao tiếng Việt có thể tốn hơn

Trong mô phỏng, câu "mô hình ngôn ngữ học từ dữ liệu" có 24 ký tự không kể dấu cách, nên khi chưa ghép gì nó là 24 token. Hình dưới đếm lại số token mỗi khi tokenizer học thêm 5 phép ghép:

```figure
/images/fig/llm/bpe-curve.png | Số token của hai câu khi tokenizer học dần 0 đến 60 phép ghép
caption: Cùng thuật toán BPE, chỉ khác văn bản dùng để học. Số đếm bằng đúng mã của mô phỏng bên trên.
```

Tokenizer học từ văn bản Việt đưa câu tiếng Việt từ 24 xuống 9 token sau 20 phép ghép, rồi đứng yên: ▁mô, ▁hình, ▁ngôn, ▁ngữ, ▁học, ▁t, ừ, ▁dữ, ▁liệu. Chỉ "từ" còn bị cắt đôi, vì 60 phép ghép đã dành cho những cặp gặp nhiều hơn. Tokenizer học từ văn bản Anh không có phép ghép nào dùng được cho câu này, nên vẫn 24 token.

Câu tiếng Anh "the model learns from data" thì ngược lại: 9 token với tokenizer tiếng Anh, 10 token với tokenizer tiếng Việt. Ở câu tiếng Việt, tỉ lệ là 24/9, tức khoảng 2,7 lần số token cho cùng một câu.

Tokenizer của các mô hình thật học từ dữ liệu nhiều ngôn ngữ, nhưng tiếng Anh thường chiếm phần lớn. Hệ quả: cùng một nội dung, tiếng Việt có thể cần nhiều token hơn. Nhiều token hơn nghĩa là tốn tiền hơn, chậm hơn, và chiếm nhiều chỗ hơn trong cửa sổ ngữ cảnh. Mức chênh lệch cụ thể tùy từng tokenizer. Muốn biết chính xác, đếm thử bằng công cụ đếm token của nhà cung cấp.

Một chi tiết nữa: chữ có dấu tốn nhiều byte hơn. "ữ" chiếm 3 byte trong UTF-8, trong khi "u" chỉ 1 byte. Câu trên có 31 ký tự kể cả dấu cách nhưng chiếm 44 byte. Nhiều tokenizer hiện đại làm việc trên byte, nên không bao giờ gặp ký tự "lạ" không biểu diễn được, nhưng một chữ hiếm có thể bị cắt thành vài token byte.

## Những hệ quả thú vị

- **Đếm chữ cái khó với mô hình.** Mô hình thấy "▁học" là một khối, không thấy ba chữ cái h, ọ, c. Câu hỏi kiểu "từ này có mấy chữ n" dễ làm mô hình sai.
- **Số bị cắt lạ.** "2026" có thể là một token hoặc hai, tùy tokenizer. Đây là một lý do mô hình tính nhẩm số dài không đáng tin.
- **Bộ từ vựng của mô hình thật** thường có từ vài chục nghìn tới vài trăm nghìn token.

> [!note] Quy đổi nhanh
> Với tiếng Anh, người ta hay ước lượng 1 token khoảng 3 đến 4 ký tự. Đừng dùng con số đó cho tiếng Việt. Đếm bằng tokenizer thật của mô hình bạn dùng.

## Tự kiểm tra

**1.** Với thuật toán BPE, sau khi đã gộp "▁h" với "ọc" thành "▁học", câu "sinh viên học máy học" chứa token "▁học" mấy lần?

> [!solution] Lời giải
> Hai lần, ứng với hai chữ "học" đứng đầu từ. Trong mô phỏng với tokenizer tiếng Việt, câu này thành 7 token: ▁s, inh, ▁v, iên, ▁học, ▁máy, ▁học.

**2.** Một ứng dụng tiếng Việt chạy ổn khi thử bằng câu hỏi tiếng Anh, nhưng khi dùng thật thì hóa đơn API cao hơn dự tính. Một nguyên nhân có thể là gì?

> [!solution] Lời giải
> Cùng nội dung, văn bản tiếng Việt có thể cần nhiều token hơn với tokenizer của mô hình, nên cả prompt lẫn câu trả lời tốn hơn. Nên ước lượng chi phí bằng dữ liệu tiếng Việt thật, đếm bằng tokenizer của đúng mô hình đó.

**3.** Vì sao hỏi mô hình "từ strawberry có mấy chữ r" lại là một câu khó với nó?

> [!solution] Lời giải
> Mô hình nhận từ đó dưới dạng một hoặc vài token, không phải chuỗi chữ cái. Nó không "nhìn thấy" từng chữ r, mà phải suy ra từ những gì đã học về cách viết của token đó. Các mô hình mới làm tốt hơn, đặc biệt khi được phép viết ra từng chữ trước khi đếm.

> [!sources]
> - Sennrich, Haddow, Birch, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909), ACL 2016.
> - Hugging Face, [NLP Course](https://huggingface.co/learn/nlp-course/), chương về tokenizer.
> - Jurafsky và Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), chương về từ và token.
