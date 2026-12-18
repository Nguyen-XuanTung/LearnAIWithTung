---
id: xla-13
title: 'Nén ảnh: entropy và mã không mất thông tin'
format: lecture
---

Một khung hình Full HD lưu thẳng, mỗi điểm ảnh ba byte, đã chiếm gần 6 MiB. Video thì có hàng chục khung hình mỗi giây:

```output
=== 1. Một khung hình Full HD 24 bit: 6220800 byte, khoảng 5.93 MiB ===
Một phút video 30 khung hình/giây: 10.43 GiB
```

Không ổ đĩa hay đường truyền nào chịu nổi con số đó, vậy mà một phút video trên mạng chỉ tốn vài chục MiB. Khoảng cách đó là công của nén ảnh (*image compression*, chương 7, tr.201). Bài này trả lời hai câu hỏi: **ảnh dư thừa ở đâu**, và **nén được tới mức nào mà không mất một điểm ảnh nào**. Bài Nén JPEG và biến đổi cosin rời rạc sẽ đi tiếp sang nén có mất mát.

## Ba loại dư thừa

Dữ liệu và thông tin là hai thứ khác nhau (tr.202). Cùng một nội dung có thể ghi bằng nhiều hay ít bit; phần bit không mang thêm thông tin gọi là **dư thừa**. Giáo trình chia làm ba loại:

- **Dư thừa không gian** (*spatial redundancy*): điểm ảnh thường giống điểm bên cạnh, nên phần lớn giá trị của nó đoán được từ láng giềng (tr.204-205).
- **Dư thừa thị giác** (*irrelevant visual data*): chi tiết mà mắt không thấy được, như dao động rất nhanh hoặc chênh lệch rất nhỏ trong vùng tối (tr.205).
- **Dư thừa mã** (*coding redundancy*): dùng 8 bit cho mọi mức xám, kể cả mức hay gặp lẫn mức hiếm gặp (tr.203).

Bỏ dư thừa mã và dư thừa không gian có thể làm mà vẫn khôi phục **chính xác** ảnh gốc: đó là **nén không mất thông tin** (*lossless*). Bỏ dư thừa thị giác thì ảnh khôi phục khác ảnh gốc, nhưng mắt khó nhận ra: đó là **nén mất thông tin** (*lossy*). Bài này chỉ bàn loại thứ nhất.

Để so hai cách ghi cùng một thông tin, một cách dùng $b$ bit, cách kia dùng $b'$ bit, giáo trình định nghĩa **tỷ lệ dư thừa tương đối** (7.1):

$$
R = 1 - \frac{b'}{b}
$$

Ví dụ $b' = b/5$ thì $R = 0{,}8$: 80% số bit của cách ghi dài là thừa.

> [!book] Đối chiếu giáo trình
> Ở tr.202, giáo trình gọi $b'/b$ là tỷ lệ nén. Nhiều tài liệu khác lại gọi $b/b'$ là tỷ lệ nén (*compression ratio*) và nói "nén 5 lần" khi $b/b' = 5$. Hai cách chỉ nghịch đảo nhau, nhưng khi đề hỏi "tỷ lệ nén", nên ghi rõ mình dùng phân số nào.

## Dư thừa mã: không phải mức xám nào cũng như nhau

Giả sử một ảnh chỉ có bốn mức xám, gọi là $a, b, c, d$, với xác suất 0,4; 0,3; 0,2; 0,1. Mã cố định cần 2 bit cho mỗi điểm. Nhưng nếu $a$ chiếm 40% ảnh, cho nó một mã ngắn hơn và đẩy phần dài sang $d$ hiếm gặp thì sao?

Số bit trung bình cho mỗi điểm ảnh là (7.2):

$$
L_{avg} = \sum_k l(k)\,P(k)
$$

với $l(k)$ là độ dài mã của mức $k$. Mã cố định 2 bit cho $L_{avg} = 2$. Mã Huffman ở phần dưới cho bốn ký hiệu các mã dài 1, 2, 3, 3 bit, nên $L_{avg} = 0{,}4 \cdot 1 + 0{,}3 \cdot 2 + 0{,}2 \cdot 3 + 0{,}1 \cdot 3 = 1{,}9$ bit. Câu hỏi tự nhiên tiếp theo: có thể xuống thấp hơn nữa không, và thấp nhất là bao nhiêu?

## Entropy: giới hạn dưới

Lý thuyết thông tin (tr.207-208) đo lượng thông tin của một sự kiện có xác suất $P(x)$ là (7.5):

$$
I(x) = -\log_2 P(x)
$$

Sự kiện chắc chắn xảy ra ($P = 1$) mang 0 bit: biết trước rồi thì không ai cần báo. Tung đồng xu ra mặt ngửa, $P = 1/2$, mang đúng 1 bit. Sự kiện càng hiếm, xảy ra càng "bất ngờ", càng nhiều thông tin.

Lấy trung bình lượng thông tin trên mọi ký hiệu của nguồn, ta được **entropy** (7.6):

$$
H = -\sum_i P(x_i) \log_2 P(x_i)
$$

Với ảnh, ký hiệu là mức xám và $P(k)$ là tỷ lệ điểm ảnh có mức $k$ (7.7). Định lý quan trọng nhất của chương: **không có mã nào ghi được nguồn với ít hơn $H$ bit trung bình mỗi ký hiệu** mà vẫn giải mã đúng (tr.208). Với bốn ký hiệu ở trên:

```output
mã cố định 2 bit, Huffman L_avg = 1.90 bit, entropy H = 1.8464 bit
tỷ lệ dư thừa (7.1) của mã 2 bit so với Huffman: R = 1 - 1.90/2 = 0.050
```

Huffman cho 1,9 bit, chỉ cách giới hạn 1,8464 bit một chút. Ở nguồn này dư thừa mã không nhiều vì bốn xác suất không quá chênh nhau. Ảnh mà phần lớn là một màu nền thì khác hẳn, như bài tập 7.1 phía dưới.

> [!book] Đối chiếu giáo trình
> Trong (7.7), tr.208, tổng được ghi là chạy theo $i$ từ 1 tới $L-1$, trong khi biến trong tổng là $k$. Đúng ra tổng chạy theo $k$ từ 0 tới $L-1$, để mức xám 0 cũng được tính.

## Mã Huffman

Ý tưởng của Huffman (tr.210-211) là: hai ký hiệu hiếm nhất nên có mã dài nhất, và mã của chúng chỉ khác nhau ở bit cuối. Vậy cứ **ghép hai ký hiệu có xác suất nhỏ nhất thành một nút**, coi nút đó như một ký hiệu mới có xác suất bằng tổng, rồi lặp lại cho tới khi chỉ còn một nút. Cây thu được là cây Huffman. Mỗi lần ghép, một nhánh nhận bit 0, nhánh kia nhận bit 1; đọc các bit từ gốc xuống lá là được mã của ký hiệu.

Với nguồn $a, b, c, d$ ở trên:

1. Hai nhỏ nhất là $d$ (0,1) và $c$ (0,2), ghép thành nút $cd$ có xác suất 0,3.
2. Còn $a$ (0,4), $b$ (0,3), $cd$ (0,3). Hai nhỏ nhất là $b$ và $cd$, ghép thành 0,6.
3. Còn $a$ (0,4) và nút 0,6, ghép thành gốc.

Gán bit 1 cho nhánh được lấy ra trước (nhánh nhỏ hơn) ở mỗi lần ghép:

```output
a: P = 0.4  mã Huffman = 1
b: P = 0.3  mã Huffman = 01
c: P = 0.2  mã Huffman = 000
d: P = 0.1  mã Huffman = 001
```

Gán 0 hay 1 cho nhánh nào là tùy ý (tr.211); đổi lại thì được bộ mã khác nhưng độ dài các mã không đổi.

Điểm hay của bộ mã này là **không mã nào là phần đầu của mã khác**. Nhờ vậy chuỗi bit giải được mà không cần dấu phân cách. Thử giải `1010001`: đọc `1` là $a$; tiếp `0` chưa phải mã nào, đọc thêm thành `01` là $b$; `000` là $c$; `1` là $a$. Kết quả: $abca$.

Giáo trình cũng nêu ba điểm yếu (tr.212): mỗi ký hiệu tốn **một số nguyên bit**, phải biết xác suất trước khi dựng cây, và bộ giải mã phải có bảng mã. Điểm yếu thứ nhất đáng kể nhất: ký hiệu có $P = 0{,}9$ chỉ mang $-\log_2 0{,}9 \approx 0{,}152$ bit thông tin nhưng vẫn tốn ít nhất 1 bit.

```snippet
redundancy
```

> [!book] Đối chiếu giáo trình
> Ví dụ 7.1 ở tr.211 dựng cây cho $P(a) = 3/4$, $P(b) = 1/8$, $P(c) = P(d) = 1/16$ và được $a \to 0$, $b \to 10$, $c \to 110$, $d \to 111$; file ví dụ của bài cho đúng bộ mã này. Hình cây Huffman ở trang đó được đánh số Hình 7.2, trùng số với hình ảnh ví dụ ở tr.206.

## Mã số học

Mã số học (*arithmetic coding*, tr.212-214) bỏ hẳn ý tưởng "mỗi ký hiệu một từ mã". Nó mã **cả chuỗi** thành một khoảng con của $[0, 1)$:

1. Bắt đầu với khoảng $[0, 1)$, chia thành các đoạn có độ dài bằng xác suất của từng ký hiệu.
2. Đọc một ký hiệu, thu khoảng về đúng đoạn của ký hiệu đó.
3. Chia khoảng mới theo cùng tỷ lệ, đọc ký hiệu tiếp theo, lặp lại.

Mã chuỗi $cab$ với $P(a) = 0{,}5$, $P(b) = 0{,}3$, $P(c) = 0{,}2$. Ban đầu $a$ chiếm $[0;\ 0{,}5)$, $b$ chiếm $[0{,}5;\ 0{,}8)$, $c$ chiếm $[0{,}8;\ 1)$.

- Đọc $c$: khoảng thành $[0{,}8;\ 1)$, độ rộng 0,2.
- Đọc $a$: lấy nửa đầu của khoảng đó, $[0{,}8;\ 0{,}8 + 0{,}5 \cdot 0{,}2) = [0{,}8;\ 0{,}9)$.
- Đọc $b$: đoạn của $b$ bắt đầu sau 50% và dài 30% khoảng hiện tại: $[0{,}8 + 0{,}5 \cdot 0{,}1;\ 0{,}8 + 0{,}8 \cdot 0{,}1) = [0{,}85;\ 0{,}88)$.

```output
sau 'c': [0.8000, 1.0000)  độ rộng 0.2000
sau 'a': [0.8000, 0.9000)  độ rộng 0.1000
sau 'b': [0.8500, 0.8800)  độ rộng 0.0300
mã nhị phân: 0.110111, từ 0.859375 tới 0.875  (6 bit; lượng thông tin -log2(độ rộng) = 5.059 bit)
```

Độ rộng khoảng cuối bằng tích các xác suất, $0{,}2 \cdot 0{,}5 \cdot 0{,}3 = 0{,}03$. Lấy $-\log_2$ của nó ra 5,059 bit, đúng bằng tổng lượng thông tin của ba ký hiệu. Không có chuyện mỗi ký hiệu phải tròn một số nguyên bit: mã số học tiến sát entropy hơn Huffman khi chuỗi dài.

Còn phải chọn một số trong khoảng để gửi đi. Dòng cuối chọn 6 bit `110111`. Mọi số bắt đầu bằng $0{,}110111$ trong hệ nhị phân đều nằm trong $[0{,}859375;\ 0{,}875)$, mà đoạn này nằm trọn trong $[0{,}85;\ 0{,}88)$. Vì thế bộ giải mã đọc thêm bit nào phía sau cũng không ra khỏi khoảng. Số bit cần dùng luôn nằm trong khoảng từ lượng thông tin tới lượng thông tin cộng 2.

**Giải mã** làm ngược lại (tr.213): số nhận được nằm trong đoạn của ký hiệu nào thì ký hiệu đầu là ký hiệu đó; thu khoảng, lặp lại. Bộ giải mã phải biết khi nào dừng, nên bộ mã gửi kèm độ dài chuỗi hoặc thêm một ký hiệu kết thúc. Khi cài đặt thật, khoảng nhanh chóng trở nên quá nhỏ cho số thực, nên người ta làm trên số nguyên và phóng to khoảng mỗi khi nó hẹp lại (tr.214).

```snippet
arithmetic
```

## Mã loạt dài

Ảnh nhị phân, như trang văn bản quét, có những đoạn dài cùng giá trị. Thay vì ghi từng điểm, **mã loạt dài** (*run-length coding*, tr.214) ghi mỗi đoạn bằng một cặp (giá trị, độ dài):

```output
hàng nhị phân: 000000000111100011111111
các cặp (giá trị, độ dài): [(0, 9), (1, 4), (0, 3), (1, 8)]
chỉ ghi độ dài, bắt đầu bằng loạt 0: [9, 4, 3, 8]
```

Với ảnh nhị phân, các loạt 0 và loạt 1 xen kẽ nhau, nên chỉ cần ghi các độ dài. Các độ dài đó lại có thể nén tiếp bằng Huffman hoặc mã số học.

Mã loạt dài phản tác dụng khi giá trị ít lặp lại:

```output
hàng xám không lặp: [52, 55, 61, 59, 79, 61, 76, 61] -> 8 cặp, tức 16 số thay cho 8
```

Trong JPEG, mã loạt dài được dùng cho các hệ số DCT sau lượng tử, nơi có rất nhiều số 0 liên tiếp (tr.215).

```snippet
rle
```

## Mã dự đoán: nén cả dư thừa không gian

Huffman chỉ nhìn tần suất mức xám, không biết điểm ảnh nào nằm cạnh điểm nào. Nếu xáo trộn mọi điểm ảnh, lược đồ xám giữ nguyên, Huffman cho đúng số bit cũ. Vậy dư thừa không gian vẫn còn nguyên.

**Mã dự đoán** (*predictive coding*, tr.215-217) xử lý chỗ này. Dùng những điểm đã mã để đoán điểm hiện tại, rồi chỉ mã **sai số dự đoán** (7.11):

$$
e_n = f_n - \hat{f}_n
$$

Bộ giải mã có cùng bộ dự đoán, nên khôi phục được chính xác (7.12): $f_n = e_n + \hat{f}_n$. Đơn giản nhất là đoán bằng điểm ngay trước, $\hat{f}_n = f_{n-1}$, tức (7.13) với $k = 1$, $\alpha_1 = 1$:

```output
hàng ảnh: [100, 102, 103, 103, 105, 110, 111, 111]
sai số dự đoán (7.11) với f^_n = f_(n-1): [100, 2, 1, 0, 2, 5, 1, 0]
khôi phục theo (7.12): [100, 102, 103, 103, 105, 110, 111, 111]
```

Dãy sai số gồm những số nhỏ quanh 0 lặp đi lặp lại: lược đồ của nó nhọn, entropy thấp, Huffman nén rất tốt. Trên ảnh camera:

```output
ảnh camera: entropy 7.1507 bit/điểm ảnh
sai số dự đoán 1 chiều, X^ = A: 4.7216 bit/điểm ảnh
sai số dự đoán 2 chiều, X^ = (A + C)/2 làm tròn xuống: 4.4896 bit/điểm ảnh
tỷ lệ sai số 1 chiều nằm trong [-8, 8]: 78.57%
```

Hình 7.7 (tr.217) đặt tên các điểm đã mã quanh điểm hiện tại $X$: $A$ bên trái, $C$ phía trên, $B$ chéo trên trái, $D$ chéo trên phải. Đoán bằng $A$ là dự đoán một chiều. Lấy trung bình $A$ và $C$ dùng thêm hàng phía trên và giảm thêm được một chút. Giáo trình báo 3,06 và 1,44 bit/điểm ảnh cho ảnh của họ (tr.216-217). Ảnh camera có bãi cỏ lấm tấm khó đoán, nên mức giảm nhỏ hơn: lợi ích của dự đoán phụ thuộc vào nội dung ảnh.

```snippet
predict
```

## Thử nén một chuỗi

Gõ một chuỗi bất kỳ và so ba con số: entropy, số bit của Huffman và số bit của mã số học. Vài thứ nên thử:

- `aaabbab`: hình tương tác lấy xác suất từ chính chuỗi, $P(a) = 4/7$ và $P(b) = 3/7$, khác với đề bài tập 7.4 bên dưới. Hai ký hiệu gần ngang nhau, entropy gần 1 bit mỗi ký hiệu. Huffman, mã số học và mã cố định 1 bit đều tốn 7 bit: chuỗi này gần như không có dư thừa mã.
- `aaaaaaab`: một ký hiệu chiếm áp đảo. Huffman vẫn phải tốn 1 bit cho mỗi ký hiệu, tức 8 bit, còn mã số học chỉ cần 5 bit, sát với entropy của cả chuỗi. Với 15 chữ `a` và một chữ `b`, Huffman tốn 16 bit, mã số học chỉ 6 bit.
- Một chuỗi toàn một chữ, như `aaaaaaaa`: entropy bằng 0. Mã số học chỉ cần 1 bit cho cả chuỗi.
- Một chuỗi ngắn với nhiều chữ khác nhau, như `mississippi`: Huffman và mã số học chênh nhau không quá một hai bit. Ưu thế của mã số học chỉ rõ khi xác suất rất lệch.

```sim
huffman text=aaabbab
```

## Tự làm trên giấy

Các đáp án được kiểm tra bằng file ví dụ của bài.

**Bài 1** (bài tập 7.1, tr.230). Ảnh trong Bảng 7.1 (tr.207) chỉ có bốn mức xám: 0 với xác suất 0,085; 140 với 0,035; 204 với 0,295; 255 với 0,585. Tính entropy.

> [!solution] Lời giải
> $H = -(0{,}085 \log_2 0{,}085 + 0{,}035 \log_2 0{,}035 + 0{,}295 \log_2 0{,}295 + 0{,}585 \log_2 0{,}585)$. Bốn số hạng lần lượt khoảng 0,302; 0,169; 0,520; 0,452. Cộng lại:
>
> ```output
> entropy = 1.4436 bit/điểm ảnh
> ```
>
> Giáo trình làm tròn thành 1,444 (tr.208). So với 8 bit/điểm ảnh, $R = 1 - 1{,}444/8 \approx 0{,}82$: hơn 80% số bit là dư thừa.

**Bài 2** (bài tập 7.2, tr.230). Dựng mã Huffman cho ảnh ở Bài 1 và tính độ dài mã trung bình.

> [!solution] Lời giải
> Hai mức hiếm nhất là 140 và 0, xác suất 0,035 và 0,085; ghép thành nút 0,12. Tiếp theo ghép nút đó với mức 204 thành 0,415. Cuối cùng ghép với mức 255, xác suất 0,585, thành gốc. Gán bit 1 cho nhánh nhỏ hơn mỗi lần ghép:
>
> ```output
> Huffman: 0 -> 110, 140 -> 111, 204 -> 10, 255 -> 0  L_avg = 1.535 bit
> ```
>
> Độ dài các mã là 3, 3, 2, 1, giống Mã 2 trong Bảng 7.1; giáo trình gán 0 và 1 ngược lại nên các bit khác. $L_{avg} = 0{,}085 \cdot 3 + 0{,}035 \cdot 3 + 0{,}295 \cdot 2 + 0{,}585 \cdot 1 = 1{,}535$ bit, cao hơn entropy 1,4436 khoảng 0,09 bit.

**Bài 3** (bài tập 7.4, tr.230). Dùng mã số học biểu diễn chuỗi `aaabbab` bằng một số thực trong $[0, 1)$, biết $P(a) = 0{,}75$, $P(b) = 0{,}25$.

> [!solution] Lời giải
> $a$ chiếm phần đầu 3/4 của khoảng, $b$ chiếm phần cuối 1/4. Ba chữ $a$ đầu thu khoảng về $[0;\ 27/64)$. Chữ $b$ thứ nhất lấy phần cuối 1/4: $[27/64 \cdot 3/4;\ 27/64) = [81/256;\ 27/64)$. Tiếp tục:
>
> ```output
> sau 'b': [81/256, 27/64) = [0.316406, 0.421875)
> sau 'b': [405/1024, 27/64) = [0.395508, 0.421875)
> sau 'a': [405/1024, 1701/4096) = [0.395508, 0.415283)
> sau 'b': [6723/16384, 1701/4096) = [0.410339, 0.415283)
> ```
>
> Mọi số trong $[0{,}410339;\ 0{,}415283)$ đều được, ví dụ 0,4125. Nếu phải gửi bằng bit, dùng 9 bit `011010011`, tức khoảng $[0{,}412109;\ 0{,}414063)$ nằm trọn trong khoảng mã. Lượng thông tin của chuỗi là $-\log_2(1701/4096 - 6723/16384) \approx 7{,}66$ bit, ít hơn 1 bit mỗi ký hiệu mà Huffman phải dùng cho nguồn hai ký hiệu.

**Bài 4** (bài tập 7.5, tr.230). Về bản chất, mã số học khác mã Huffman ở điểm nào?

> [!solution] Lời giải
> Huffman ánh xạ **từng ký hiệu** sang một từ mã có số nguyên bit, nên mỗi ký hiệu tốn ít nhất 1 bit. Mã số học ánh xạ **cả chuỗi** sang một khoảng con của $[0, 1)$; mỗi ký hiệu thu hẹp khoảng theo đúng xác suất của nó, nên tổng số bit sát với tổng lượng thông tin, kể cả khi một ký hiệu chỉ mang một phần nhỏ của 1 bit. Đổi lại, mã số học tính toán phức tạp hơn và phải xử lý khoảng ngày càng hẹp (tr.212-214).

```snippet
check
```

## Điều cần mang theo

- Nén không mất thông tin bỏ dư thừa mã và dư thừa không gian; ảnh khôi phục giống hệt ảnh gốc.
- Entropy $H = -\sum P \log_2 P$ là số bit trung bình tối thiểu mỗi ký hiệu.
- Huffman: ghép hai nút nhỏ nhất cho tới khi còn một; mã có tính tiền tố nên giải được không cần dấu phân cách; mỗi ký hiệu tốn số nguyên bit.
- Mã số học thu hẹp một khoảng theo xác suất; độ rộng cuối bằng tích các xác suất, nên số bit sát với lượng thông tin của cả chuỗi.
- Mã loạt dài hợp với ảnh nhị phân và dãy nhiều số 0; mã dự đoán biến dư thừa không gian thành sai số nhỏ có entropy thấp.
