---
id: xla-45
title: Mã Huffman
format: lecture
---

Bài [Độ đo thông tin và chất lượng ảnh](/#/lesson/xla-44) cho biết giới hạn: mã từng điểm theo lược đồ xám thì không xuống dưới entropy được. Còn thiếu một cách **dựng** bộ mã đạt sát giới hạn đó. Mã Huffman (tr.210) là cách phổ biến nhất: cho trước xác suất các ký hiệu, nó dựng bộ mã có độ dài trung bình nhỏ nhất trong mọi bộ mã gán cho mỗi ký hiệu một chuỗi bit và giải được mà không cần dấu phân cách.

## Ý tưởng: ghép hai ký hiệu hiếm nhất

Hai ký hiệu hiếm nhất nên có mã dài nhất, và mã của chúng chỉ cần khác nhau ở bit cuối. Vậy cứ **ghép hai nút có xác suất nhỏ nhất thành một nút** mới, có xác suất bằng tổng, rồi lặp lại cho tới khi chỉ còn một nút (tr.210-211). Cây thu được là cây Huffman. Mỗi lần ghép, một nhánh nhận bit 0, nhánh kia nhận bit 1; đọc các bit từ gốc xuống lá là được mã của ký hiệu.

**Tính tay.** Năm ký hiệu với số lần xuất hiện trên 100: $a$ 35, $b$ 25, $c$ 20, $d$ 12, $e$ 8.

1. Hai nhỏ nhất là $e$ (8) và $d$ (12), ghép thành nút 20.
2. Còn 35, 25, 20, 20. Hai nút 20 hòa nhau; ghép chúng thành 40.
3. Còn 35, 25, 40. Hai nhỏ nhất là $b$ và $a$, ghép thành 60.
4. Còn 40 và 60, ghép thành gốc 100.

Ở mỗi lần ghép, nút lấy ra trước nhận bit 1. Gán bit nào cho nhánh nào là tùy ý (tr.211): đổi lại thì được bộ mã khác, nhưng độ dài các mã không đổi.

```output
bước 1: e (8) + d (12) = 20
bước 2: ed (20) + c (20) = 40
bước 3: b (25) + a (35) = 60
bước 4: edc (40) + ba (60) = 100
  a: P = 0.35  mã 00
  b: P = 0.25  mã 01
  c: P = 0.20  mã 10
  d: P = 0.12  mã 110
  e: P = 0.08  mã 111
L_avg = 2.20 bit
H = 2.1531 bit
```

```figure
/images/xla/fig/c7-hf-tree.png | Cây Huffman của năm ký hiệu
caption: Số trong mỗi nút là tổng số lần xuất hiện. Đi từ gốc xuống lá, ghi lại các bit trên đường đi: e là 1, 1, 1.
```

Độ dài trung bình theo (7.2) là $0{,}35 \cdot 2 + 0{,}25 \cdot 2 + 0{,}2 \cdot 2 + 0{,}12 \cdot 3 + 0{,}08 \cdot 3 = 2{,}2$ bit, cách entropy 2,1531 bit chưa tới 0,05 bit. Mã cố định cho năm ký hiệu cần 3 bit.

```snippet
build
```

## Giải mã không cần dấu phân cách

Trong bộ mã Huffman, **không mã nào là phần đầu của mã khác**, vì mọi ký hiệu đều nằm ở lá. Nhờ vậy chuỗi bit giải được bằng cách đọc từng bit, dừng ngay khi gặp một mã có trong bảng:

```output
mã 'badce': 010011010111
đọc lần lượt: 01->b 00->a 110->d 10->c 111->e
có mã nào là phần đầu của mã khác: False
```

Thử với một bộ mã không có tính chất đó, chẳng hạn $a \to 0$, $b \to 01$: chuỗi `01` có thể là $b$, hoặc $a$ rồi một ký hiệu khác bắt đầu bằng `1`. Bộ giải mã không biết dừng ở đâu.

```snippet
decode
```

## Huffman trên ảnh

Ký hiệu bây giờ là mức xám, số lần xuất hiện lấy từ lược đồ xám. Làm với ảnh camera và với ảnh hiệu theo hàng của bài [Vì sao nén được ảnh](/#/lesson/xla-43):

```output
ảnh gốc: 256 giá trị, H = 7.151
  Huffman L_avg = 7.184 bit, mã dài nhất 13 bit
ảnh hiệu: 256 giá trị, H = 4.706
  Huffman L_avg = 4.726 bit, mã dài nhất 15 bit
```

Trên ảnh gốc, Huffman chỉ bớt được khoảng 0,8 bit mỗi điểm so với 8 bit: lược đồ xám của ảnh camera trải khá rộng. Trên ảnh hiệu, các giá trị dồn quanh 0 nên Huffman xuống còn 4,726 bit. Ghép một phép biến đổi bỏ dư thừa không gian với Huffman bỏ dư thừa mã chính là khung của các bộ nén ảnh.

```snippet
camera
```

## Ba điểm yếu

Giáo trình nêu ba điểm yếu (tr.212):

1. **Mỗi ký hiệu tốn một số nguyên bit.** Ký hiệu có $P = 0{,}9$ chỉ mang 0,152 bit thông tin nhưng vẫn tốn ít nhất 1 bit.
2. **Phải biết xác suất trước** khi dựng cây. Có những biến thể tự ước lượng xác suất trong lúc nén, nhưng cập nhật lại cây khá phức tạp.
3. **Cả bộ nén và bộ giải nén phải giữ bảng mã**, và với các hệ phức tạp như nén video, bảng này rất lớn.

Điểm yếu thứ nhất thấy rõ với nguồn hai ký hiệu:

```output
P = 0,9 và 0,1: H = 0.469 bit, Huffman 1 bit
mã theo cặp: 0.645 bit mỗi ký hiệu
```

> [!deep] Đào sâu: mã theo nhóm ký hiệu
> Một cách chữa điểm yếu thứ nhất là coi mỗi **cặp** ký hiệu là một ký hiệu mới: bốn cặp $xx, xy, yx, yy$ có xác suất 0,81; 0,09; 0,09; 0,01. Dựng Huffman cho bốn cặp đó rồi chia độ dài trung bình cho 2, được 0,645 bit mỗi ký hiệu ban đầu, gần entropy hơn hẳn 1 bit. Nhóm càng dài càng sát entropy, nhưng bảng mã lớn lên theo cấp số nhân. Mã số học ở mục 7.2.2 của sách giải quyết điểm yếu này theo cách khác: mã cả chuỗi thành một số.

```snippet
weak
```

Dù vậy, mã Huffman được dùng rộng rãi: giáo trình kể ZIP, MPEG và MP3 (tr.211-212), và bài [Chuẩn nén JPEG](/#/lesson/xla-14) cũng dùng nó ở bước cuối.

> [!book] Đối chiếu giáo trình
> Ví dụ 7.1 ở tr.211 dựng cây cho $P(a) = 3/4$, $P(b) = 1/8$, $P(c) = P(d) = 1/16$ và được $a \to 0$, $b \to 10$, $c \to 110$, $d \to 111$. File ví dụ của bài cho đúng bộ mã này:
>
> ```output
> ví dụ 7.1: a -> 0, b -> 10, c -> 110, d -> 111
> ```
>
> Hình cây Huffman ở tr.211 được đánh số Hình 7.2, trùng số với ảnh ví dụ ở tr.206.

```snippet
book
```

## Thử mã một chuỗi

Gõ một chuỗi và xem bảng mã Huffman, độ dài trung bình và entropy. Phần dưới của hình là mã số học cho cùng chuỗi, để so.

```sim
huffman text=abracadabra
```

## Tự kiểm tra

**Câu 1.** Năm ký hiệu $p, q, r, s, t$ xuất hiện 40, 30, 15, 10 và 5 lần trên 100. Dựng cây Huffman, ghi mã từng ký hiệu và tính $L_{avg}$.

> [!hint] Gợi ý
> Ghép $t$ với $s$ trước. Ở mỗi bước, xếp lại các nút theo số lần xuất hiện rồi ghép hai nút nhỏ nhất.

> [!solution] Lời giải
> Ghép $t + s = 15$; hai nút 15 hòa, ghép thành 30; còn 40, 30, 30, ghép hai nút 30 thành 60; cuối cùng $p$ với 60. Độ dài mã: $p$ 1 bit, $q$ 2 bit, $r$ 3 bit, $s$ và $t$ 4 bit. $L_{avg} = 0{,}4 + 0{,}6 + 0{,}45 + 0{,}4 + 0{,}2 = 2{,}05$ bit, entropy 2,009 bit.
>
> ```output
> câu 1: p:1 q:00 r:010 s:0110 t:0111
>   L_avg = 2.05, H = 2.009
> ```
>
> Mã cụ thể có thể khác nếu bạn gán bit hoặc phá hòa theo cách khác, nhưng độ dài trung bình vẫn là 2,05 bit.

```snippet
check
```

**Câu 2** (hỏi miệng). Vì sao Huffman trên ảnh hiệu tốt hơn nhiều so với trên ảnh gốc, dù cả hai đều có 256 giá trị?

> [!solution] Lời giải
> Huffman chỉ khai thác việc các giá trị xuất hiện không đều. Lược đồ của ảnh gốc trải rộng nên entropy cao, 7,151 bit. Lược đồ của ảnh hiệu dồn quanh 0 nên entropy chỉ 4,706 bit, và Huffman bám sát con số đó.

**Câu 3** (hỏi miệng). Có khi nào Huffman đạt đúng entropy không?

> [!solution] Lời giải
> Có, khi mọi xác suất là lũy thừa của 1/2, như 1/2, 1/4, 1/8, 1/8: khi đó $-\log_2 P$ là số nguyên và Huffman cho mỗi ký hiệu đúng số bit đó. Với các xác suất khác, phần làm tròn lên số nguyên bit làm $L_{avg}$ lớn hơn entropy một chút, nhưng không quá 1 bit.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 7.2.1, tr.210-212; ví dụ 7.1.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
