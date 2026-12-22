---
id: xla-48
title: Bài tập chương 7
format: lecture
---

Chương 7 kết thúc bằng mười bài tập (tr.230-231). Bài 7.1 và 7.2 hỏi về entropy và mã Huffman, bài 7.4 và 7.5 về mã số học, bài 7.7 nén một khối 4 × 4. Bài 7.8 và 7.9 ghép mã dự đoán với JPEG; ba bài 7.3, 7.6 và 7.10 yêu cầu viết chương trình. Mỗi bài đi theo cùng một khuôn:

- **Đề sách hỏi gì**: tóm tắt yêu cầu, kèm số trang để mở sách ra đọc.
- **Bài tương tự**: cùng kiểu, số liệu riêng.
- **Gợi ý** rồi **lời giải**, đều gập sẵn. Tự làm trước, mở gợi ý khi bí, mở lời giải sau cùng.

Làm xong bài tương tự thì quay lại làm đề gốc theo đúng các bước đó. Sách không in đáp án. Lời giải ở đây do chúng tôi tính và kiểm chứng bằng mã chạy được; nếu cách hiểu đề của giảng viên khác, hãy theo giảng viên. Ba bài lập trình được giải bằng Python thay cho Matlab, đề sách cho phép dùng ngôn ngữ khác.

## Entropy và mã Huffman

### Bài 7.1: entropy của một ảnh

**Đề sách hỏi gì.** Tính entropy của ảnh Hình 7.2, với phân bố mức xám cho trong Bảng 7.1 (tr.206-207). Công thức là (7.7), tr.208.

**Bài tương tự.** Ảnh ngôi nhà 8 × 8 dưới đây có năm mức xám: nền 255, viền 0, mái 96, tường 192 và cửa 64. Tính entropy của ảnh.

```figure
/images/xla/fig/c7-bt-house.png | Ảnh ngôi nhà, phóng to 24 lần | pixelated
caption: Ảnh 8 × 8 do chúng tôi vẽ cho bài này.
```

```matrix
[Ngôi nhà | shade=255]
255 255 255 0 0 255 255 255
255 255 0 96 96 0 255 255
255 0 96 96 96 96 0 255
0 0 0 0 0 0 0 0
255 0 192 192 192 192 0 255
255 0 192 64 64 192 0 255
255 0 192 64 64 192 0 255
255 0 0 0 0 0 0 255
caption: Giá trị các điểm của ảnh ngôi nhà.
```

> [!hint] Gợi ý
> Đếm số điểm của từng mức rồi chia cho 64 để được $P(k)$. Mức không xuất hiện có $P(k) = 0$ và không góp gì vào tổng. Entropy là $-\sum P(k) \log_2 P(k)$.

> [!solution] Lời giải
> Đếm được 26 điểm viền, 20 điểm nền, 8 điểm tường, 6 điểm mái và 4 điểm cửa, cộng lại đủ 64. Từng số hạng $-P \log_2 P$:
>
> - mức 0: $0{,}40625 \times \log_2(64/26) = 0{,}40625 \times 1{,}2996 \approx 0{,}5280$;
> - mức 255: $0{,}3125 \times \log_2 3{,}2 \approx 0{,}5244$;
> - mức 192: $0{,}125 \times 3 = 0{,}375$;
> - mức 96: $0{,}09375 \times \log_2(64/6) \approx 0{,}3202$;
> - mức 64: $0{,}0625 \times 4 = 0{,}25$.
>
> Cộng lại được khoảng 1,9975 bit mỗi điểm. Năm mức mà chỉ cần chưa tới 2 bit, vì hai mức viền và nền chiếm gần ba phần tư số điểm.
>
> ```snippet
> bt71
> ```
>
> ```output
> mức  số điểm   P(k)
>    0     26   0.4062
>  255     20   0.3125
>  192      8   0.1250
>   96      6   0.0938
>   64      4   0.0625
> entropy H = 1.9975 bit/điểm
> ```

### Bài 7.2: mã Huffman cho ảnh đó

**Đề sách hỏi gì.** Dùng mã Huffman tìm ánh xạ giữa các mức xám và các từ mã cho ảnh của bài 7.1 (tr.230).

**Bài tương tự.** Lập mã Huffman cho ảnh ngôi nhà. Tính tổng số bit của ảnh và so với entropy vừa tính.

> [!hint] Gợi ý
> Làm như bài [Mã Huffman](/#/lesson/xla-45): ghép hai nút có số điểm ít nhất, lặp lại tới khi còn một nút. Dùng thẳng số điểm thay cho xác suất, kết quả như nhau mà tính gọn hơn.

> [!solution] Lời giải
> Bốn lần ghép: $4 + 6 = 10$, rồi $8 + 10 = 18$, rồi $18 + 20 = 38$, cuối cùng $26 + 38 = 64$. Mức 0 chỉ qua một lần ghép nên mã dài 1 bit; mức 255 dài 2 bit; mức 192 dài 3 bit; hai mức 96 và 64 dài 4 bit. Theo quy ước của bài Mã Huffman, nút lấy ra trước nhận bit 1:
>
> ```snippet
> bt72
> ```
>
> ```output
> mức  số điểm  mã
>    0     26    1
>  255     20    00
>  192      8    011
>   96      6    0100
>   64      4    0101
> tổng 130 bit, 2.0312 bit/điểm
> mã 3 bit cố định: 192 bit
> mã 8 bit: 512 bit
> ```
>
> Tổng $26 \times 1 + 20 \times 2 + 8 \times 3 + 6 \times 4 + 4 \times 4 = 130$ bit, tức 2,03 bit mỗi điểm, chỉ hơn entropy 0,034 bit. Ít hơn mã 3 bit cố định 62 bit và nhỏ hơn mã 8 bit gần 4 lần. Nếu gán bit 0 và 1 theo cách khác thì các từ mã khác đi, nhưng độ dài và tổng 130 bit giữ nguyên.
>
> Làm đề gốc xong, hãy so độ dài các từ mã tìm được với cột Mã 2 của Bảng 7.1.

### Bài 7.3: chương trình mã Huffman cho file văn bản

**Đề sách hỏi gì.** Viết chương trình nhận một file văn bản, xuất chuỗi bit 0 và 1 theo mã Huffman, qua ba bước: tính phân bố xác suất các ký hiệu, dựng cây Huffman, ánh xạ từng ký hiệu sang mã (tr.230).

> [!hint] Gợi ý
> Đọc file với bảng mã UTF-8 để mỗi chữ có dấu là một ký hiệu. `collections.Counter` đếm số lần xuất hiện; hàm `huffman` của bài Mã Huffman dựng cây từ chính các số đếm đó.

> [!solution] Lời giải
> Ba bước a, b, c là ba dòng trong hàm `huffman_file`. Hàm `unhuffman` giải mã để kiểm tra: mã Huffman là mã tiền tố, không từ mã nào là phần đầu của từ mã khác, nên cứ đọc tới khi chuỗi bit đang gom trùng một từ mã là cắt được ngay.
>
> ```snippet
> bt73
> ```
>
> ```output
> ký hiệu  lần  mã
>   'c'      4  00
>   ' '      3  10
>   'o'      2  010
>   'n'      2  011
>   'á'      1  111
>   'u'      1  1100
>   'a'      1  1101
> 14 ký tự thành 37 bit:
>   0001001110001111000010011100
>   011001101
> giải mã đúng: True
> ```
>
> Chữ `á` khác chữ `a`, nên là một ký hiệu riêng. Muốn giải mã được thì bên nhận phải có cả bảng mã, nên file nén thật còn phải ghi bảng mã vào phần đầu. Với một câu ngắn như thế này, bảng mã có thể dài hơn chính dữ liệu.

## Mã số học

### Bài 7.4: biểu diễn một chuỗi bằng một số thực

**Đề sách hỏi gì.** Dùng mã số học biểu diễn chuỗi 'aaabbab' bằng một số thực trong $[0, 1]$, biết $P(a) = 0{,}75$ và $P(b) = 0{,}25$ (tr.230).

**Bài tương tự.** Làm như vậy với chuỗi 'abaaa', biết $P(a) = 0{,}8$ và $P(b) = 0{,}2$.

> [!hint] Gợi ý
> Như bài [Mã số học](/#/lesson/xla-46): $a$ giữ phần đầu của khoảng hiện tại, $b$ giữ phần sau. Mỗi ký hiệu thu khoảng lại: cận dưới mới bằng cận dưới cũ cộng độ rộng nhân điểm bắt đầu của ký hiệu, độ rộng mới bằng độ rộng cũ nhân xác suất của ký hiệu.

> [!solution] Lời giải
> Khoảng ban đầu là $[0, 1)$. Ký hiệu $a$ ứng với $[0;\ 0{,}8)$, ký hiệu $b$ ứng với $[0{,}8;\ 1)$.
>
> - $a$: $[0;\ 0{,}8)$, rộng 0,8.
> - $b$: cận dưới $0 + 0{,}8 \times 0{,}8 = 0{,}64$, rộng $0{,}8 \times 0{,}2 = 0{,}16$, được $[0{,}64;\ 0{,}8)$.
> - $a$: giữ phần đầu, rộng $0{,}16 \times 0{,}8 = 0{,}128$, được $[0{,}64;\ 0{,}768)$.
> - Hai ký hiệu $a$ cuối làm tương tự, được $[0{,}64;\ 0{,}72192)$.
>
> ```snippet
> bt74
> ```
>
> ```output
>   a: [0.00000, 0.80000)
>   b: [0.64000, 0.80000)
>   a: [0.64000, 0.76800)
>   a: [0.64000, 0.74240)
>   a: [0.64000, 0.72192)
> độ rộng 0.08192, thông tin 3.61 bit
> mã 10101, tức số 0.65625
> giải mã: abaaa
> ```
>
> Mọi số trong $[0{,}64;\ 0{,}72192)$ đều là một đáp án, ví dụ 0,7. Số ghi được bằng ít bit nhất là $0{,}10101$ trong hệ nhị phân, tức $1/2 + 1/8 + 1/32 = 0{,}65625$: chỉ 5 bit cho 5 ký hiệu. Độ rộng khoảng là $0{,}8^4 \times 0{,}2 = 0{,}08192$, ứng với lượng thông tin 3,61 bit. Bên giải mã cần biết chuỗi dài 5 ký hiệu, hoặc phải có một ký hiệu báo hết chuỗi; nếu không, nó cứ giải tiếp ra $a$ mãi.

### Bài 7.5: mã số học khác mã Huffman ở đâu

**Đề sách hỏi gì.** Về bản chất, nén số học khác nén Huffman ở điểm nào (tr.230)? Đây là câu hỏi lý thuyết, không có số liệu.

> [!hint] Gợi ý
> Hỏi hai câu: mỗi phương pháp gán mã cho cái gì, một ký hiệu hay cả chuỗi? Một ký hiệu có thể tốn ít hơn 1 bit không?

> [!solution] Lời giải
> Mã Huffman gán cho **mỗi ký hiệu** một từ mã có số bit nguyên, nên mỗi ký hiệu tốn ít nhất 1 bit. Nó chỉ đạt đúng entropy khi mọi xác suất đều là lũy thừa của 1/2. Mã số học gán cho **cả chuỗi** một khoảng con của $[0, 1)$ có độ rộng bằng tích các xác suất. Số bit của cả chuỗi xấp xỉ lượng thông tin của chuỗi, nên một ký hiệu rất hay gặp có thể chỉ tốn một phần nhỏ của bit. Trong bài Mã số học, chuỗi 19 chữ x và 1 chữ y tốn 7 bit với mã số học nhưng 20 bit với mã Huffman. Cả hai đều không mất thông tin. Đổi lại, mã số học phải tính rất chính xác, như bài 7.6 sẽ cho thấy, và phải chờ hết chuỗi mới có khoảng cuối cùng.

Hình tương tác dưới đây mở đầu bằng câu của bài 7.3 đã bỏ dấu. Với câu này, mã số học tốn 36 bit, còn hơn mã Huffman 1 bit: chuỗi ngắn và không lệch thì phần lợi nhỏ hơn mấy bit phải trả để chốt khoảng cuối. Gõ chuỗi lệch `aaaaaaab` thì mã số học chỉ cần 5 bit, mã Huffman cần 8 bit.

```sim
huffman text=con_ca_con_cua
```

### Bài 7.6: chương trình mã số học cho file văn bản

**Đề sách hỏi gì.** Viết chương trình nhận một file văn bản đủ nhỏ, xuất một số thực trong $[0, 1]$ là biểu diễn số học của văn bản (tr.230).

> [!hint] Gợi ý
> Dùng phân số đúng tuyệt đối (`fractions.Fraction`) cho cận dưới và cận trên, như bài Mã số học. Thử thêm bản dùng số thực thông thường của máy tính và xem nó hỏng ở đâu: đó là lý do đề ghi "đủ nhỏ".

> [!solution] Lời giải
> Hàm `arithmetic_file` đọc file, lấy xác suất bằng tần suất của từng ký hiệu, chạy mã số học bằng phân số và trả về mã nhị phân ngắn nhất. Hàm `arithmetic_float` làm y hệt bằng số thực 64 bit.
>
> ```snippet
> bt76
> ```
>
> ```output
> 62 ký tự, mã dài 171 bit
> số thực: 0.567336960988...
> giải mã đúng: True
> số thực 64 bit: hết chỗ ở ký tự 22
>   low = high = 0.567336960988
> ```
>
> Với phân số, 62 ký tự thành 171 bit, khoảng 2,76 bit mỗi ký tự, trong khi file UTF-8 dài 66 byte, tức 528 bit. Với số thực 64 bit, tới ký tự thứ 22 độ rộng khoảng đã nhỏ hơn khoảng cách giữa hai số thực liền nhau mà máy biểu diễn được quanh 0,567, nên cận dưới và cận trên trùng nhau và mọi ký tự sau đó mất hẳn. Bộ mã số học dùng thật không giữ cả phân số dài như vậy mà xuất dần từng bit khi các bit đầu của hai cận đã trùng nhau; phần đó nằm ngoài giáo trình.

## Khối 4 × 4 qua DCT

### Bài 7.7: nén một khối 4 × 4

**Đề sách hỏi gì.** Cho một khối $X$ cỡ 4 × 4 (tr.230). Biến đổi DCT khối đó, lượng tử với bước $QP = 2$, quét zig-zag thành dãy một chiều, tính phân bố xác suất của các giá trị sau lượng tử, rồi mã dãy zig-zag bằng mã Huffman theo phân bố đó.

> [!book] Đối chiếu giáo trình
> Bước a bảo dùng "ma trận chuyển đổi DCT trong biểu thức (7.19)", nhưng (7.19) ở tr.225 là khối ảnh của ví dụ 1, không phải ma trận DCT. Ma trận 4 × 4 nằm ở (A.55), Phụ lục A.2, tr.247, và hàng 2, hàng 4 của nó in ngược dấu; bài [Đọc thêm: biến đổi cosin rời rạc](/#/lesson/xla-51) chỉ rõ từng chỗ. Hãy tự tính ma trận theo (A.52) với $n = 4$ và kiểm tra $A A^T = I$. Đề cũng không nói có trừ 128 trước DCT hay không; với khối giá trị nhỏ như thế này, lời giải dưới đây không trừ. Nếu trừ, chỉ hệ số DC thay đổi. Hỏi giảng viên nếu chưa rõ.

**Bài tương tự.** Làm đủ năm bước với khối có một cạnh dọc sau, bước lượng tử $QP = 2$:

```matrix
[X | shade=10]
3 3 9 9
3 3 9 9
3 4 9 10
4 4 10 10
caption: Hai cột tối bên trái, hai cột sáng bên phải.
```

> [!hint] Gợi ý
> Theo (A.52) với $n = 4$: hàng đầu của $A$ là $1/2$; các hàng sau là $\sqrt{1/2}\cos\big((2j+1)i\pi/8\big)$, cho các giá trị $\pm 0{,}6533$, $\pm 0{,}5$ và $\pm 0{,}2706$. Hệ số DC bằng tổng 16 điểm chia 4. Thứ tự quét zig-zag của khối 4 × 4:
>
> ```matrix
> [Thứ tự quét]
> 0 1 5 6
> 2 4 7 12
> 3 8 11 13
> 9 10 14 15
> caption: Ô ghi 0 được đọc đầu tiên, ô ghi 15 cuối cùng.
> ```

> [!solution] Lời giải
> **a, b.** $F = A X A^T$ rồi chia 2 và làm tròn ra xa 0:
>
> ```snippet
> bt77a
> ```
>
> ```output
> ma trận A (4 x 4):
>     0.5000  0.5000  0.5000  0.5000
>     0.6533  0.2706 -0.2706 -0.6533
>     0.5000 -0.5000 -0.5000  0.5000
>     0.2706 -0.6533  0.6533 -0.2706
> A A^T = I: True
> F = A X A^T:
>     25.500 -11.278   0.000   4.130
>     -1.577   0.104   0.000   0.250
>      0.500   0.191   0.000   0.462
>      0.112  -0.250   0.000  -0.604
> sau lượng tử QP = 2:
>     13  -6   0   2
>     -1   0   0   0
>      0   0   0   0
>      0   0   0   0
> ```
>
> Kiểm tay: tổng 16 điểm là 102, nên $F(0,0) = 102/4 = 25{,}5$. Cột thứ ba của $F$ bằng 0 vì mỗi hàng của $X$ nhân với hàng $0{,}5;\ -0{,}5;\ -0{,}5;\ 0{,}5$ của $A$ đều cho 0, chẳng hạn $(3 - 3 - 9 + 9)/2 = 0$ và $(3 - 4 - 9 + 10)/2 = 0$. Năng lượng dồn vào hàng đầu, ứng với thay đổi theo chiều ngang, đúng với một cạnh dọc. Khi lượng tử, $-11{,}278/2 = -5{,}64$ thành $-6$; $-1{,}577/2 = -0{,}79$ thành $-1$; $0{,}5/2 = 0{,}25$ thành 0.
>
> **c, d, e.** Quét zig-zag, đếm, lập mã Huffman:
>
> ```snippet
> bt77c
> ```
>
> ```output
> zig-zag: [13, -6, -1, 0, 0, 0, 2, 0]
>          [0, 0, 0, 0, 0, 0, 0, 0]
> giá trị  lần   P      mã
>      0    12  0.7500  0
>     -6     1  0.0625  111
>     -1     1  0.0625  100
>      2     1  0.0625  101
>     13     1  0.0625  110
> 24 bit: 110111100000101000000000
> entropy 1.3113 bit/ký hiệu
> mã 3 bit cố định: 48 bit
> ```
>
> Dãy zig-zag chỉ là đổi chỗ 16 giá trị nên có cùng phân bố với khối sau bước b. Số 0 chiếm 3/4 nên nhận mã 1 bit; bốn giá trị còn lại mỗi giá trị 3 bit. Tổng $12 \times 1 + 4 \times 3 = 24$ bit, gần với giới hạn $16 \times 1{,}3113 \approx 21$ bit và bằng một nửa mã 3 bit cố định. Nhớ rằng bên giải mã còn cần bảng mã; JPEG tránh chuyện đó bằng các bảng Huffman chuẩn dùng chung.

## Dự đoán rồi nén theo JPEG

### Bài 7.8 và 7.9: thêm mã dự đoán trước JPEG

**Đề sách hỏi gì.** Bài 7.8: áp một phương pháp mã dự đoán theo (7.11), (7.12), (7.13) cho khối ảnh "(7.25)", nén khối kết quả qua các bước của JPEG, rồi so với ví dụ 1. Bài 7.9: làm lại với khối "(7.30)" và so với ví dụ 2 (tr.231). Ví dụ 1 là khối ít chi tiết, ví dụ 2 là khối nhiều chi tiết của mục 7.3.2.

> [!book] Đối chiếu giáo trình
> Bài 7.8 dẫn khối "(7.25)" và bài 7.9 dẫn khối "(7.30)", nhưng chương 7 chỉ đánh số tới (7.26), và (7.25) ở tr.228 thuộc ví dụ 2. Khối đầu vào của ví dụ 1 là (7.19), của ví dụ 2 là (7.24); hai số đề dẫn cùng lệch 6 so với hai số này. Vì đề bảo so với ví dụ 1 và ví dụ 2, nhiều khả năng ý đề là hai khối (7.19) và (7.24). Hỏi giảng viên để chắc chắn.

**Bài tương tự.** Dùng hai khối của ảnh camera trong bài [Đánh giá chất lượng nén JPEG](/#/lesson/xla-47): khối ít chi tiết ở hàng 80, cột 144 và khối nhiều chi tiết ở hàng 80, cột 120.

- **Dự đoán**: (7.13) với bậc 1 và hệ số 1, tức đoán mỗi điểm bằng điểm ngay bên trái. Cột đầu đoán bằng điểm phía trên, điểm đầu tiên đoán bằng 128. Sai số dự đoán $e$ tính theo (7.11).
- **Nén**: khối $e$ qua DCT, lượng tử với bảng (7.15), quét zig-zag và mã Huffman như ví dụ 1. Không trừ 128 vì $e$ đã nằm quanh 0.
- **Giải nén**: lấy lại $\tilde{e}$ bằng DCT ngược, rồi cộng dồn theo (7.12).

Đếm số bit, số hệ số khác 0 và SAD, rồi so với nén JPEG thẳng như ví dụ 1 và 2.

Đề không nói rõ khối kết quả đi qua những bước nào của JPEG. Ở đây hiểu là đủ cả DCT và lượng tử; nếu giảng viên hiểu khác, hãy theo giảng viên.

> [!hint] Gợi ý
> Bên giải mã chỉ có $\tilde{e}$, đã lệch khỏi $e$ vì lượng tử. Theo (7.12), điểm thứ $n$ của một hàng bằng tổng các $\tilde{e}$ từ đầu hàng tới nó. Vậy sai số của điểm đó là tổng của bao nhiêu sai số nhỏ?

> [!solution] Lời giải
> ```snippet
> bt78
> ```
>
> ```output
> khối ít chi tiết:
>             bit  hệ số   SAD  max
>   thẳng      32      5   122    9
>   dự đoán    41     10   781   31
> khối nhiều chi tiết:
>             bit  hệ số   SAD  max
>   thẳng     150     29   692   36
>   dự đoán   147     33   953   53
> ```
>
> Cột "hệ số" đếm hệ số khác 0 sau lượng tử, cột "max" là sai số lớn nhất ở một điểm. Thêm bước dự đoán không làm khối nào lợi hơn. Khối ít chi tiết tốn thêm 9 bit và SAD tăng hơn 6 lần. Khối nhiều chi tiết bớt được 3 bit nhưng SAD tăng 261.
>
> ```output
> sai số dự đoán e, khối ít chi tiết:
>     43   1   1   0   1   0   0   0
>     10  -7   1   0   0   0  -1   1
>     -1  -9   1  -1   1  -1   1   0
>     -8  -2   0   0  -1   0   1   0
>     -4   0   0   1   0   0  -1   0
>     -3   1   0  -1   1   1   0   1
>      2   0  -2  -1  -2   1   0  -1
>      6   0   1   1  -8  -2   1  -1
> sai số sau giải nén, dự đoán + JPEG:
>    -16   0   5   6   7   9   9   5
>    -13   1  -1  -3  -2   0   1  -3
>    -14  -9 -16 -19 -21 -18 -19 -22
>    -13 -17 -22 -25 -24 -24 -27 -30
>    -12 -13 -12 -12 -13 -14 -16 -19
>     -7  -5   0   3   0  -5  -8  -9
>     -8  -6   0   0  -4 -11 -13  -7
>    -17 -17 -18 -24 -25 -30 -31 -21
> ```
>
> Hai lý do:
>
> 1. **Khối $e$ không còn trơn.** Khối gốc đổi sáng dần nên DCT dồn gần hết vào vài hệ số đầu. Khối $e$ gồm số 43 ở góc, cột đầu lớn và các số nhỏ lộn xộn, nên năng lượng rải ra nhiều hệ số hơn: 10 hệ số khác 0 thay vì 5. DCT và mã dự đoán cùng khai thác một thứ, là các điểm cạnh nhau giống nhau; làm cả hai không lợi gì thêm.
> 2. **Sai số bị cộng dồn.** Mỗi $\tilde{e}$ lệch một chút; theo (7.12), sai số của một điểm là tổng các độ lệch từ đầu hàng tới nó, cộng thêm sai số của điểm đầu hàng. Hàng thứ tư đi từ $-13$ tới $-30$. Nén thẳng thì sai số không vượt quá 9.
>
> ```figure
> cols: 2
> /images/xla/fig/c7-bt-direct.png | JPEG thẳng | pixelated
> /images/xla/fig/c7-bt-pred.png | Dự đoán rồi JPEG | pixelated
> /images/xla/fig/c7-bt-direct-err.png | Sai số khi nén thẳng | pixelated
> /images/xla/fig/c7-bt-pred-err.png | Sai số khi dự đoán trước | pixelated
> caption: Khối ít chi tiết sau giải nén. Hai ảnh sai số cùng độ lợi 3, xám là 0. Khi dự đoán trước, sai số chạy thành từng dải ngang và tối dần về bên phải.
> ```
>
> Bộ mã dự đoán trong bài [Mã loạt dài và mã dự đoán](/#/lesson/xla-13) tránh được chuyện cộng dồn vì nó đoán từ các điểm đã khôi phục, giống hệt bên giải mã. Ở đây không làm vậy được: DCT cần cả khối $e$ trước khi lượng tử. JPEG chỉ dùng dự đoán cho hệ số DC, và lấy hiệu giữa các DC **đã lượng tử**, mã không mất thông tin, nên không có gì để cộng dồn.

## Chương trình nén ảnh màu

### Bài 7.10: JPEG cho ảnh RGB

**Đề sách hỏi gì.** Viết chương trình nén và giải nén ảnh màu RGB theo JPEG: đổi sang mô hình YUV, chia cả ba kênh thành các khối 8 × 8, rồi nén mỗi khối như hai ví dụ 1 và 2 (tr.231).

**Bài tương tự.** Chạy chương trình trên ảnh phi hành gia 320 × 320. So số byte và sai số với file JPEG mà thư viện Pillow ghi ra ở quality 50, cũng giữ đủ ba kênh 8 × 8 mà không lấy mẫu thưa kênh màu.

> [!hint] Gợi ý
> Đề ghi YUV; ở đây dùng YCbCr theo (5.17), như bài [YCbCr và chuyển đổi giữa các mô hình](/#/lesson/xla-10), và cộng 128 vào $C_b$, $C_r$ để cả ba kênh cùng nằm trong 0 đến 255, nhờ đó bước trừ 128 trước DCT dùng chung được. Kênh màu dùng bảng lượng tử và bảng Huffman riêng: đọc chúng từ một file JPEG, như bài Đánh giá chất lượng nén JPEG đã đọc bảng Huffman.

> [!solution] Lời giải
> Hàm `channel` nén một kênh: từng khối qua DCT, lượng tử, zig-zag, mã Huffman, và đếm số bit. Bảng lượng tử kênh màu đọc từ file Pillow ghi ra; bảng của kênh sáng trong cùng file trùng với (7.15).
>
> ```snippet
> bt710
> ```
>
> ```output
> bảng 0 của file trùng (7.15): True
> bảng lượng tử kênh màu, 4 hàng đầu:
>     17  18  24  47  99  99  99  99
>     18  21  26  66  99  99  99  99
>     24  26  56  99  99  99  99  99
>     47  66  99  99  99  99  99  99
> bit: Y 94371, Cb 18012, Cr 17384
> tổng 16221 byte, ảnh gốc 307200 byte
> Pillow: dữ liệu ảnh 16298 byte
> RMSE tự làm 6.50, Pillow 6.51
> ```
>
> Bảng kênh màu thô hơn hẳn bảng (7.15): từ hàng thứ năm trở đi toàn là 99. Hai kênh màu chỉ chiếm khoảng 27% số bit dù giữ đủ độ phân giải. Ảnh nén còn 16221 byte, nhỏ hơn gần 19 lần. Phần dữ liệu ảnh trong file của Pillow dài hơn 77 byte, một phần vì các byte 00 chèn sau byte FF; sai số hai bên gần như bằng nhau.
>
> ```figure
> cols: 3
> /images/xla/fig/c7-bt-color.png | Ảnh gốc
> /images/xla/fig/c7-bt-color-rec.png | Sau giải nén
> /images/xla/fig/c7-bt-color-err.png | Sai số, độ lợi 4
> caption: Phù hiệu trên áo phi hành gia, phóng to 3 lần. Sai số dồn quanh viền phù hiệu và nét chữ, nơi màu đổi gắt.
> ```

## Câu hỏi vấn đáp

**Câu 1.** Entropy của ảnh ngôi nhà là khoảng 2 bit mỗi điểm. Có cách nào ghi ảnh đó không mất thông tin mà tốn ít hơn không?

> [!solution] Lời giải
> Có. (7.7) chỉ nhìn vào tần suất các mức xám, tức coi mỗi điểm như được chọn độc lập. Ảnh thật có cấu trúc: hàng thứ tư toàn số 0, các điểm cạnh nhau thường bằng nhau. Mã loạt dài hoặc mã dự đoán khai thác điều đó và có thể xuống dưới con số 2 bit. Entropy (7.7) là giới hạn cho cách mã từng điểm riêng rẽ.

**Câu 2.** Trong năm bước a đến e của bài 7.7, bước nào làm mất thông tin?

> [!solution] Lời giải
> Chỉ bước b. DCT đảo ngược được vì $A A^T = I$; quét zig-zag chỉ đổi chỗ; mã Huffman không mất thông tin. Lượng tử làm tròn $F/QP$ nên không lấy lại được giá trị cũ, ví dụ $-11{,}278$ thành $-6$, giải lượng tử ra $-12$.

**Câu 3.** Ảnh nhị phân chỉ có hai mức. Mã Huffman từng điểm có giúp gì không?

> [!solution] Lời giải
> Không. Với hai ký hiệu, mã Huffman luôn là 0 và 1, tức 1 bit mỗi điểm, đúng bằng ghi thẳng. Muốn nén phải gom nhiều điểm lại, như mã loạt dài trong bài Mã loạt dài và mã dự đoán, hoặc dùng mã số học, vốn cho phép dưới 1 bit mỗi điểm.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: bài tập chương 7, tr.230-231; Bảng 7.1 tr.207; công thức (7.7), (7.11)-(7.13), (7.15), (7.19), (7.24), (A.52), (A.55).
> - Ảnh camera: Lav Varshney, CC0; ảnh phi hành gia: NASA, public domain (xem `public/images/xla/samples/LICENSES.md`). Ảnh ngôi nhà và khối 4 × 4 do chúng tôi tạo.
