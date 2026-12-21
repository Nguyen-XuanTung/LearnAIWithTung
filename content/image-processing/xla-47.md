---
id: xla-47
title: Đánh giá chất lượng nén JPEG
format: lecture
---

Bài [Chuẩn nén JPEG](/#/lesson/xla-14) dùng cùng một bảng lượng tử cho mọi khối. Giáo trình đặt câu hỏi tiếp theo (tr.224): với cùng bước lượng tử, mỗi khối mất bao nhiêu thông tin và tốn bao nhiêu bit? Câu trả lời phụ thuộc vào cách các hệ số DCT phân bố: khối có nhiều hệ số lớn ở tần số cao thì mất nhiều. Giáo trình kiểm chứng bằng hai khối của cùng một ảnh chân dung, một khối gần đồng nhất và một khối nhiều chi tiết (tr.224-229). Bài này làm lại đúng các bước đó trên hai khối của ảnh camera, rồi mở rộng ra cả 1024 khối của ảnh.

## Bảng mã đầy đủ

Để đếm số bit, cần bảng Huffman cho mọi cặp (run, size). Giáo trình chỉ in một phần Bảng 7.3. Bảng đủ nằm ngay trong mọi file JPEG: các đoạn đánh dấu `FF C4` (DHT, *define Huffman table*) ghi số mã của từng độ dài và danh sách ký hiệu, từ đó dựng lại được các mã. Đọc từ một file do Pillow ghi ra rồi đối chiếu với các dòng sách có in:

```output
bảng DC: 12 mã, bảng AC: 162 mã
khớp Bảng 7.2: 9/9 dòng
khớp Bảng 7.3: 20/20 dòng
```

Mọi dòng sách in đều khớp, nên phần còn lại của bảng cũng là bảng mặc định của JPEG mà giáo trình nhắc tới.

```snippet
tables
```

## Hai khối của ảnh camera

Hai khối cùng nằm ở hàng 80, cột 144 và cột 120: một khối trên thân máy ảnh, độ sáng đổi dần; một khối ở chỗ mắt người quay phim áp vào kính ngắm, đầy mép sáng tối.

```figure
/images/xla/fig/c7-ev-where.png | Khung lam: khối ít chi tiết. Khung cam: khối nhiều chi tiết.
caption: Vùng mặt và máy ảnh của ảnh camera, phóng to 4 lần.
```

### Khối ít chi tiết

Làm như Ví dụ 7.1 (tr.224-227): DCT theo (A.50), lượng tử với bảng (7.15) và $Q_s = 1$, giải lượng tử theo (7.18), DCT ngược theo (A.51), rồi đo sai số bằng SAD (7.8) và đếm số bit.

```output
khối ít chi tiết, hàng 80, cột 144:
  độ lệch chuẩn 4.09
  F^ sau lượng tử:
   21   1   0   0   0   0   0   0
    2   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
   -1  -1   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
  f~ sau giải nén:
  171 171 171 172 172 173 173 174
  177 176 176 175 173 172 172 171
  181 180 178 176 174 171 170 169
  176 176 175 173 171 170 169 168
  167 167 168 168 168 168 168 168
  163 163 164 165 166 166 167 167
  167 167 167 166 166 165 165 165
  173 172 171 169 167 165 163 163
  5 hệ số khác 0, SAD = 122
  32 bit
  DC: 21 rồi các bộ AC:
    (0, 1, '1')
    (0, 2, '10')
    (6, 1, '0')
    (1, 1, '0')
    EOB
  chuỗi bit:
    11010101001011011110110110001010
```

Chỉ còn 5 hệ số khác 0. Khối này là khối đầu tiên được mã nên DC được mã thẳng, như trong ví dụ của sách: 21 có size 5, mã size là `110`, bit phụ `10101`. Bốn cặp AC đều có trong phần Bảng 7.3 mà sách in, nên có thể tra tay để kiểm lại cả 32 bit. SAD bằng 122, tức trung bình mỗi điểm lệch khoảng 1,9 mức xám.

```figure
cols: 3
/images/xla/fig/c7-ev-s.png | Khối gốc | pixelated
/images/xla/fig/c7-ev-s-rec.png | Sau giải nén | pixelated
/images/xla/fig/c7-ev-s-err.png | Sai số, độ lợi 3 | pixelated
caption: Khối ít chi tiết. Ảnh sai số có xám là 0; sai số nhỏ và trải đều, không bám vào chi tiết nào.
```

```snippet
smooth
```

### Khối nhiều chi tiết

Làm như Ví dụ 7.2 (tr.227-229):

```output
khối nhiều chi tiết, hàng 80, cột 120:
  độ lệch chuẩn 45.79
  F^ sau lượng tử:
   22 -17   0   2   3  -1   0  -1
    8   9  -2  -3  -2  -1   1   0
    6  -3  -2   3   1   0   0   0
   -9  -5   1  -1   0   0   0   0
    2   3   0  -1   0   0   0   0
    2   0  -1   1   0   0   0   0
   -1   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
  f~ sau giải nén:
  152 172 177 195 219 230 154 220
  166 184 176 180 195 219 170 241
  176 189 171 184 202 222 160 189
  175 203 192 203 189 196 161 191
  105 143 136 148 106 119 158 231
   71  63  38 114 129 154 183 215
  144  89  47 177 231 241 230 209
  188 136  93 208 216 197 212 222
  29 hệ số khác 0, SAD = 692
  150 bit
so với khối ít chi tiết: 4.7 lần số bit,
  5.7 lần SAD
```

```figure
cols: 3
/images/xla/fig/c7-ev-d.png | Khối gốc | pixelated
/images/xla/fig/c7-ev-d-rec.png | Sau giải nén | pixelated
/images/xla/fig/c7-ev-d-err.png | Sai số, độ lợi 3 | pixelated
caption: Khối nhiều chi tiết, cùng độ lợi với ảnh sai số của khối ít chi tiết. Sai số lớn hơn hẳn, nhất là ở các điểm sáng tối đổi gắt.
```

Còn 29 hệ số khác 0, rải tới cả vùng tần số khá cao. Khối này tốn 150 bit, gấp 4,7 lần khối ít chi tiết, mà vẫn mất nhiều hơn: SAD 692, gấp 5,7 lần, tức mỗi điểm lệch trung bình gần 11 mức xám. Đúng kết luận của giáo trình (tr.229): khối có nội dung phức tạp **vừa cần nhiều bit hơn vừa mất nhiều thông tin hơn**. Hiệu quả nén không chỉ phụ thuộc bảng lượng tử mà còn phụ thuộc chính nội dung ảnh.

```snippet
detailed
```

> [!book] Đối chiếu giáo trình
> Hai ví dụ ở tr.224-229 có vài chỗ nên đọc cẩn thận. Đoạn dẫn gọi chúng là "Ví dụ 7.2 và Ví dụ 7.3" nhưng hai ví dụ được đánh số 7.1 và 7.2, trùng số với ví dụ mã Huffman ở tr.211; khi tra size và cặp (run, size), lời giải ghi "Bảng 7.1" và "Bảng 7.2", đúng ra là Bảng 7.2 và Bảng 7.3.
>
> Ở ví dụ khối ít chi tiết, hệ số AC khác 0 cuối cùng là $+1$, nên bộ cuối phải là $(2, 1)$ với bit phụ `1`, không phải $(2, -1)$; tính lại SAD từ chính hai ma trận (7.19) và (7.23) của sách được 176, không phải $E_1 = 178$. Số bit $R_1 = 44$ thì đúng.
>
> Ở ví dụ khối nhiều chi tiết, tính lại từ khối (7.24) thì được đúng khối đã lượng tử và khối giải nén mà sách in, nhưng SAD là 876, không phải $E_2 = 867$. Danh sách cặp (run, coef) ghi $(0, -3)$ ở chỗ phải là $(0, -1), (1, -3)$, rồi dừng lại trong khi còn 7 cặp nữa trước EOB. Mã đủ các cặp bằng bảng Huffman chuẩn thì khối cần 146 bit, không phải $R_2 = 104$. Kết luận của sách không đổi, thậm chí rõ hơn. Khi làm bài kiểu này, nên quét zig-zag cẩn thận tới hệ số khác 0 cuối cùng.

## Cả ảnh: 1024 khối

Hai khối chỉ là hai ví dụ. Làm cùng các bước cho cả 1024 khối của ảnh camera, xếp theo độ lệch chuẩn của khối, một cách đo mức chi tiết:

```output
độ lệch     số   bit trung   SAD trung
chuẩn      khối       bình        bình
0-5         432       18.1        66.7
5-15        346       52.8       282.7
15-30        80       82.9       347.9
từ 30       166      117.8       473.0
```

```figure
cols: 2
/images/xla/fig/c7-ev-bits.png | Số bit theo độ lệch chuẩn
/images/xla/fig/c7-ev-sad.png | SAD theo độ lệch chuẩn
caption: Mỗi chấm là một khối 8 × 8 của ảnh camera, lượng tử với bảng (7.15), Qs = 1. Khối càng nhiều chi tiết càng tốn bit và càng mất nhiều.
```

Gần một nửa số khối (432 trên 1024) gần như phẳng: bầu trời, áo khoác. Chúng chỉ tốn khoảng 18 bit mỗi khối và mất rất ít. Các khối nhiều chi tiết tốn gấp khoảng 6,5 lần số bit mà vẫn mất gấp 7 lần. Cùng một bảng lượng tử, phần lớn bit và phần lớn sai số dồn vào vùng nhiều chi tiết, như bãi cỏ, chân máy, mép áo.

```snippet
all
```

## Đổi Qs: số bit và sai số

Chạy cả ảnh với năm mức $Q_s$, đếm số bit mỗi điểm ảnh bằng bảng Huffman chuẩn. Hiệu DC tính với khối ngay trước theo thứ tự quét mành, như JPEG làm.

```output
  Qs   bit/điểm   RMSE
 0.5      1.136   4.23
   1      0.736   5.68
   2      0.471   7.35
   4      0.295   9.43
   8      0.192  12.43
```

```figure
/images/xla/fig/c7-ev-rd.png | Sai số RMSE theo số bit mỗi điểm ảnh
caption: Mỗi lần tăng gấp đôi Qs, số bit giảm khoảng một phần ba, còn RMSE tăng thêm 1,5 tới 3 mức. Càng về phía ít bit, đường càng dốc: bớt thêm một chút bit phải trả bằng nhiều sai số hơn.
```

Đường cong này cho cách so sánh công bằng giữa hai cách nén: cách nào cho RMSE thấp hơn ở cùng số bit thì tốt hơn. Chỉ so sai số mà không nói số bit, hay chỉ so kích thước file mà không nói sai số, đều chưa đủ. Bài [Độ đo thông tin và chất lượng ảnh](/#/lesson/xla-44) đã nêu các độ đo khách quan SAD, RMSE, PSNR và cách đánh giá chủ quan bằng người xem.

```snippet
sweep
```

## So với file JPEG thật

Ghép chuỗi bit của cả 1024 khối với $Q_s = 1$ rồi so với file mà Pillow ghi ra ở quality 50, tức cùng bảng (7.15):

```output
tự mã, Qs = 1: 48258 bit = 6033 byte
  chèn 00 sau 22 byte FF: 6055 byte
file JPEG quality 50: 6393 byte,
  phần dữ liệu ảnh 6063 byte
```

Trong file JPEG, một byte `FF` nằm giữa dữ liệu ảnh luôn được chèn thêm một byte `00` phía sau, để không bị nhầm với dấu đánh dấu đoạn. Tính cả bước đó, chuỗi tự mã dài 6055 byte, chỉ kém phần dữ liệu ảnh của file thật 8 byte. Phần chênh nhỏ này có thể do thư viện tính DCT bằng phép tính số nguyên chứ không đúng từng chữ số như (A.50), nên vài hệ số làm tròn khác đi. Khoảng 330 byte còn lại của file là phần đầu: bảng lượng tử, bảng Huffman và các dấu đánh dấu.

```snippet
pillow
```

## Tự kiểm tra

**Câu 1.** Khối gốc và khối giải nén 2 × 2 dưới đây. Tính SAD theo (7.8) và RMSE theo (7.9).

```matrix
[Gốc f | shade=255]
100 102
98 101
op: và
[Giải nén f~ | shade=255]
101 101
99 99
caption: Hai khối 2 × 2 cùng vị trí.
```

> [!hint] Gợi ý
> Lấy hiệu từng ô: $-1$, $1$, $-1$, $2$. SAD cộng trị tuyệt đối; RMSE lấy căn của trung bình bình phương.

> [!solution] Lời giải
> SAD $= 1 + 1 + 1 + 2 = 5$. RMSE $= \sqrt{(1 + 1 + 1 + 4)/4} = \sqrt{1{,}75} \approx 1{,}32$.
>
> ```output
> câu 1: SAD = 5, RMSE = 1.32
> ```

**Câu 2.** Một khối được mã đầu tiên trong ảnh, sau lượng tử chỉ có $\hat{F}(0, 0) = 3$ và $\hat{F}(0, 1) = 1$. Viết chuỗi bit của khối bằng Bảng 7.2 và Bảng 7.3.

> [!hint] Gợi ý
> DC 3 có size 2. Hệ số 1 đứng ngay sau DC theo thứ tự zig-zag, không có số 0 nào đứng trước. Đừng quên EOB.

> [!solution] Lời giải
> DC: size 2 là `011`, bit phụ `11`. AC: cặp $(0, 1)$ là `00`, bit phụ `1`. EOB là `1010`. Tổng cộng 12 bit.
>
> ```output
> câu 2: 011110011010 (12 bit)
> ```

```snippet
check
```

**Câu 3** (hỏi miệng). Cùng bảng lượng tử, vì sao khối nhiều chi tiết vừa tốn nhiều bit hơn vừa mất nhiều hơn?

> [!solution] Lời giải
> Khối nhiều chi tiết có nhiều hệ số DCT lớn, kể cả ở tần số cao. Sau lượng tử, nhiều hệ số vẫn khác 0, nên có nhiều cặp (run, size) phải mã: tốn bit. Đồng thời mỗi hệ số lớn bị làm tròn với bước thô ở tần số cao, sai số làm tròn cộng lại nhiều hơn. Khối phẳng gần như chỉ có hệ số DC, nên vừa ít bit vừa ít sai.

**Câu 4** (hỏi miệng). Hai file JPEG có cùng kích thước. Có thể kết luận chúng có chất lượng như nhau không?

> [!solution] Lời giải
> Không. Cùng số bit, ảnh nhiều chi tiết sẽ mất nhiều hơn ảnh phẳng, như bảng theo độ lệch chuẩn ở trên. Muốn so hai cách nén, phải so trên cùng một ảnh, đo cả số bit lẫn sai số.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 7.3.2, tr.224-229; Bảng 7.2, 7.3; độ đo (7.8), (7.9) ở tr.209.
> - Thư viện Pillow, ghi file JPEG bằng libjpeg-turbo; bảng Huffman đọc từ chính file đó.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
