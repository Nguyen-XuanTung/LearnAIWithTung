---
id: xla-14
title: Chuẩn nén JPEG
format: lecture
---

Bài [Mã loạt dài và mã dự đoán](/#/lesson/xla-13) dừng ở khoảng 4,5 bit mỗi điểm trên ảnh camera: nén không mất thông tin khó xuống thấp hơn nhiều. Muốn nén mạnh hơn, phải chấp nhận **bỏ bớt thông tin**, nhưng bỏ đúng chỗ mắt ít để ý. Đó là việc của JPEG (*Joint Photographic Experts Group*), chuẩn nén ảnh tĩnh mang mã ISO 10918 (tr.218). JPEG bỏ dư thừa thị giác và dư thừa mã. Theo giáo trình, nó nén được tới khoảng 20:1 mà mắt khó phân biệt ảnh nén với ảnh gốc, nhưng với ảnh vẽ bằng máy tính thì chất lượng giảm rõ (tr.218). Cuối bài sẽ kiểm cả hai nhận định đó.

## Sơ đồ nén

```pipeline
Đổi hệ màu | RGB sang YUV, kênh màu lấy mẫu thưa
Chia khối 8 × 8 | mỗi kênh một lưới khối
DCT | khối điểm ảnh thành khối hệ số
*Lượng tử hóa | chia cho bảng Q rồi làm tròn
Quét zig-zag | 64 hệ số thành một dãy
DC và AC | DC mã hiệu, AC mã loạt dài
Mã Huffman | ra chuỗi bit
caption: Các bước nén JPEG, theo Hình 7.9 (tr.219). Bước tô đậm là nơi mất thông tin nhiều nhất.
```

Giải nén đi ngược lại các bước trên. Thông tin mất chủ yếu ở hai chỗ: lấy mẫu thưa kênh màu và lượng tử hóa.

> [!book] Đối chiếu giáo trình
> Giáo trình viết nhóm JPEG giới thiệu chuẩn năm 1987 (tr.218). Theo bài viết về lịch sử chuẩn JPEG của István Sebestyén trên ITU Journal (2020), nhóm được lập năm 1986, khuyến nghị ITU-T T.81 được thông qua ngày 18/9/1992 và bản ISO/IEC 10918-1 mang năm 1993. Nếu đề hỏi năm ra đời, nên nói rõ mình theo nguồn nào.

## Đổi hệ màu

Ảnh màu được đổi sang YUV hoặc YIQ để tách độ sáng $Y$ khỏi hai kênh màu. Mắt nhạy với thay đổi độ sáng hơn nhiều so với thay đổi màu, nên hai kênh màu được lấy mẫu thưa đi, còn $Y$ giữ nguyên (tr.218). Bài [YCbCr và chuyển đổi giữa các mô hình](/#/lesson/xla-10) đã đo: chỉ giữ một giá trị màu cho mỗi khối 2 × 2 điểm thì ảnh còn một nửa số giá trị mà sai số chỉ khoảng 3 mức xám. Từ đây trở đi, bài chỉ làm trên một kênh: ảnh xám camera, coi như kênh $Y$.

## Khối 8 × 8 và DCT

Mỗi kênh được chia thành các khối 8 × 8 (tr.218). Như ví dụ của giáo trình ở tr.224-229, mỗi khối trừ đi 128 để giá trị nằm quanh 0, rồi biến đổi cosin rời rạc (DCT, *discrete cosine transform*) theo (A.50):

$$
F = A\,f\,A^T
$$

Biến đổi ngược theo (A.51):

$$
f = A^T F A
$$

$A$ là ma trận 8 × 8 tính theo (A.52), in sẵn ở (7.14), tr.220:

```output
4 cột đầu của A, làm tròn 3 chữ số:
   0.354  0.354  0.354  0.354
   0.490  0.416  0.278  0.098
   0.462  0.191 -0.191 -0.462
   0.416 -0.098 -0.490 -0.278
   0.354 -0.354 -0.354  0.354
   0.278 -0.490  0.098  0.416
   0.191 -0.462  0.462 -0.191
   0.098 -0.278  0.416 -0.490
A[i, 7-j] = (-1)^i A[i, j]: True
A A^T = I: True
```

Bốn cột sau là bốn cột đầu đọc ngược lại, đổi dấu ở các hàng lẻ. Hàng $i$ của $A$ là một hàm cosin lấy mẫu tại 8 điểm, hàng sau dao động nhanh hơn hàng trước. Vì $A A^T = I$, phép ngược chỉ là nhân với $A^T$: DCT không làm mất gì. Phụ lục A.2 của giáo trình (tr.246-247) trình bày DCT kỹ hơn; bài [Đọc thêm: biến đổi cosin rời rạc](/#/lesson/xla-51) đi qua phần đó trên khối 4 × 4.

```snippet
matrix
```

Một cách nhìn khác: khối $f$ bằng tổng của 64 mẫu cơ sở, mỗi mẫu nhân với một hệ số $F(u, v)$. Hệ số $F(0, 0)$, gọi là **hệ số DC**, đi với mẫu phẳng; 63 hệ số còn lại, các **hệ số AC**, đi với các mẫu dao động (tr.220).

```figure
/images/xla/fig/c7-jp-basis.png | 64 mẫu cơ sở của DCT 8 × 8 | pixelated
caption: Hàng u, cột v của lưới là mẫu nhân với F(u, v). Ô đầu tiên là mẫu phẳng của hệ số DC. Đi sang phải là dao động theo chiều ngang nhanh dần, đi xuống là dao động theo chiều dọc nhanh dần. Xám là 0, sáng là dương, tối là âm.
```

Hai khối của ảnh camera, một ở bầu trời, một ở bãi cỏ:

```figure
cols: 3
/images/xla/fig/c7-jp-where.png | Vị trí: khung lam ở bầu trời, khung cam ở bãi cỏ
/images/xla/fig/c7-jp-sky.png | Khối bầu trời | pixelated
/images/xla/fig/c7-jp-grass.png | Khối bãi cỏ | pixelated
caption: Khối bầu trời gần như một màu. Khối bãi cỏ lốm đốm sáng tối.
```

```output
bầu trời, hàng 32, cột 224:
  trung bình 200.59, độ lệch 0.78
  F(0,0) = 580.750
  8 x (trung bình - 128) = 580.750
  1 hệ số có |F| >= 10
bãi cỏ, hàng 232, cột 192:
  trung bình 140.20, độ lệch 36.99
  F(0,0) = 97.625
  8 x (trung bình - 128) = 97.625
  40 hệ số có |F| >= 10
```

Đúng như giáo trình mô tả (tr.220): khối ít chi tiết dồn gần hết vào hệ số DC, các hệ số khác rất nhỏ; khối nhiều chi tiết có các hệ số lớn rải khắp, trông như ngẫu nhiên. Hệ số DC bằng đúng 8 lần trung bình của khối sau khi trừ 128.

```snippet
blocks
```

> [!book] Đối chiếu giáo trình
> Ở tr.220, giáo trình viết hệ số DC "cho biết giá trị trung bình của các hệ số trong khối". Chính xác hơn: với ma trận (7.14), hệ số DC bằng 8 lần trung bình **các điểm ảnh** của khối, như hai dòng ở trên. Mục 7.3.1 (tr.218-221) cũng không nhắc bước trừ 128 trước DCT, trong khi ví dụ ở tr.224-229 có trừ: hệ số DC của khối ví dụ chỉ khớp khi đã trừ 128.

## Lượng tử hóa

Đây là bước làm mất thông tin của JPEG (tr.220-221). Mỗi hệ số được chia cho một **bước lượng tử** rồi làm tròn tới số nguyên gần nhất (7.17):

$$
\hat{F}(u, v) = \operatorname{round}\!\left(\frac{F(u, v)}{Q(u, v)\, Q_s}\right)
$$

- $Q(u, v)$ là bảng bước lượng tử. Bảng (7.15) cho kênh độ sáng có bước từ 10 tới 16 ở góc trên trái và lên tới 121 ở phía góc dưới phải: tần số càng cao bước càng thô, vì mắt càng ít nhạy. Bảng (7.16) cho hai kênh màu còn thô hơn, phần lớn là 99.
- $Q_s$ là hệ số người dùng chọn: $Q_s$ nhỏ thì ảnh đẹp, nén ít; $Q_s$ lớn thì nén mạnh, ảnh xấu đi (tr.221).

Giải nén nhân ngược lại (7.18):

$$
\tilde{F}(u, v) = \hat{F}(u, v)\, Q(u, v)\, Q_s
$$

Phần lẻ bị làm tròn ở (7.17) mất hẳn. Hai khối ở trên với $Q_s = 1$:

```output
bầu trời: 1 hệ số khác 0
   36   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
bãi cỏ: 21 hệ số khác 0
    6   5   8   1  -2   0   0   0
    9   5  -1   1   2   0   0   1
   -8  -8  -3  -4  -1   0   0   0
    1   2   2   2   0   0   0   0
    2   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
```

Khối bầu trời chỉ còn hệ số DC: $580{,}75/16 \approx 36{,}3$, làm tròn thành 36. Khối bãi cỏ còn 21 hệ số khác 0, tụ ở góc trên trái; mọi hệ số tần số cao đều về 0.

```snippet
quant
```

> [!book] Đối chiếu giáo trình
> Công thức (7.18) ở tr.221 in $F(u, v)$ ở vế phải. Lúc giải nén, bộ giải mã chỉ có $\hat{F}(u, v)$ đã lượng tử, nên vế phải đúng ra là $\hat{F}(u, v) \cdot Q(u, v) \cdot Q_s$ như công thức ở trên.

## Quét zig-zag

Sau lượng tử, các số khác 0 tụ ở góc trên trái. Quét zig-zag (Hình 7.10, tr.222) đi theo từng đường chéo từ góc đó ra, xếp 64 hệ số thành một dãy theo tần số tăng dần (tr.219). Các số khác 0 dồn về đầu dãy, đuôi dãy là một dải số 0 dài.

```figure
/images/xla/fig/c7-jp-zigzag.png | Thứ tự quét zig-zag trên khối 8 × 8
caption: Số trong ô là vị trí của hệ số đó trong dãy. Ô 0 là hệ số DC, ô 63 là hệ số tần số cao nhất theo cả hai chiều.
```

Khối bãi cỏ sau khi quét, in tới hệ số khác 0 cuối cùng:

```output
thứ tự: (0,0) (0,1) (1,0) (2,0) (1,1) ...
    6   5   9  -8   5   8   1  -1
   -8   1   2   2  -3   1  -2   0
    2  -4   2   0   0   0   0   0
    2  -1   0   0   0   0   0   0
    0   0   0   0   0   0   0   0
    0   0   1
rồi 21 số 0
số ZRL cần dùng: 1
```

```snippet
zigzag
```

Dòng cuối nhắc tới ZRL, một mã riêng cho 16 số 0 liền nhau; mục "Hệ số AC: cặp (run, size)" giải thích khi nào cần nó.

## Mã entropy

Hệ số DC và các hệ số AC được mã riêng (tr.222).

### Hệ số DC: mã hiệu

DC của hai khối kề nhau thường gần bằng nhau. Vì vậy JPEG không mã thẳng DC mà mã hiệu $d$ giữa DC của khối hiện tại và DC của khối mã trước đó: đây là điều chế mã xung vi sai (DPCM, *differential pulse-code modulation*, tr.219), tức mã dự đoán (7.11) với giá trị đoán là DC của khối trước.

```output
DC, 12 khối ở hàng 32, cột 160 tới 248:
  38 37 37 37 37 37 37 37 36 36 36 36
hiệu với khối trước:
  38 -1 0 0 0 0 0 0 -1 0 0 0
```

```snippet
dc
```

Hiệu $d$ được ghi bằng hai phần theo Bảng 7.2 (tr.222-223):

- **size**: số bit cần để ghi $\lvert d \rvert$. Ví dụ $\lvert d \rvert$ từ 4 tới 7 có size 3. Size được mã bằng mã Huffman của bảng: size 0 là `00`, size 1 là `010`, size 2 là `011`, size 3 là `100`.
- **bit phụ**: đúng size bit, cho biết dấu và giá trị của $d$. Số dương ghi nhị phân bình thường; số âm ghi $\lvert d \rvert$ rồi đảo mọi bit. Ví dụ $6 \to$ `110`; còn $-5$: $5$ là `101`, đảo thành `010`.

### Hệ số AC: cặp (run, size)

63 hệ số AC được ghi thành các cặp mã loạt dài (tr.224). **run** là số số 0 đứng trước một hệ số khác 0; hệ số khác 0 đó, gọi là **coef**, được ghi bằng size và bit phụ như hệ số DC. Run và size liên quan chặt với nhau: sau một loạt 0 dài, coef thường nhỏ. Vì vậy JPEG mã chung cặp (run, size) bằng một số:

$$
\text{codebyte} = 16 \cdot \text{run} + \text{size}
$$

Run giới hạn từ 0 tới 15 và size từ 1 tới 10, nên bảng mã có ít hơn 256 dòng. Có hai cặp đặc biệt (tr.224):

- **EOB** $= (0, 0)$: hết khối, mọi hệ số còn lại đều là 0.
- **ZRL** $= (15, 0)$: 16 số 0 liền nhau, dùng khi run vượt quá 15. Khối bãi cỏ có 16 số 0 liền ở vị trí 26 tới 41, nên cần một ZRL.

Mã Huffman của các codebyte lấy từ bảng mặc định của JPEG, Bảng 7.3 (tr.223). Thường thì bảng mã được đặt ở phần đầu file nén (tr.224), nên bộ giải mã luôn có bảng để tra.

### Tính tay: một khối thành chuỗi bit

Một khối đã lượng tử có các hệ số khác 0 nằm hết ở góc 4 × 4 dưới đây, mọi ô khác bằng 0. DC của khối mã trước đó là 23.

```matrix
[Góc trên trái của khối]
*20 5 0 0
0 1 0 0
-2 0 0 0
-1 0 0 0
caption: Hàng là u, cột là v. Ô tô đậm là hệ số DC.
```

Quét zig-zag được dãy $20$, rồi các hệ số AC $5, 0, -2, 1, 0, 0, 0, 0, -1$ và toàn số 0. Tra Bảng 7.2 cho DC, Bảng 7.3 cho từng cặp:

```output
DC: d = 20 - 23 = -3
  size 2: 011, bit phụ 00
(0,3) bit phụ 101: 100 101
(1,2) bit phụ 01: 11011 01
(0,1) bit phụ 1: 00 1
(4,1) bit phụ 0: 111011 0
EOB: 1010
chuỗi bit:
  01100100101110110100111101101010
32 bit thay cho 64 x 8 = 512 bit
```

Đọc lại từng dòng: $d = -3$ có size 2, $3$ là `11` nên bit phụ là `00`. Hệ số 5 không có số 0 nào đứng trước: cặp $(0, 3)$, bit phụ `101`. Hệ số $-2$ có một số 0 đứng trước: cặp $(1, 2)$, $2$ là `10` đảo thành `01`. Hệ số $-1$ có bốn số 0 đứng trước: cặp $(4, 1)$. Sau đó là EOB.

```snippet
hand
```

## JPEG thật

Thư viện Pillow ghi file JPEG bằng libjpeg-turbo. Tham số `quality` của nó chọn bảng lượng tử; đọc lại file thì thấy bảng đã dùng:

```output
quality 50: hàng đầu bảng độ sáng
  [16, 11, 10, 16, 24, 40, 51, 61]
quality 25: hàng đầu bảng độ sáng
  [32, 22, 20, 32, 48, 80, 102, 122]
quality 75: hàng đầu bảng độ sáng
  [8, 6, 5, 8, 12, 20, 26, 31]
```

Quality 50 dùng đúng hàng đầu của bảng (7.15), quality 25 nhân đôi, quality 75 giảm một nửa. Nghĩa là `quality` đóng vai $Q_s$: quality 50 ứng với $Q_s = 1$, quality 25 ứng với $Q_s = 2$. Nén ảnh camera:

```output
ảnh camera, 65536 điểm, 8 bit:
   q   byte  bit/điểm   RMSE
  90  16106      1.97   2.47
  75   9625      1.17   4.26
  50   6393      0.78   5.68
  25   4205      0.51   7.35
  10   2410      0.29  10.25
tự làm bằng jpeg_block, Qs = 1: RMSE 5.68
tự làm bằng jpeg_block, Qs = 2: RMSE 7.35
```

Hai dòng cuối là các bước tính tay của bài, chạy trên cả ảnh: sai số khớp với file JPEG thật ở quality 50 và 25. Ở quality 75, mỗi điểm chỉ tốn 1,17 bit, ít hơn nhiều so với 4,5 bit của nén không mất thông tin, đổi lại sai trung bình khoảng 4 mức xám.

Với ảnh màu, phần lớn số liệu nằm ở hai kênh màu, mà hai kênh này lại được lấy mẫu thưa và lượng tử thô, nên tỉ lệ nén cao hơn hẳn:

```output
ảnh màu 320 x 320, 307200 byte:
  q 90: 32273 byte, nén 9.5 lần
  q 75: 19934 byte, nén 15.4 lần
  q 50: 13966 byte, nén 22.0 lần
```

Con số 20:1 của giáo trình hợp với ảnh chụp màu ở mức chất lượng vừa phải.

```snippet
pillow
```

## Ảnh vẽ bằng máy tính

Giáo trình lưu ý: với hình ảnh tổng hợp từ máy tính, phần bị bỏ làm giảm chất lượng đáng kể (tr.218). Thử với một hình vẽ toàn nét thẳng và mảng màu đặc:

```output
nén không mất gì (bz2): 667 byte
  giải nén ra đúng hình: True
JPEG q 75: 7488 byte
  sai lớn nhất 39 mức, RMSE 2.06
```

```figure
cols: 2
/images/xla/fig/c7-jp-drawn.png | Hình vẽ gốc
/images/xla/fig/c7-jp-drawnerr.png | Sai số sau JPEG quality 75
caption: Ảnh sai số: xám là 0, độ lợi 3. Sai số bám theo mọi nét vẽ, thành những gợn sóng hai bên nét.
```

Nét vẽ là bước nhảy độ sáng rất gắt, cần rất nhiều hệ số tần số cao; lượng tử thô các hệ số đó để lại gợn sóng hai bên nét. Còn nén không mất thông tin bằng bz2 lại cho tệp nhỏ hơn JPEG hơn 10 lần, vì hình vẽ có các đoạn lặp lại y hệt. PNG cũng nén không mất thông tin bằng cách tìm đoạn lặp lại; ví dụ dùng bz2 chỉ vì số byte của PNG đổi theo bản thư viện nén đi kèm, còn bz2 cho cùng một số trên mọi máy. Với sơ đồ, ảnh chụp màn hình hay chữ, PNG vừa nhỏ hơn vừa đúng từng điểm.

```snippet
drawn
```

## Hiện tượng đứt khối

Các khối được biến đổi, lượng tử và mã độc lập với nhau, nên độ sáng ở hai bên biên khối có thể lệch nhau. Nén càng mạnh, chỗ lệch càng rõ: đó là **hiện tượng đứt khối** (*blocking artifact*), có ở hầu hết các hệ nén theo khối, kể cả nén video (tr.220).

```figure
cols: 3
/images/xla/fig/c7-jp-orig.png | Ảnh gốc | pixelated
/images/xla/fig/c7-jp-qs1.png | Qs = 1 | pixelated
/images/xla/fig/c7-jp-qs8.png | Qs = 8 | pixelated
caption: Vùng đầu người và máy ảnh, phóng to 4 lần. Ở Qs = 8 hiện rõ lưới ô vuông 8 × 8: mỗi ô gần như một mảng đều, lệch hẳn với ô bên cạnh.
```

Có thể đo được: lấy trung bình độ chênh giữa hai điểm kề nhau theo hàng, tách riêng các cặp nằm hai bên biên khối và các cặp nằm trong khối, trên vùng trời phía trên ảnh.

```output
vùng trời, |hiệu| hai điểm kề nhau:
          qua biên  trong khối
ảnh gốc       3.58        3.82
Qs = 1        4.87        3.92
Qs = 8        7.52        2.83
```

Ở ảnh gốc, biên khối chẳng có gì đặc biệt. Ở $Q_s = 8$, độ chênh qua biên tăng gấp đôi, trong khi bên trong khối lại mượt hơn ảnh gốc: mỗi khối bị là phẳng, còn chỗ nối giữa các khối thành bậc thang.

```snippet
blocking
```

## Thử nén một khối

Chọn khối và $Q_s$, xem khối hệ số sau lượng tử và khối giải nén. Nên thử:

- Bầu trời ở mọi $Q_s$: chỉ còn hệ số DC, khối giải nén là một ô đều.
- Bãi cỏ từ $Q_s = 1$ lên $Q_s = 8$: số hệ số khác 0 giảm dần, khối giải nén mất dần các đốm nhỏ.

```sim
dct-block block=grass
```

## Tự kiểm tra

**Câu 1.** Ghi size và bit phụ theo Bảng 7.2 cho các giá trị $6$, $-1$, $-5$, $12$.

> [!hint] Gợi ý
> Size là số bit cần để ghi $\lvert v \rvert$. Số âm thì ghi $\lvert v \rvert$ rồi đảo mọi bit.

> [!solution] Lời giải
> $6$ là `110`, size 3. $-1$: $1$ là `1`, đảo thành `0`. $-5$: `101` đảo thành `010`. $12$ là `1100`, size 4.
>
> ```output
> câu 1: 6 -> (3, '110')
> câu 1: -1 -> (1, '0')
> câu 1: -5 -> (3, '010')
> câu 1: 12 -> (4, '1100')
> ```

**Câu 2.** Một hệ số DC có $F(0, 0) = -77{,}6$, bước lượng tử $Q(0, 0) = 16$, $Q_s = 2$. Tính $\hat{F}(0, 0)$ và giá trị sau giải lượng tử. Mỗi điểm ảnh của khối lệch khoảng bao nhiêu mức xám?

> [!hint] Gợi ý
> Chia cho $16 \cdot 2 = 32$ rồi làm tròn. Nhớ rằng DC bằng 8 lần trung bình khối.

> [!solution] Lời giải
> $-77{,}6/32 = -2{,}425$, làm tròn được $-2$. Giải lượng tử: $-2 \cdot 32 = -64$. Hệ số DC sai $13{,}6$, chia cho 8 thì mỗi điểm ảnh lệch khoảng $1{,}7$ mức xám.
>
> ```output
> câu 2: round(-77.6/32) = -2
>   giải lượng tử: -64
> ```

**Câu 3.** Dãy 63 hệ số AC sau quét zig-zag là $3, 0, 0, -2, 0, 0, 0, 0, 1$ rồi toàn số 0. Ghi các bộ (run, size, bit phụ).

> [!hint] Gợi ý
> Đếm số số 0 đứng ngay trước mỗi hệ số khác 0. Sau hệ số khác 0 cuối cùng chỉ cần một EOB.

> [!solution] Lời giải
> Số 3 không có số 0 đứng trước: size 2, bit `11`. Số $-2$ có hai số 0 đứng trước: size 2, $2$ là `10` đảo thành `01`. Số 1 có bốn số 0 đứng trước. 54 số 0 còn lại gói trong EOB.
>
> ```output
> câu 3:
>   (0, 2, '11')
>   (2, 2, '01')
>   (4, 1, '1')
>   EOB
> ```

**Câu 4.** Cặp (run, size) $= (2, 1)$ có codebyte bao nhiêu, viết theo hệ 16?

> [!solution] Lời giải
> $16 \cdot 2 + 1 = 33$, tức `21` trong hệ 16: chữ số đầu là run, chữ số sau là size. Bảng 7.3 có dòng $(2, 1)$ với codebyte 21.
>
> ```output
> câu 4: codebyte của (2, 1) = 0x21
> ```

```snippet
check
```

**Câu 5** (hỏi miệng). Trong các bước của JPEG, bước nào làm mất thông tin, và vì sao các bước còn lại thì không?

> [!solution] Lời giải
> Lượng tử hóa (7.17) làm tròn, phần lẻ mất hẳn; với ảnh màu, việc lấy mẫu thưa hai kênh màu cũng bỏ bớt dữ liệu. DCT thì không mất gì vì $A A^T = I$, đảo ngược được chính xác; quét zig-zag chỉ đổi thứ tự; mã DC bằng hiệu, mã loạt dài và mã Huffman đều là mã không mất thông tin.

**Câu 6** (hỏi miệng). Vì sao JPEG hợp với ảnh chụp mà không hợp với sơ đồ hay chữ?

> [!solution] Lời giải
> Ảnh chụp có độ sáng đổi dần, năng lượng mỗi khối dồn vào vài hệ số tần số thấp, nên bỏ các hệ số cao ít ảnh hưởng. Sơ đồ và chữ có nét gắt, cần nhiều hệ số tần số cao; lượng tử thô chúng sinh gợn sóng quanh nét. Ngoài ra loại ảnh này có nhiều đoạn lặp y hệt, nên nén không mất thông tin như PNG vừa nhỏ hơn vừa đúng từng điểm.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 7.3-7.3.1, tr.218-224; Hình 7.9, 7.10; Bảng 7.2, 7.3; phụ lục A.2, tr.246-247.
> - István Sebestyén, Some little-known aspects of the history of the JPEG still picture-coding standard, ITU-T T.81 / ISO/IEC 10918-1 (1986-1993), ITU Journal: ICT Discoveries, Vol. 3(1), 2020; truy cập 22/12/2026.
> - Thư viện Pillow, ghi và đọc file JPEG bằng libjpeg-turbo.
> - Ảnh camera: Lav Varshney, CC0; ảnh astronaut: NASA, phạm vi công cộng (xem `public/images/xla/samples/LICENSES.md`).
