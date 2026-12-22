---
id: xla-51
title: "Đọc thêm: biến đổi cosin rời rạc"
format: lecture
---

Bài [Chuẩn nén JPEG](/#/lesson/xla-14) dùng DCT 8 × 8 như một bước có sẵn: đưa khối điểm ảnh vào, ra một khối hệ số mà phần lớn rất nhỏ. Bài đọc thêm này mở bước đó ra, theo phụ lục A.2 của sách (tr.246-247), trên khối 4 × 4 để tính tay được. Không cần đọc bài này để làm theo các bài khác, nhưng nên đọc trước khi làm bài 7.7 trong [Bài tập chương 7](/#/lesson/xla-48).

## Vì sao cần thêm một phép biến đổi

Sách mở đầu mục A.2 bằng một nhận xét về mắt người (tr.246): khi độ sáng đổi quá nhanh theo không gian, mắt không còn phân biệt được từng thay đổi. Chi tiết nhỏ và cạnh gắt ứng với tần số không gian cao. Nếu tách được ảnh thành các thành phần theo tần số, ta có thể ghi thô phần tần số cao mà mắt khó nhận ra, và nén mạnh phần đó.

Biến đổi Fourier làm được việc tách này, như bài [Đọc thêm: biến đổi Fourier](/#/lesson/xla-50). DCT (Discrete Cosine Transform) làm cùng việc nhưng chỉ dùng số thực: mọi thứ là tổng có trọng số của các sóng cosin.

## Bốn điểm, bốn mẫu cosin

Với khối cỡ $n$, DCT được viết bằng một ma trận $A$ cỡ $n \times n$ (A.52):

$$
A_{ij} = C_i \cos\frac{(2j+1)i\pi}{2n}
$$

với $C_0 = \sqrt{1/n}$ và $C_i = \sqrt{2/n}$ khi $i > 0$. Hàng $i$ là sóng cosin lấy mẫu tại $n$ điểm, đi được $i$ nửa chu kỳ trên khối. Với $n = 4$:

```snippet
matrix
```

```output
A (4 x 4):
    0.5000  0.5000  0.5000  0.5000
    0.6533  0.2706 -0.2706 -0.6533
    0.5000 -0.5000 -0.5000  0.5000
    0.2706 -0.6533  0.6533 -0.2706
độ dài các hàng:
  [1.000, 1.000, 1.000, 1.000]
A[1] . A[3] = 0.0000
A A^T = I: True
```

```figure
cols: 2
/images/xla/fig/pa-dct-row0.png | Hàng 0: phẳng
/images/xla/fig/pa-dct-row1.png | Hàng 1: nửa chu kỳ
/images/xla/fig/pa-dct-row2.png | Hàng 2: một chu kỳ
/images/xla/fig/pa-dct-row3.png | Hàng 3: một chu kỳ rưỡi
caption: Bốn hàng của ma trận A với n = 4. Hàng sau dao động nhanh hơn hàng trước.
```

Tính tay: $C_1 = \sqrt{2/4} \approx 0{,}7071$. Cosin của $\pi/8$ là khoảng $0{,}9239$, nhân với $C_1$ được $A_{10} \approx 0{,}6533$. Cosin của $3\pi/8$ là khoảng $0{,}3827$, nhân với $C_1$ được $A_{11} \approx 0{,}2706$.

Mỗi hàng dài đúng 1, và hai hàng khác nhau bất kỳ vuông góc với nhau, tức tích vô hướng bằng 0. Vì thế $A A^T = I$: ma trận nghịch đảo của $A$ chính là $A^T$. Đổi xuôi rồi đổi ngược lấy lại đúng khối ban đầu, không mất gì.

> [!book] Đối chiếu giáo trình
> Ma trận 4 × 4 in ở (A.55), tr.247, ngược dấu ở một số phần tử của hàng thứ hai và hàng thứ tư. Hàng thứ hai in $0{,}271$ ở cột thứ ba, đúng phải là $-0{,}271$. Hàng thứ tư in $-0{,}653$ và $0{,}271$ ở hai cột cuối, đúng phải là $0{,}653$ và $-0{,}271$. Lấy hàng thứ hai như sách in nhân vô hướng với hàng đầu: bốn tích là $0{,}5$ lần $0{,}653$, $0{,}271$, $0{,}271$ và $-0{,}653$, cộng lại khoảng $0{,}27$, khác 0. Vậy ma trận in ra không đổi ngược được bằng (A.51). Hãy tính lại từ công thức (A.52) như trên. Ma trận 8 × 8 in ở tr.247 thì đúng, trùng với (7.14).

## Tính tay với một dãy bốn điểm

Trước khi làm với khối, thử với một dãy: $x = [10, 12, 14, 16]$, một đoạn sáng dần đều. Hệ số $y = A x$:

- $y_0 = 0{,}5 \times (10 + 12 + 14 + 16) = 26$;
- $y_1 = 0{,}6533 \times (10 - 16) + 0{,}2706 \times (12 - 14) \approx -3{,}920 - 0{,}541 = -4{,}461$;
- $y_2 = 0{,}5 \times (10 - 12 - 14 + 16) = 0$;
- $y_3 = 0{,}2706 \times (10 - 16) + 0{,}6533 \times (14 - 12) \approx -1{,}624 + 1{,}307 = -0{,}317$.

```snippet
row
```

```output
x = [10, 12, 14, 16]
y = [26.000, -4.461, 0.000, -0.317]
tổng bình phương: x 696.0, y 696.0
A^T y = [10.00, 12.00, 14.00, 16.00]
chỉ giữ y0, y1:
  [10.09, 11.79, 14.21, 15.91]
```

Ba điều đáng để ý:

1. $y_0$ là trung bình nhân 2, tức $\sqrt{n}$ lần trung bình. Hệ số này gọi là DC, các hệ số còn lại là AC.
2. Tổng bình phương giữ nguyên, 696 ở cả hai phía. Nhưng ở phía $y$, gần hết dồn vào hai hệ số đầu.
3. Bỏ hẳn $y_2$ và $y_3$, đổi ngược vẫn được dãy lệch không quá 0,21. Đây là toàn bộ ý tưởng nén bằng DCT: giữ ít hệ số mà vẫn gần đủ dữ liệu.

## Khối hai chiều

Với khối $X$ cỡ $n \times n$, DCT xuôi và ngược là (A.50) và (A.51):

$$
Y = A X A^T
$$

$$
X = A^T Y A
$$

Nhân $A$ bên trái là biến đổi từng cột của $X$, nhân $A^T$ bên phải là biến đổi từng hàng. Thử với một khối có cạnh ngang: hai hàng trên 10, hai hàng dưới 20.

```snippet
edge
```

```output
A X (biến đổi từng cột):
    30.000  30.000  30.000  30.000
    -9.239  -9.239  -9.239  -9.239
     0.000   0.000   0.000   0.000
     3.827   3.827   3.827   3.827
Y = A X A^T:
    60.000   0.000   0.000   0.000
   -18.478   0.000   0.000   0.000
     0.000   0.000   0.000   0.000
     7.654   0.000   0.000   0.000
A^T Y A = X: True
```

Mỗi cột của $X$ là dãy $10, 10, 20, 20$ nên biến đổi ra cùng một kết quả. Sau đó mỗi hàng là bốn số bằng nhau, và một dãy hằng chỉ có hệ số đầu, bằng 2 lần giá trị. Mọi hệ số nằm ở cột đầu của $Y$: khối chỉ thay đổi theo chiều dọc. Trong bài 7.7 của [Bài tập chương 7](/#/lesson/xla-48), khối có cạnh dọc dồn hệ số vào hàng đầu.

Viết từng phần tử ra thì được (A.53) và (A.54) của sách, với hai thừa số cosin trong mỗi tổng. Gọn hơn khi viết bằng các phần tử của $A$:

$$
Y_{xy} = \sum_{i}\sum_{j} A_{xi}\, A_{yj}\, X_{ij}
$$

$$
X_{ij} = \sum_{x}\sum_{y} Y_{xy}\, A_{xi}\, A_{yj}
$$

Công thức thứ hai đọc như sau: khối $X$ là tổng của $n^2$ **mẫu cơ sở**, mẫu thứ $(x, y)$ có giá trị $A_{xi} A_{yj}$ tại ô $(i, j)$, nhân với trọng số $Y_{xy}$.

```figure
/images/xla/fig/pa-dct-basis4.png | 16 mẫu cơ sở của DCT 4 × 4 | pixelated
caption: Tự vẽ từ (A.52), theo ý Hình A.5. Mẫu ở hàng x, cột y thay đổi x nửa chu kỳ theo chiều dọc và y nửa chu kỳ theo chiều ngang. Xám giữa là 0, sáng là dương, tối là âm.
```

```snippet
basis
```

```output
mẫu (0, 1):
     0.327   0.135  -0.135  -0.327
     0.327   0.135  -0.135  -0.327
     0.327   0.135  -0.135  -0.327
     0.327   0.135  -0.135  -0.327
mẫu (1, 0):
     0.327   0.327   0.327   0.327
     0.135   0.135   0.135   0.135
    -0.135  -0.135  -0.135  -0.135
    -0.327  -0.327  -0.327  -0.327
tổng Y[u,v] x mẫu (u,v) = X: True
```

## Ít hệ số, gần đủ ảnh

Với ảnh thật, làm như JPEG: chia ảnh camera thành các khối 8 × 8, biến đổi từng khối, chỉ giữ $k$ hệ số đầu theo thứ tự zig-zag, bỏ các hệ số còn lại rồi đổi ngược.

```snippet
partial
```

```output
  k   RMSE
  1  22.98
  3  17.21
  6  13.99
 10  11.07
 15   9.12
 28   5.51
 64   0.00
```

```figure
cols: 3
/images/xla/fig/pa-dct-orig.png | Ảnh gốc | pixelated
/images/xla/fig/pa-dct-k1.png | k = 1 | pixelated
/images/xla/fig/pa-dct-k3.png | k = 3 | pixelated
/images/xla/fig/pa-dct-k6.png | k = 6 | pixelated
/images/xla/fig/pa-dct-k15.png | k = 15 | pixelated
/images/xla/fig/pa-dct-k28.png | k = 28 | pixelated
caption: Vùng mặt của ảnh camera, phóng to 3 lần, dựng lại từ k hệ số đầu của mỗi khối 8 × 8.
```

Với $k = 1$, mỗi khối chỉ còn độ sáng trung bình, ảnh thành các ô vuông. Thêm vài hệ số đầu, các khối có độ dốc và mép mờ. Với 15 trên 64 hệ số, mặt người đã rõ. JPEG không bỏ hệ số theo một số $k$ cố định: bảng lượng tử (7.15) làm tròn về 0 những hệ số nhỏ, mà ở khối trơn thì hầu hết hệ số tần số cao đều nhỏ.

## Vì sao không dùng biến đổi Fourier

DFT coi dãy là một chu kỳ của tín hiệu tuần hoàn. Với dãy dốc đều $20, 30, \ldots, 90$, sau 90 lại quay về 20: một bước nhảy giả ở mép, và cần nhiều tần số cao mới dựng lại được bước nhảy đó. DCT thì ứng với dãy được soi gương, $20, \ldots, 90, 90, \ldots, 20$, nên không có bước nhảy. Giữ cùng 3 số thực ở mỗi bên:

```snippet
dft
```

```output
gốc:  20  30  40  50  60  70  80  90
DCT:  23  28  37  49  61  73  82  87
DFT:  45  31  31  45  65  79  79  65
DCT: lệch lớn nhất 3.4, RMSE 2.5
DFT: lệch lớn nhất 25.0, RMSE 13.5
DCT = DFT của dãy soi gương: True
```

```figure
/images/xla/fig/pa-dct-vs-dft.png | Dãy dốc đều và hai cách dựng lại từ 3 số
caption: DFT phải kéo hai đầu dãy về gần nhau vì coi dãy là tuần hoàn, nên lệch 25 mức ở hai mép. DCT bám sát cả dãy.
```

Trong một khối ảnh, mép trái và mép phải thường có độ sáng khác nhau, nên lợi thế này lặp lại ở hầu hết các khối. Đây là một lý do chính để JPEG dùng DCT thay cho DFT, ngoài chuyện DCT chỉ cần số thực.

## DCT trong thư viện

Không ai tự nhân ma trận khi dùng thật. `scipy.fft.dctn` và `cv2.dct` cho đúng $A X A^T$, với điều kiện chọn đúng cách chia tỉ lệ:

```snippet
libs
```

```output
scipy dctn, norm='ortho': True
scipy idctn ngược lại: True
cv2.dct: True
cv2.idct: True
scipy fft.dct(x):
mặc định: [104.00, -12.62, 0.00, -0.90]
ortho: [26.000, -4.461, 0.000, -0.317]
```

Không ghi `norm='ortho'` thì scipy dùng tỉ lệ khác: các hệ số lớn hơn và không còn $A A^T = I$. Khi so số với sách hay với bài này, luôn ghi rõ `norm='ortho'`. `cv2.dct` chỉ nhận mảng số thực, `float32` hoặc `float64`; đưa thẳng ảnh `uint8` vào sẽ báo lỗi.

## Tự kiểm tra

**Câu 1.** Tính DCT 4 điểm của $[5, 5, 5, 5]$ và của $[1, -1, -1, 1]$.

> [!hint] Gợi ý
> Dãy thứ nhất là hằng, dãy thứ hai có dạng giống hệt một hàng của $A$. Hai hàng khác nhau vuông góc nhau.

> [!solution] Lời giải
> Dãy hằng chỉ có $y_0 = 0{,}5 \times 20 = 10$. Dãy thứ hai bằng 2 lần hàng $i = 2$ của $A$, nên chỉ có $y_2 = 2$; các hàng khác vuông góc với nó nên cho 0.
>
> ```output
> câu 1a: [10, 0, 0, 0]
> câu 1b: [0, 0, 2, 0]
> ```

**Câu 2.** Biết DCT của $[10, 12, 14, 16]$ là $[26;\ -4{,}461;\ 0;\ -0{,}317]$. Không tính lại, hãy suy ra DCT của dãy đảo ngược $[16, 14, 12, 10]$.

> [!hint] Gợi ý
> Nhìn hình bốn hàng của $A$: hàng 0 và hàng 2 đối xứng qua giữa, hàng 1 và hàng 3 đổi dấu khi đọc ngược.

> [!solution] Lời giải
> Đảo dãy giữ nguyên tích với hàng đối xứng và đổi dấu tích với hàng phản đối xứng: $[26;\ 4{,}461;\ 0;\ 0{,}317]$.
>
> ```output
> câu 2: [26.000, 4.461, 0.000, 0.317]
> ```

**Câu 3.** Một khối 4 × 4 chỉ có $Y_{01} = 4$, các hệ số khác bằng 0. Khối đó trông thế nào?

> [!solution] Lời giải
> Bằng 4 lần mẫu cơ sở $(0, 1)$: không đổi theo chiều dọc, sáng bên trái và tối dần sang phải.
>
> ```output
> câu 3: khối có Y[0,1] = 4:
>      1.31   0.54  -0.54  -1.31
>      1.31   0.54  -0.54  -1.31
>      1.31   0.54  -0.54  -1.31
>      1.31   0.54  -0.54  -1.31
> ```

**Câu 4.** Giảng viên hỏi: "Bản thân DCT có nén ảnh không?"

> [!solution] Gợi ý trả lời
> Không. 16 số vào thì 16 số ra, và đổi ngược lấy lại đúng khối cũ vì $A A^T = I$. DCT chỉ dồn năng lượng vào ít hệ số. Phần nén đến từ bước lượng tử, làm tròn các hệ số nhỏ về 0, và bước mã entropy, ghi các dãy số 0 bằng rất ít bit.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: phụ lục A.2, tr.246-247; công thức (A.50)-(A.56), Hình A.5; công thức (7.14), (7.15).
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
> - Tài liệu SciPy (`scipy.fft.dct`, `dctn`) và OpenCV (`cv2.dct`), đối chiếu bằng mã chạy trong bài.
