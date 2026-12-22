---
id: xla-49
title: "Đọc thêm: tích chập"
format: lecture
---

Bài [Cửa sổ trượt và lọc tuyến tính](/#/lesson/xla-21) dùng **tương quan**: đặt cửa sổ lên ảnh, nhân từng cặp, rồi cộng. Phụ lục A.3 của giáo trình (tr.248-253) định nghĩa **tích chập** (convolution), phép toán mà sách dùng khi nói về hàm đáp ứng, lấy mẫu và miền tần số. Hai phép chỉ khác nhau một bước: **tích chập lật cửa sổ trước khi trượt**. Bài này giải thích bước lật đó, tính tay vài ví dụ nhỏ, và chỉ ra vì sao các tính chất của tích chập lại hữu ích.

## Bốn bước: lật, trượt, nhân, cộng

Định nghĩa rời rạc một chiều (A.68), tr.252:

$$
(f \otimes g)(x) = \sum_{k} f(k)\, g(x - k)
$$

Đọc công thức: để tính tại $x$, lấy mọi $k$, nhân $f(k)$ với $g(x - k)$, rồi cộng lại. Chữ $-k$ trong $g(x - k)$ chính là **phép lật**: khi $k$ tăng thì chỉ số của $g$ giảm, nên $g$ được đọc ngược.

Ví dụ: $f = [2, 1, 3]$ và $g = [1, 2]$. Lật $g$ thành $[2, 1]$, rồi trượt qua $f$ từng ô:

```matrix
[Lật g thành [2, 1] rồi trượt]
k ~-1 0 1 2 ~3
f(k) . *2 *1 *3 .
x=0 ~2 *1 . . .
x=1 . *2 *1 . .
x=2 . . *2 *1 .
x=3 . . . *2 ~1
caption: Mỗi hàng x là vị trí của g đã lật. Chỉ các ô nằm trên f (tô đậm) đóng góp vào tổng; ô mờ rơi ra ngoài f.
```

```snippet
by_hand
```

```output
x = 0: 2·1 = 2
x = 1: 2·2 + 1·1 = 5
x = 2: 1·2 + 3·1 = 5
x = 3: 3·2 = 6
np.convolve: [2, 5, 5, 6]
```

Kết quả dài $3 + 2 - 1 = 4$ phần tử: $g$ bắt đầu chạm $f$ từ khi chồng lên ô đầu, và rời $f$ sau ô cuối.

Hai chiều cũng vậy (A.69): lật cửa sổ theo cả hàng lẫn cột, tức xoay 180°, rồi làm như tương quan. Thử trong sim dưới đây với cửa sổ "Dịch chuyển" hoặc "Đạo hàm ngang" và chuyển qua lại giữa hai phép: ô cửa sổ thực sự được dùng đổi chỗ, còn với cửa sổ đối xứng như "Trung bình" thì không có gì thay đổi.

```sim
window-grid kernel=shift border=zero mode=conv
```

## Không lật thì là tương quan

Cùng $f$ và $g$, so hai phép:

```snippet
corr
```

```output
tích chập f ⊗ g: [2, 5, 5, 6]
tích chập g ⊗ f: [2, 5, 5, 6]
tương quan f với g: [4, 4, 7, 3]
tương quan g với f: [3, 7, 4, 4]
```

Tích chập **đổi chỗ được** ($f \otimes g = g \otimes f$), tương quan thì không: đổi chỗ hai hàm làm kết quả bị đọc ngược. Đây là lý do toán học chọn tích chập làm phép cơ bản.

> [!book] Đối chiếu giáo trình
> Giáo trình dùng cùng ký hiệu $\otimes$ cho hai phép khác nhau. Ở (3.2), tr.61, $\otimes$ là tương quan: cửa sổ $w(s, t)$ nhân với $f(x + s, y + t)$, không lật. Ở (A.69), tr.252, $\otimes$ là tích chập thật: $f(k, t)\, g(x - k, y - t)$, có lật. Với cửa sổ đối xứng (trung bình, Gaussian, Laplace) hai phép cho cùng kết quả nên không ảnh hưởng gì. Với cửa sổ không đối xứng như Sobel, kết quả đổi dấu. Khi làm bài, hãy xem đề đang dùng phép nào.

## Xung đơn vị và phép dịch

Cửa sổ chỉ có một số 1 ở tâm là **xung đơn vị**, bản rời rạc của hàm Delta Dirac. Ví dụ A.4 (tr.251) cho thấy chập với xung đơn vị thì được chính hàm ban đầu: xung đơn vị là "số 1" của phép tích chập. Đặt số 1 lệch khỏi tâm thì ảnh bị **dịch** đi đúng chừng ấy:

```snippet
delta
```

```output
hàng ảnh:               [10, 40, 90, 40, 10, 0, 0]
⊗ [0, 1, 0]:            [10, 40, 90, 40, 10, 0, 0]
⊗ [0, 0, 0, 0, 1]:      [0, 0, 10, 40, 90, 40, 10]
```

Cửa sổ thứ hai có số 1 nằm lệch tâm 2 ô về bên phải, và hàng ảnh dịch sang phải 2 ô. Một cửa sổ bất kỳ là tổng của nhiều xung có trọng số, nên chập với nó là **cộng nhiều bản dịch của ảnh, mỗi bản nhân một trọng số**. Lọc trung bình 3 × 3 là cộng chín bản dịch rồi chia 9.

Ví dụ A.5 (tr.251-252) đi thêm một bước: chập với một dãy xung cách đều nhau (Dirac comb) thì được các bản sao của hàm ban đầu đặt cách đều nhau. Đó là lý do phổ của ảnh sau khi lấy mẫu bị lặp lại, như trong bài [Lấy mẫu và độ phân giải](/#/lesson/xla-18).

## Tích chập liên tục: diện tích phần chồng lên nhau

Với hàm liên tục, tổng thành tích phân (A.57):

$$
(f \otimes g)(x) = \int f(a)\, g(x - a)\, da
$$

Các bước giống hệt: lật $g$, trượt đến $x$, nhân, rồi lấy **diện tích** của tích. Ví dụ với số mới: $f = 1$ trên $[0, 2]$ và $g = 1/2$ trên $[0, 1]$, bằng 0 ở ngoài.

```figure
cols: 3
/images/xla/fig/pa-conv-flip.png | Bước 1: lật g
/images/xla/fig/pa-conv-slide.png | Bước 2: trượt tới x = 1,5
/images/xla/fig/pa-conv-result.png | Kết quả cho mọi x
caption: Ở ảnh giữa, phần tô là nơi hai hàm cùng khác 0; tích của chúng bằng 1/2 trên đoạn dài 1, nên giá trị tại x = 1,5 là 0,5. Lặp lại cho mọi x được hình thang ở ảnh cuối.
```

Vì cả hai hàm là hộp, tích chập tại $x$ bằng tích hai chiều cao nhân độ dài đoạn mà hai hộp chồng lên nhau:

```snippet
continuous
```

```output
(f ⊗ g)(0.5) = 0.25
(f ⊗ g)(1.0) = 0.50
(f ⊗ g)(1.5) = 0.50
(f ⊗ g)(2.0) = 0.50
(f ⊗ g)(2.5) = 0.25
(f ⊗ g)(3.0) = 0.00
lệch lớn nhất so với tích phân số (bước 0,001): 0.001
```

Viết thành công thức từng đoạn: $x/2$ khi $0 \le x \le 1$, bằng $1/2$ khi $1 \le x \le 2$, bằng $(3 - x)/2$ khi $2 \le x \le 3$, và 0 ở ngoài. Ví dụ A.3 trong sách (tr.248-251) làm đúng các bước này với hai hộp cùng độ rộng, nên kết quả là hình tam giác thay vì hình thang.

## Các tính chất và chúng dùng vào đâu

Giáo trình liệt kê năm tính chất (A.63)-(A.67), tr.252-253. Ba tính chất có ứng dụng ngay trong xử lý ảnh.

**Kết hợp: làm mờ hai lần bằng làm mờ một lần.** $(f \otimes g) \otimes h = f \otimes (g \otimes h)$. Lọc hai lần bằng cửa sổ hộp 3 điểm cũng là lọc một lần bằng cửa sổ $[1, 2, 3, 2, 1]$:

```snippet
assoc
```

```output
hộp ⊗ hộp = [1, 2, 3, 2, 1]
lọc hộp 3 × 3 hai lần, so với một lần bằng cửa sổ 5 × 5 tương ứng: sai khác lớn nhất 0.0
```

Lọc hộp lặp lại nhiều lần thì cửa sổ tương đương ngày càng giống hình chuông Gaussian.

**Tách cửa sổ: Sobel là hai cửa sổ một chiều.** Cũng nhờ tính kết hợp, cửa sổ Sobel $S_x$ là tích chập của cột làm mượt $[1, 2, 1]$ và hàng đạo hàm $[-1, 0, 1]$, đúng như nhận xét trong bài [Roberts, Prewitt và Sobel](/#/lesson/xla-40):

```output
[1, 2, 1] dọc ⊗ [-1, 0, 1] ngang = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
bằng cửa sổ Sobel Sx (6.19): True
phép nhân mỗi điểm: 3 × 3 là 9, hai lần một chiều là 3 + 3 = 6
```

Lọc lần lượt theo hàng rồi theo cột cho cùng kết quả mà tốn ít phép nhân hơn. Với cửa sổ $n \times n$ thì từ $n^2$ xuống còn $2n$, nên cửa sổ càng lớn càng lợi.

**Định lý tích chập: chập thành nhân.** (A.67): biến đổi Fourier của $f \otimes g$ bằng tích $F \cdot G$. Lọc một ảnh bằng tích chập cũng là nhân phổ của ảnh với phổ của cửa sổ, đây là nền của bài [Biến đổi ảnh trong miền tần số](/#/lesson/xla-06). Kiểm tra trên một dãy 8 số (với DFT, tích chập được hiểu theo vòng: trượt ra khỏi đầu này thì vào lại ở đầu kia):

```output
tích chập vòng trực tiếp: [17, 13, 9, 10, 11, 20, 25, 19]
qua FFT, nhân phổ:        [17, 13, 9, 10, 11, 20, 25, 19]
```

Hai tính chất còn lại (phân phối và nhân với hằng số) nói rằng tích chập là phép **tuyến tính**: chập một tổng bằng tổng các tích chập, và nhân ảnh với hằng số trước hay sau khi chập cũng như nhau.

> [!book] Đối chiếu giáo trình
> Hai công thức ở phần tính chất in chưa khớp với định nghĩa. Tính chất phân phối (A.65), tr.252 và tr.253, in là $f \otimes (g + h) = (f + g) \otimes h$; dạng đúng là $f \otimes (g + h) = f \otimes g + f \otimes h$. Ở bản hai chiều của (A.67), tr.253, vế phải in là $F(u, y)\, G(u, y)$, cần đọc là $F(u, v)\, G(u, v)$. Ngoài ra bản hai chiều dùng lại số hiệu (A.63)-(A.67) của bản một chiều. Nếu cần trích công thức trong bài làm, hãy hỏi giảng viên.

## Kích thước đầu ra

Ảnh $4 \times 4$ chập với cửa sổ $3 \times 3$ có thể cho ba kích thước, tùy cách xử lý biên:

```output
full : (6, 6)
same : (4, 4)
valid: (2, 2)
```

- **full**: tính ở mọi vị trí cửa sổ còn chạm ảnh, như ví dụ một chiều ở trên, dài thêm $3 - 1 = 2$ mỗi chiều.
- **same**: giữ đúng kích thước ảnh, các điểm ngoài ảnh được thêm vào theo một quy tắc biên. Giáo trình lặp lại điểm biên (tr.62).
- **valid**: chỉ tính khi cửa sổ nằm trọn trong ảnh, hụt $3 - 1 = 2$ mỗi chiều.

## Trong thư viện

`np.convolve`, `scipy.signal.convolve2d` và `scipy.ndimage.convolve` tính tích chập thật, có lật. `scipy.ndimage.correlate`, `cv2.filter2D` và `Conv2d` của PyTorch tính tương quan. Đặt một điểm sáng giữa ảnh rồi lọc bằng cửa sổ có số 1 ở bên phải tâm:

```output
ndimage.convolve, hàng giữa:  [0, 0, 0, 9, 0]
ndimage.correlate, hàng giữa: [0, 9, 0, 0, 0]
```

Tích chập đẩy điểm sáng sang phải, tương quan kéo nó sang trái. Mẹo kiểm tra nhanh một hàm lạ: lọc ảnh chỉ có một điểm sáng. Tích chập cho ra đúng cửa sổ; tương quan cho ra cửa sổ đã xoay 180°.

## Tự kiểm tra

**Câu 1.** Tính tay $[3, 0, 2, 1] \otimes [1, -1]$.

> [!hint] Gợi ý
> Lật $[1, -1]$ thành $[-1, 1]$. Kết quả dài $4 + 2 - 1 = 5$ phần tử. Ở vị trí $x$, số 1 của cửa sổ gốc nhân với $f(x)$, số $-1$ nhân với $f(x - 1)$.

> [!solution] Lời giải
> Mỗi phần tử là $f(x) - f(x - 1)$, coi $f$ bằng 0 ngoài các ô đã cho: $3 - 0 = 3$, $0 - 3 = -3$, $2 - 0 = 2$, $1 - 2 = -1$, $0 - 1 = -1$.
>
> ```output
> [3, 0, 2, 1] ⊗ [1, -1] = [3, -3, 2, -1, -1]
> ```
>
> Cửa sổ $[1, -1]$ chính là đạo hàm rời rạc: kết quả là hiệu của hai ô liền nhau.

**Câu 2.** $f = 2$ trên $[0, 1]$, $g = 1$ trên $[0, 3]$, bằng 0 ở ngoài. Vẽ phác $f \otimes g$ và cho giá trị tại $x = 0{,}5$, $2$ và $3{,}5$.

> [!hint] Gợi ý
> Giá trị bằng $2 \cdot 1$ nhân độ dài đoạn mà $[0, 1]$ chồng lên $[x - 3, x]$.

> [!solution] Lời giải
> Hộp hẹp trượt qua hộp rộng: tăng thẳng từ 0 lên 2 khi $0 \le x \le 1$, giữ bằng 2 khi $1 \le x \le 3$, giảm về 0 khi $3 \le x \le 4$. Hình thang có đỉnh phẳng dài 2.
>
> ```output
> hộp cao 2 rộng 1 ⊗ hộp cao 1 rộng 3, tại x = 0.5: 1
> hộp cao 2 rộng 1 ⊗ hộp cao 1 rộng 3, tại x = 2.0: 2
> hộp cao 2 rộng 1 ⊗ hộp cao 1 rộng 3, tại x = 3.5: 1
> ```

**Câu 3.** Tích chập và tương quan khác nhau ở đâu, và khi nào chúng cho cùng kết quả? Trả lời như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> Tích chập lật cửa sổ (xoay 180° với ảnh hai chiều) trước khi trượt, tương quan thì không. Nếu cửa sổ đối xứng qua tâm thì lật không làm thay đổi gì, nên hai phép cho cùng kết quả: trung bình, Gaussian, Laplace. Với cửa sổ không đối xứng như Sobel hay cửa sổ dịch, kết quả khác nhau.

**Câu 4.** Vì sao lọc trung bình $3 \times 3$ hai lần lại giống lọc một lần bằng một cửa sổ $5 \times 5$? Cửa sổ đó có còn là cửa sổ trung bình không?

> [!solution] Lời giải
> Nhờ tính kết hợp: $(f \otimes h) \otimes h = f \otimes (h \otimes h)$. Cửa sổ $h \otimes h$ có kích thước $5 \times 5$, nhưng không phẳng: theo mỗi chiều nó là $[1, 2, 3, 2, 1]/9$, nặng ở giữa và nhẹ dần ra ngoài, gần với Gaussian hơn là trung bình.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, Phụ lục A.3, tr.248-253: công thức (A.57)-(A.69), ví dụ A.3-A.5; công thức (3.2), tr.61.
> - NumPy, tài liệu `convolve`; SciPy, tài liệu `signal.convolve2d`, `ndimage.convolve`, `ndimage.correlate`.
