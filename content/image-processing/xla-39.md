---
id: xla-39
title: Cạnh và gradient
format: lecture
---

Nhìn một bức ảnh, mắt ta bám ngay vào đường viền: mép áo, chân máy, đường chân trời. Ảnh giữa dưới đây làm điều đó bằng con số: mỗi điểm sáng lên theo mức độ độ sáng **thay đổi** quanh nó. Ảnh cuối chỉ giữ lại những điểm thay đổi đủ mạnh.

```figure
cols: 3
/images/xla/camera.png | Ảnh gốc
/images/xla/fig/c6-fd-mag.png | Độ lớn gradient
/images/xla/fig/c6-fd-edge.png | Điểm có độ lớn từ 40 trở lên
caption: Gradient tính bằng hiệu hai điểm kề nhau, công thức (6.4) và (6.5) của giáo trình. Vùng phẳng như bầu trời gần như đen hoàn toàn.
```

## Cạnh là gì

Giáo trình định nghĩa ở đầu chương 6 (tr.177-178):

- **Điểm cạnh** (*edge point*): điểm ảnh có độ sáng thay đổi mạnh so với các điểm xung quanh.
- **Cạnh** (*edge*): tập các điểm cạnh tạo nên một hình dạng có ý nghĩa, như đường bao khuôn mặt hay vành mũ.

Mắt người nhạy với những chỗ chênh lệch đột ngột, và cạnh thường nằm trên đường biên của vật. Vì vậy tách cạnh là bước đầu của rất nhiều bài toán nhận dạng. Nhưng giáo trình cũng lưu ý: phân biệt cạnh thật với nhiễu thường cần xử lý ở mức cao hơn. Một điểm thay đổi mạnh chưa chắc là mép của vật.

"Thay đổi" trong toán là **đạo hàm**. Ảnh là các điểm rời rạc, nên ta xấp xỉ đạo hàm bằng hiệu.

## Đạo hàm trên một hàng

Một hàng ảnh đi từ vùng tối (20) sang vùng sáng (180), qua một đoạn chuyển tiếp. Giáo trình xấp xỉ đạo hàm bậc một và bậc hai như sau (công thức (6.1) và (6.3), tr.178):

$$
f'(x) \approx f(x+1) - f(x)
\qquad\qquad
f''(x) \approx f(x+1) + f(x-1) - 2f(x)
$$

```output
hàng:           [20, 20, 20, 60, 140, 180, 180, 180]
bậc một (6.1):  [0, 0, 40, 80, 40, 0, 0]
bậc hai (6.3):  [0, 40, 40, -40, -40, 0]
```

```matrix
[f(x) | shade=180]
20 20 20 60 140 180 180 180
[f'(x)]
0 0 40 *80 40 0 0 .
[f''(x)]
. 0 40 *40 !-40 -40 0 .
caption: Các ô thẳng cột với nhau là cùng một vị trí x. Đạo hàm bậc một đạt đỉnh 80 giữa x = 3 và x = 4, đúng chỗ độ sáng tăng nhanh nhất. Đạo hàm bậc hai đổi dấu từ dương sang âm cũng tại đó.
```

Hai dấu hiệu của một cạnh:

- **Đạo hàm bậc một có đỉnh** (về độ lớn). Vùng phẳng cho 0.
- **Đạo hàm bậc hai đổi dấu**, gọi là điểm cắt không (*zero crossing*). Cách này dẫn tới toán tử Laplace ở bài [Toán tử la bàn và Laplace](/#/lesson/xla-41).

Bài này đi theo dấu hiệu thứ nhất.

## Hai chiều: đạo hàm theo x và theo y

Ảnh có hai chiều nên có hai đạo hàm riêng (công thức (6.4), (6.5), tr.179). Với quy ước của tr.52, $x$ là cột (tăng sang phải) và $y$ là hàng (tăng xuống dưới):

$$
G_x = f(x+1, y) - f(x, y)
\qquad\qquad
G_y = f(x, y+1) - f(x, y)
$$

$G_x$ là điểm bên phải trừ điểm đang xét, $G_y$ là điểm bên dưới trừ điểm đang xét. Đây chính là hai cửa sổ đạo hàm (3.8) và (3.9) của bài [Cửa sổ đơn vị, đạo hàm và trung bình](/#/lesson/xla-04).

```figure
cols: 2
/images/xla/fig/c3-win-dx.png | Gx: thay đổi theo chiều ngang
/images/xla/fig/c3-win-dy.png | Gy: thay đổi theo chiều dọc
caption: Xám giữa là 0, sáng hơn là dương, tối hơn là âm. Gx làm hiện các đường dọc như chân máy; Gy làm hiện các đường ngang như đường chân trời.
```

Mỗi ảnh chỉ thấy cạnh vuông góc với hướng đạo hàm của nó. Muốn có mọi cạnh, phải gộp hai đạo hàm lại.

## Gradient: độ lớn và hướng

Giáo trình gộp hai đạo hàm thành một vectơ, gọi là **gradient** (công thức (6.6)-(6.8), tr.179):

$$
\nabla f = \begin{bmatrix} G_x \\ G_y \end{bmatrix},
\qquad
M(x, y) = \sqrt{G_x^2 + G_y^2},
\qquad
\alpha(x, y) = \tan^{-1}\!\left(\frac{G_y}{G_x}\right)
$$

- Vectơ gradient chỉ **hướng độ sáng tăng nhanh nhất**.
- Độ dài $M$ là **độ mạnh của cạnh** tại điểm đó.
- Hướng của cạnh **vuông góc** với vectơ gradient. Gradient chỉ từ phía tối sang phía sáng, còn cạnh chạy dọc theo ranh giới giữa hai phía.

> [!book] Đối chiếu giáo trình
> Công thức (6.8) ở tr.179 được in là $\tan \alpha(x, y) = \tan^{-1}(G_y/G_x)$, thừa chữ $\tan$ ở vế trái. Đúng phải là $\alpha(x, y) = \tan^{-1}(G_y/G_x)$. Khi lập trình, nên dùng `atan2(Gy, Gx)`: hàm này phân biệt được gradient chỉ sang trái hay sang phải, điều mà $\tan^{-1}(G_y/G_x)$ không làm được.

### Tính tay tại một điểm

Một vùng 3 × 3 có cạnh chéo, tối ở góc trên trái, sáng ở góc dưới phải:

```matrix
[Vùng 3 × 3 | shade=110]
10 10 60
10 *60 !110
60 !110 110
caption: Tâm là 60. Điểm bên phải và điểm bên dưới đều là 110.
```

$G_x = 110 - 60 = 50$ và $G_y = 110 - 60 = 50$.

```output
Gx = 50, Gy = 50
độ lớn (6.7): 70.71
xấp xỉ |Gx| + |Gy| (6.21): 100
hướng: atan2(Gy, Gx) = 45.0 độ
```

Vì trục $y$ hướng **xuống**, góc 45 độ ở đây nghĩa là gradient chỉ xuống dưới và sang phải, về phía góc sáng. Cạnh chạy theo hướng vuông góc, tức đường chéo từ góc dưới trái lên góc trên phải. Với ảnh, góc dương là quay theo chiều kim đồng hồ, ngược với thói quen vẽ đồ thị.

### Trên ảnh thật

Phóng to vùng đỉnh đầu người chụp và vẽ gradient tại mỗi điểm thứ hai, mũi tên càng dài thì cạnh càng mạnh:

```figure
cols: 2
/images/xla/fig/c6-grad-crop-box.png | Vùng 16 × 16 điểm được phóng to
/images/xla/fig/c6-grad-arrows.png | Gradient tại các điểm
pixelated
caption: Mọi mũi tên đều chỉ từ mái tóc tối ra bầu trời sáng, vuông góc với đường viền đầu. Ở vùng phẳng, gradient quá nhỏ nên không vẽ. Đạo hàm ở đây lấy nửa hiệu hai điểm hai bên.
```

Một trong những mũi tên dài nhất nằm ở điểm $(x = 110, y = 34)$:

```output
điểm (x=110, y=34): trái 81, phải 170, trên 178, dưới 47
Gx = 44.5, Gy = -65.5, độ lớn 79.2, hướng -55.8 độ
```

Bên phải sáng hơn bên trái nên $G_x > 0$. Bên trên sáng hơn bên dưới nên $G_y < 0$. Góc âm nghĩa là chỉ lên trên: gradient hướng lên trên và sang phải, đúng như mũi tên.

## Từ gradient đến bản đồ cạnh

Giữ lại những điểm có độ lớn gradient vượt một **ngưỡng** $T$ là ra bản đồ cạnh. Ngưỡng quyết định tất cả:

```figure
cols: 3
/images/xla/fig/c6-fd-edge-20.png | T = 20
/images/xla/fig/c6-fd-edge.png | T = 40
/images/xla/fig/c6-fd-edge-80.png | T = 80
caption: Ngưỡng thấp bắt cả vân cỏ thành cạnh. Ngưỡng cao bỏ sót cả những đoạn của chân máy, làm đường viền đứt quãng.
```

```output
độ lớn gradient lớn nhất: 220.0
ngưỡng 20: 15.4% điểm ảnh là điểm cạnh
ngưỡng 40: 6.5% điểm ảnh là điểm cạnh
ngưỡng 80: 2.4% điểm ảnh là điểm cạnh
```

Không có ngưỡng nào vừa giữ trọn đường viền vừa bỏ hết vân cỏ. Đó là lý do có các toán tử tốt hơn hiệu hai điểm, trong bài [Roberts, Prewitt và Sobel](/#/lesson/xla-40), và thuật toán Canny với hai ngưỡng trong bài [Bộ tách cạnh Canny](/#/lesson/xla-11).

## Bỏ căn bậc hai: |Gx| + |Gy|

Bình phương rồi khai căn tốn công, nên giáo trình nêu cách xấp xỉ (công thức (6.21), tr.181):

$$
M \approx \lvert G_x \rvert + \lvert G_y \rvert
$$

Giáo trình cũng chỉ ra nhược điểm: kết quả **không đẳng hướng**, tức phụ thuộc vào hướng của cạnh. Thử với ba cạnh cùng độ mạnh thật là 100:

```output
cạnh có gradient dài 100, nghiêng  0 độ: |Gx| + |Gy| = 100.0
cạnh có gradient dài 100, nghiêng 30 độ: |Gx| + |Gy| = 136.6
cạnh có gradient dài 100, nghiêng 45 độ: |Gx| + |Gy| = 141.4
```

Cạnh chéo bị phóng đại tới 41%, nên với cùng một ngưỡng, cạnh chéo dễ được giữ lại hơn cạnh ngang hay dọc.

## Tự kiểm tra

**Câu 1.** Một hàng ảnh là $[50, 50, 50, 50, 200, 200, 200]$. Tính đạo hàm bậc một theo (6.1) và bậc hai theo (6.3). Cạnh nằm ở đâu?

> [!hint] Gợi ý
> Bậc một: lấy mỗi số trừ số đứng trước nó. Bậc hai: tại mỗi vị trí từ 1 đến 5, cộng hai hàng xóm rồi trừ hai lần chính nó.

> [!solution] Lời giải
> Bậc một: $[0, 0, 0, 150, 0, 0]$, đỉnh 150 nằm giữa $x = 3$ và $x = 4$.
>
> Bậc hai tại $x = 1, \dots, 5$: $[0, 0, 150, -150, 0]$. Đổi dấu từ 150 sang $-150$ cũng giữa $x = 3$ và $x = 4$. Cạnh nằm ở đó, chỗ độ sáng nhảy từ 50 lên 200.

**Câu 2.** Vùng 3 × 3 là $[100, 100, 100;\ 100, 100, 30;\ 100, 30, 30]$. Tính $G_x$, $G_y$ tại tâm theo (6.4), (6.5), rồi độ lớn, $\lvert G_x \rvert + \lvert G_y \rvert$ và hướng. Gradient chỉ về phía nào?

> [!solution] Lời giải
> Tâm 100, bên phải 30, bên dưới 30: $G_x = 30 - 100 = -70$, $G_y = 30 - 100 = -70$.
>
> Độ lớn $\sqrt{70^2 + 70^2} = 70\sqrt 2 \approx 98{,}99$. Xấp xỉ $\lvert G_x \rvert + \lvert G_y \rvert = 140$.
>
> Hướng $\operatorname{atan2}(-70, -70) = -135$ độ: chỉ sang trái và lên trên, về phía góc trên trái sáng (100). Cạnh chạy theo đường chéo vuông góc với hướng đó.

**Câu 3.** Vì sao ảnh $G_x$ lại làm hiện các đường **dọc**, chứ không phải đường ngang?

> [!solution] Gợi ý trả lời
> $G_x$ so mỗi điểm với điểm bên phải nó, tức đo thay đổi theo chiều ngang. Đi ngang qua một đường dọc thì độ sáng nhảy, nên $G_x$ lớn. Đi ngang dọc theo một đường ngang thì độ sáng gần như không đổi, nên $G_x$ gần 0.

**Câu 4.** Tách cạnh có phải là phân vùng ảnh không? Trả lời như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> Không. Tách cạnh cho ra các điểm có độ sáng thay đổi mạnh; chúng thường đứt quãng, có điểm do nhiễu, và chưa cho biết điểm nào thuộc vật nào. Phân vùng chia cả ảnh thành các vùng, mỗi điểm thuộc đúng một vùng. Cạnh có thể giúp phân vùng, nhưng phải xử lý thêm, như nối các đoạn đứt và khép kín đường bao. Bài [Phân vùng ảnh](/#/lesson/xla-12) nói về các cách phân vùng.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 6.1 và 6.1.1, tr.177-181: công thức (6.1)-(6.8), (6.21); quy ước tọa độ tr.52.
> - NumPy, tài liệu hàm `arctan2`.
