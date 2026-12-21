---
id: xla-40
title: Roberts, Prewitt và Sobel
format: lecture
---

Bài [Cạnh và gradient](/#/lesson/xla-39) tính gradient bằng hiệu của hai điểm kề nhau. Cách đó đúng về ý tưởng nhưng dễ bị nhiễu đánh lừa: chỉ cần một điểm lệch là có một "cạnh". Ba toán tử trong bài này cùng tính $G_x$, $G_y$, nhưng dùng nhiều điểm hơn.

```figure
cols: 3
/images/xla/fig/c6-mag-roberts.png | Roberts (2 × 2)
/images/xla/fig/c6-mag-prewitt.png | Prewitt (3 × 3)
/images/xla/fig/c6-mag-sobel.png | Sobel (3 × 3)
caption: Độ lớn gradient của cùng ảnh camera. Mỗi ảnh được giãn sao cho 99,5% điểm nằm trong 0..255, vì ba toán tử cho độ lớn ở ba thang khác nhau. Roberts cho nét mảnh nhưng vân cỏ lấm tấm hơn. Prewitt và Sobel cho nét dày hơn và gần như giống nhau.
```

## Đặt tên chín điểm

Giáo trình đánh số vùng 3 × 3 quanh điểm đang xét là $z_1$ đến $z_9$, theo từng hàng (Hình 6.2, tr.179). Điểm đang xét là $z_5$. Cả bài dùng một vùng có cạnh chéo làm ví dụ:

```matrix
[Ký hiệu (Hình 6.2)]
z1 z2 z3
z4 *z5 z6
z7 z8 z9
[Vùng ví dụ | shade=110]
10 10 60
10 *60 110
60 110 110
caption: Tối ở góc trên trái, sáng ở góc dưới phải. Cạnh chạy theo đường chéo từ góc dưới trái lên góc trên phải.
```

## Roberts: hai đường chéo

Toán tử Roberts lấy hiệu theo **hai đường chéo** của khối 2 × 2 có $z_5$ ở góc trên trái (công thức (6.9)-(6.12), tr.180):

$$
G_x = z_9 - z_5, \qquad G_y = z_8 - z_6
$$

```matrix
[R_x (6.11)]
-1 0
0 1
[R_y (6.12)]
0 -1
1 0
```

Trên vùng ví dụ: $G_x = 110 - 60 = 50$ và $G_y = 110 - 110 = 0$. Độ lớn là 50.

Roberts gọn nhất, nhưng giáo trình chỉ ra nhược điểm: cửa sổ 2 × 2 **không có tâm rõ ràng**, nên kết quả lệch nửa điểm ảnh, khó cài đặt cho khớp. Hơn nữa nó chỉ dùng hai điểm cho mỗi hướng, nên nhạy với nhiễu, như sẽ thấy ở dưới.

## Prewitt: ba hiệu cộng lại

Dùng cửa sổ 3 × 3, lấy cột phải trừ cột trái và hàng dưới trừ hàng trên (công thức (6.13)-(6.16), tr.180):

```matrix
[P_x: cột 3 trừ cột 1]
-1 0 1
-1 0 1
-1 0 1
[P_y: hàng 3 trừ hàng 1]
-1 -1 -1
0 0 0
1 1 1
```

$$
G_x = (z_3 + z_6 + z_9) - (z_1 + z_4 + z_7), \qquad
G_y = (z_7 + z_8 + z_9) - (z_1 + z_2 + z_3)
$$

Trên vùng ví dụ: $G_x = (60 + 110 + 110) - (10 + 10 + 60) = 280 - 80 = 200$, và $G_y$ cũng bằng 200 vì vùng đối xứng qua đường chéo chính.

Ý nghĩa: $P_x$ là **ba** đạo hàm ngang ở ba hàng, cộng lại. Lấy tổng dọc theo cạnh cũng là lấy trung bình dọc theo cạnh, nên nhiễu ngẫu nhiên ở từng điểm bị bù trừ bớt.

> [!book] Đối chiếu giáo trình
> Ở tr.180, công thức (6.13) gọi hiệu "hàng 3 trừ hàng 1" là $G_x$, nhưng cửa sổ $P_x$ (6.15) ngay sau lại là hiệu "cột 3 trừ cột 1". Tương tự với Sobel (6.17) và (6.19). Lời giải thích của công thức coi $x$ là hàng như Hình 3.1, còn các cửa sổ coi $x$ là cột như tr.52. Bài này theo các cửa sổ và tr.52: $G_x$ là hiệu theo cột, đo thay đổi theo chiều ngang. Độ lớn gradient không đổi dù gọi tên thế nào; chỉ có hướng $\alpha$ bị đổi. Khi làm bài trên lớp, hãy ghi rõ mình dùng quy ước nào.

## Sobel: hàng giữa nặng gấp đôi

Sobel giống Prewitt nhưng hàng (hoặc cột) đi qua tâm được nhân 2 (công thức (6.17)-(6.20), tr.181):

```matrix
[S_x (6.19)]
-1 0 1
-2 0 2
-1 0 1
[S_y (6.20)]
-1 -2 -1
0 0 0
1 2 1
```

$$
G_x = (z_3 + 2z_6 + z_9) - (z_1 + 2z_4 + z_7), \qquad
G_y = (z_7 + 2z_8 + z_9) - (z_1 + 2z_2 + z_3)
$$

Giáo trình giải thích trọng số 2: vừa làm mượt ảnh, vừa coi điểm gần tâm quan trọng hơn. Nhìn kỹ, cột của $S_x$ là $[1, 2, 1]$, chính là cửa sổ làm mượt có trọng số trong bài [Làm mượt: lọc trung bình và lọc Gaussian](/#/lesson/xla-26). Sobel là "làm mượt theo dọc cạnh, rồi lấy đạo hàm ngang cạnh".

Trên vùng ví dụ: $G_x = (60 + 2 \cdot 110 + 110) - (10 + 2 \cdot 10 + 60) = 390 - 90 = 300$, $G_y = 300$.

## So ba toán tử trên cùng vùng

```output
Roberts  Gx =    50, Gy =     0, độ lớn  50.00
Prewitt  Gx =   200, Gy =   200, độ lớn 282.84
Sobel    Gx =   300, Gy =   300, độ lớn 424.26
```

Hai điều cần để ý.

**Độ lớn ở ba thang khác nhau.** Cùng một bậc thang cao 160:

```output
Prewitt: Gx trên hàng giữa = [0, 0, 0, 480, 480, 0, 0, 0]
Sobel: Gx trên hàng giữa = [0, 0, 0, 640, 640, 0, 0, 0]
Roberts: Gx trên hàng giữa = [0, 0, 0, 160, 0, 0, 0]
```

Prewitt cộng 3 hiệu nên ra $3 \cdot 160$; Sobel có trọng số $1 + 2 + 1 = 4$ nên ra $4 \cdot 160$. Vì vậy **ngưỡng phải chọn riêng cho từng toán tử**. Một ngưỡng hợp với Roberts sẽ khiến Sobel coi gần như mọi thứ là cạnh. Có tài liệu chia Prewitt cho 3 và Sobel cho 4 (hoặc cho 6 và 8) để đưa về cùng thang; bản đồ cạnh không đổi nếu ngưỡng cũng được chia theo.

**Tổng hệ số bằng 0.** Giáo trình nhấn mạnh (tr.181): tổng các hệ số của mọi cửa sổ trên đều bằng 0, nên vùng phẳng cho kết quả 0, như đạo hàm của một hằng số.

```output
tổng hệ số Sobel x: 0 | trên vùng phẳng 120: 0.0
```

## Gx và Gy trên ảnh

```figure
cols: 2
/images/xla/fig/c6-sobel-gx.png | Sobel Gx
/images/xla/fig/c6-sobel-gy.png | Sobel Gy
caption: Xám giữa là 0, sáng là dương, tối là âm. Chân máy hiện rõ trong Gx, đường chân trời hiện rõ trong Gy. Viền áo bên trái tối trong Gx vì đi sang phải thì từ nền sáng vào áo tối.
```

## Khi ảnh có nhiễu

Cộng nhiễu Gaussian độ lệch 20 rồi giữ các điểm có độ lớn từ 25% độ lớn lớn nhất của từng toán tử:

```figure
cols: 4
/images/xla/fig/c6-noisy.png | Ảnh nhiễu
/images/xla/fig/c6-noisy-roberts.png | Roberts
/images/xla/fig/c6-noisy-prewitt.png | Prewitt
/images/xla/fig/c6-noisy-sobel.png | Sobel
caption: Roberts biến nhiều hạt nhiễu thành điểm cạnh rải rác khắp ảnh. Prewitt và Sobel cho đường viền gần như sạch.
```

```output
Roberts  ngưỡng 25% độ lớn lớn nhất:  4.6% vùng trời thành cạnh giả
Prewitt  ngưỡng 25% độ lớn lớn nhất:  0.0% vùng trời thành cạnh giả
Sobel    ngưỡng 25% độ lớn lớn nhất:  0.0% vùng trời thành cạnh giả
```

Đây chính là cái lợi của việc cộng nhiều hiệu dọc theo cạnh. Prewitt và Sobel là hai cửa sổ được dùng nhiều nhất để tính gradient (tr.181).

## Thử trên ảnh

Đổi toán tử, thêm nhiễu và kéo ngưỡng. Để ý ngưỡng ở đây tính theo phần trăm độ lớn lớn nhất, nên ba toán tử so được với nhau.

```sim
edge-detect op=sobel
```

## Trong OpenCV

`cv2.Sobel(anh, cv2.CV_64F, 1, 0, ksize=3)` tính đạo hàm theo $x$ (ngang) bằng đúng cửa sổ $S_x$. Phải dùng kiểu số thực hoặc số nguyên có dấu như `CV_64F`, `CV_16S`: với `uint8`, mọi giá trị âm bị chặn về 0 và mất một nửa số cạnh. Như `cv2.blur`, mép ảnh mặc định được xử lý bằng phản xạ.

```output
cv2.Sobel(ảnh, CV_64F, 1, 0) giống cửa sổ Sx (6.19): True
```

## Tự kiểm tra

**Câu 1.** Vùng 3 × 3 là $[20, 20, 20;\ 20, 20, 200;\ 20, 200, 200]$. Tính $G_x$, $G_y$ và độ lớn tại tâm bằng Roberts, Prewitt và Sobel.

> [!hint] Gợi ý
> Đặt tên $z_1$ đến $z_9$ theo hàng. Roberts: $z_9 - z_5$ và $z_8 - z_6$. Prewitt, Sobel: cột 3 trừ cột 1 cho $G_x$, hàng 3 trừ hàng 1 cho $G_y$.

> [!solution] Lời giải
> $z_1 = z_2 = z_3 = z_4 = z_5 = z_7 = 20$, $z_6 = z_8 = z_9 = 200$.
>
> - Roberts: $G_x = z_9 - z_5 = 180$, $G_y = z_8 - z_6 = 0$, độ lớn 180.
> - Prewitt: $G_x = (20 + 200 + 200) - (20 + 20 + 20) = 360$, $G_y = (20 + 200 + 200) - (20 + 20 + 20) = 360$, độ lớn $360\sqrt 2 \approx 509{,}12$.
> - Sobel: $G_x = (20 + 400 + 200) - (20 + 40 + 20) = 540$, $G_y = 540$, độ lớn $540\sqrt 2 \approx 763{,}68$.
>
> ```output
> Roberts  Gx =   180, Gy =     0, độ lớn 180.00
> Prewitt  Gx =   360, Gy =   360, độ lớn 509.12
> Sobel    Gx =   540, Gy =   540, độ lớn 763.68
> ```

**Câu 2.** Vì sao Sobel nhân 2 ở hàng (cột) giữa? Trả lời như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> Để vừa làm mượt vừa coi điểm gần tâm quan trọng hơn. Cột $[1, 2, 1]$ của $S_x$ là một cửa sổ làm mượt có trọng số theo chiều dọc, nên Sobel bớt nhạy nhiễu hơn Prewitt mà vẫn giữ cạnh rõ.

**Câu 3.** Một cạnh dọc có bậc cao 30. Dùng chung ngưỡng 100 cho Prewitt và Sobel thì toán tử nào giữ được cạnh này?

> [!solution] Lời giải
> Prewitt cho $3 \cdot 30 = 90 < 100$: bỏ sót. Sobel cho $4 \cdot 30 = 120 \ge 100$: giữ được. Kết quả khác nhau không phải vì Sobel "tốt hơn" mà vì hai toán tử ở hai thang khác nhau, nên không được dùng chung một ngưỡng tuyệt đối.

**Câu 4.** Vì sao Roberts dễ bị nhiễu đánh lừa hơn Sobel?

> [!solution] Gợi ý trả lời
> Mỗi đạo hàm của Roberts chỉ dùng hai điểm, nên một điểm nhiễu là đủ tạo ra hiệu lớn. Sobel cộng ba hiệu (có trọng số) dọc theo cạnh, tức lấy trung bình trước, nên nhiễu ngẫu nhiên bị bù trừ bớt còn cạnh thật thì cộng dồn.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 6.1.1, tr.179-183: Hình 6.2, công thức (6.9)-(6.21), Hình 6.3.
> - OpenCV, tài liệu hàm `Sobel`.
