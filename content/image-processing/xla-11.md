---
id: xla-11
title: Tách cạnh
format: lecture
---

Nhìn một bức ảnh, mắt ta bám ngay vào đường viền: mép bàn, bóng người, chân trời. Những chỗ đó là nơi độ sáng thay đổi đột ngột từ điểm này sang điểm bên cạnh. Gọi chúng là **cạnh** (*edge*). Tìm được cạnh thì ảnh 65 536 con số rút lại thành vài nghìn điểm nằm trên đường viền, đủ để đo kích thước, đếm vật hay so hình dạng. Đây là bước mở đầu của chương 6, trích rút đặc trưng (tr.177-187).

Bài này đi theo một câu hỏi duy nhất: **đo "độ đột ngột" bằng cách nào?** Câu trả lời là đạo hàm, và cửa sổ trượt trong bài Cửa sổ trượt là công cụ để tính nó.

## Cạnh là chỗ đạo hàm lớn

Xét một hàng ảnh đi từ vùng tối sang vùng sáng: 10, 10, 10, 50, 50. Hiệu giữa hai điểm liên tiếp là 0, 0, 40, 0. Số 40 nằm đúng chỗ chuyển sáng tối. Hiệu hai điểm liền nhau chính là đạo hàm rời rạc (6.4)-(6.5), tr.179:

$$
\frac{\partial f}{\partial x} \approx f(x+1, y) - f(x, y)
$$

Ảnh là hàm hai biến nên có hai đạo hàm. Gom chúng thành một vectơ gọi là **gradient** (6.6):

$$
\nabla f = \begin{bmatrix} G_x \\ G_y \end{bmatrix}
$$

Vectơ này chỉ về phía ảnh sáng lên nhanh nhất. Độ dài của nó cho biết cạnh mạnh hay yếu (6.7), góc của nó cho biết hướng (6.8):

$$
M = \sqrt{G_x^2 + G_y^2}, \qquad \alpha = \tan^{-1}\frac{G_y}{G_x}
$$

Hướng của cạnh vuông góc với gradient: gradient chỉ từ tối sang sáng, còn đường viền chạy dọc ranh giới giữa hai vùng.

Việc còn lại là chọn cửa sổ để tính $G_x$, $G_y$. Mỗi cửa sổ dưới đây đặt lên ảnh bằng phép tương quan như trong bài Cửa sổ trượt: nhân từng ô của cửa sổ với điểm ảnh nằm dưới nó rồi cộng lại. Ký hiệu $z_1, \dots, z_9$ là chín điểm của vùng 3 × 3 đánh số từ trái sang phải, từ trên xuống dưới, $z_5$ ở tâm (Hình 6.2, tr.179).

## Tính tay trên một ảnh nhỏ

Ảnh 4 × 5 dưới đây có một cạnh gãy khúc giữa vùng tối 10 và vùng sáng 50:

```output
    10   10   10   50   50
    10   10   10   50   50
    10   10   50   50   50
    10   10   50   50   50
```

Lấy vùng 3 × 3 quanh điểm ở hàng thứ hai, cột thứ ba (đếm từ 1):

$$
\begin{bmatrix} z_1 & z_2 & z_3 \\ z_4 & z_5 & z_6 \\ z_7 & z_8 & z_9 \end{bmatrix} = \begin{bmatrix} 10 & 10 & 50 \\ 10 & 10 & 50 \\ 10 & 50 & 50 \end{bmatrix}
$$

### Roberts: hai điểm chéo

Cách đơn giản nhất (tr.180) lấy hiệu theo hai đường chéo, cửa sổ chỉ 2 × 2:

$$
R_x = \begin{bmatrix} -1 & 0 \\ 0 & 1 \end{bmatrix}, \qquad R_y = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}
$$

tức là $G_x = z_9 - z_5 = 50 - 10 = 40$ và $G_y = z_8 - z_6 = 50 - 50 = 0$. Cửa sổ 2 × 2 không có ô ở giữa, nên kết quả thực ra thuộc về điểm nằm giữa bốn ô. Giáo trình gọi đây là chỗ khó cài đặt của Roberts.

### Prewitt: hiệu hai cột, cộng ba hàng

Prewitt (6.15)-(6.16) lấy cột phải trừ cột trái để có $G_x$, hàng dưới trừ hàng trên để có $G_y$:

$$
P_x = \begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}, \qquad P_y = \begin{bmatrix} -1 & -1 & -1 \\ 0 & 0 & 0 \\ 1 & 1 & 1 \end{bmatrix}
$$

$G_x = (z_3 + z_6 + z_9) - (z_1 + z_4 + z_7) = 150 - 30 = 120$, $G_y = (z_7 + z_8 + z_9) - (z_1 + z_2 + z_3) = 110 - 70 = 40$.

### Sobel: hàng giữa nặng gấp đôi

Sobel (6.19)-(6.20) giống Prewitt nhưng cho hàng hoặc cột đi qua tâm trọng số 2:

$$
S_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad S_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}
$$

$G_x = (50 + 2 \cdot 50 + 50) - (10 + 2 \cdot 10 + 10) = 200 - 40 = 160$ và $G_y = (10 + 2 \cdot 50 + 50) - (10 + 2 \cdot 10 + 50) = 160 - 80 = 80$. Từ đó:

```output
  độ lớn (6.7) = 178.89  xấp xỉ (6.21) = 240  hướng = 26.57 độ
```

Gradient chỉ sang phải và hơi chếch xuống, đúng là phía vùng sáng. Cạnh ở đây chạy chéo, vì ranh giới gãy từ cột thứ tư sang cột thứ ba.

Căn bậc hai tốn phép tính, nên giáo trình cho cách xấp xỉ (6.21): $M \approx \lvert G_x \rvert + \lvert G_y \rvert$. Ở đây nó cho 240 thay vì 178,89. Sai số không nhỏ, và nó phụ thuộc hướng: cạnh thẳng đứng ($G_y = 0$) thì hai cách bằng nhau, cạnh chéo 45 độ thì cách xấp xỉ lớn hơn $\sqrt{2}$ lần. Đây là ý "không đẳng hướng" mà giáo trình nhắc tới. Khi so với một ngưỡng, cạnh chéo sẽ dễ được chọn hơn cạnh thẳng.

Chạy cả ba cửa sổ trên toàn ảnh nhỏ, chỉ tính ở những điểm mà cả cửa sổ nằm trong ảnh, ta được:

```output
sobel: Gx
    40  160  120
   120  160   40
sobel: Gy
    40   80   40
    40   80   40
```

Ở cột bên trái và bên phải của vùng tính, giá trị nhỏ hơn: đó là những điểm chỉ chạm mép cạnh. Ở giữa, $G_x = 160$ là cực đại theo chiều ngang. Ghi nhớ điều này cho bước "làm mảnh cạnh" của Canny phía dưới.

```snippet
hand
```

> [!book] Đối chiếu giáo trình
> Ở tr.180-181, công thức (6.13) và (6.17) viết $G_x$ là **hàng dưới trừ hàng trên**, tức coi trục $x$ chạy theo chiều hàng của ma trận. Nhưng cửa sổ in ngay sau đó, $P_x$ (6.15) và $S_x$ (6.19), lại là **cột phải trừ cột trái**. Hai chỗ đổi vai trò $x$ và $y$ cho nhau. Độ lớn $M$ không đổi, chỉ góc $\alpha$ đổi thành phần bù của nó. Bài này theo các cửa sổ in trong sách, cũng là quy ước của OpenCV. Khi làm bài thi, nên hỏi giảng viên lấy quy ước nào trước khi ghi hướng gradient.

## Vì sao cửa sổ 3 × 3 chịu nhiễu tốt hơn

Ảnh thật luôn có nhiễu: mỗi điểm lệch ngẫu nhiên một chút quanh giá trị đúng. Đạo hàm khuếch đại sự lệch đó, vì nó chỉ nhìn vào hiệu giữa các điểm gần nhau.

Thử một phép đo cụ thể. Cho ảnh là một dốc đều, mỗi cột sáng hơn cột trước 1 mức, cộng nhiễu độc lập có độ lệch chuẩn $\sigma = 1$. Cửa sổ nào đáp ứng mạnh với cái dốc mà ít bị nhiễu lay?

- Hiệu hai điểm $[-1, 1]$: dốc cho 1. Nhiễu là hiệu của hai số ngẫu nhiên, độ lệch chuẩn $\sqrt{1^2 + 1^2} = \sqrt{2}$.
- Prewitt: mỗi hàng cho $f(x+1) - f(x-1) = 2$, ba hàng cộng lại được 6. Nhiễu có sáu ô hệ số $\pm 1$, độ lệch chuẩn $\sqrt{6}$.
- Sobel: $2 + 4 + 2 = 8$. Nhiễu có độ lệch chuẩn $\sqrt{1 + 4 + 1 + 1 + 4 + 1} = \sqrt{12}$.

```output
hiệu hai điểm  đáp ứng với dốc = 1, độ lệch chuẩn do nhiễu = 1.4142, tỷ số = 0.7071
Prewitt Gx     đáp ứng với dốc = 6, độ lệch chuẩn do nhiễu = 2.4495, tỷ số = 2.4495
Sobel Gx       đáp ứng với dốc = 8, độ lệch chuẩn do nhiễu = 3.4641, tỷ số = 2.3094
```

Tỷ số tín hiệu trên nhiễu của Prewitt và Sobel đều gấp hơn ba lần hiệu hai điểm. Lý do: cửa sổ 3 × 3 vừa lấy hiệu cách nhau hai điểm (dốc lớn gấp đôi) vừa cộng ba hàng, mà cộng nhiều số ngẫu nhiên độc lập thì chúng triệt tiêu bớt nhau. Đó là ý "làm mượt" mà giáo trình nói tới ở tr.181.

Một điều thú vị: theo đúng phép đo này, Prewitt còn nhỉnh hơn Sobel một chút. Trọng số 2 của Sobel không nhằm thắng ở con số này mà để điểm nằm thẳng hàng với tâm được tin hơn hai điểm ở góc, đúng như giáo trình giải thích.

Mọi cửa sổ trong bài đều có tổng hệ số bằng 0. Vì vậy vùng có độ sáng đều cho kết quả 0, dù độ sáng đó là bao nhiêu (tr.181).

```snippet
noise
```

## Tách cạnh compa: tám hướng

Thay vì tính hai thành phần rồi ghép lại, phương pháp compa (tr.184-185) đặt tám cửa sổ lên cùng một điểm, mỗi cửa sổ nhạy với một hướng, cách nhau 45 độ. Cửa sổ cho kết quả lớn nhất quyết định cả độ lớn lẫn hướng (6.24):

$$
|G| = \max_i |G_i|
$$

Tám cửa sổ được dựng từ Sobel bằng cách xoay vòng ngoài của nó đi một ô mỗi lần. Với vùng 3 × 3 ở trên:

```output
S0: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]  ->  80
S1: [[-2, -1, 0], [-1, 0, 1], [0, 1, 2]]  ->  160
S2: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]  ->  160
S3: [[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]  ->  80
S4: [[1, 2, 1], [0, 0, 0], [-1, -2, -1]]  ->  -80
S5: [[2, 1, 0], [1, 0, -1], [0, -1, -2]]  ->  -160
S6: [[1, 0, -1], [2, 0, -2], [1, 0, -1]]  ->  -160
S7: [[0, -1, -2], [1, 0, -1], [2, 1, 0]]  ->  -80
```

Hai điều đáng để ý. Thứ nhất, $S_4$ đến $S_7$ chỉ là $S_0$ đến $S_3$ đổi dấu, nên thực ra chỉ cần tính bốn lần. Thứ hai, $S_1$ và $S_2$ hòa nhau ở 160. Gradient thật có góc 26,57 độ, nằm giữa 0 và 45 độ, nên compa chỉ có thể làm tròn về một trong hai hướng gần nhất. Đó là giới hạn tám hướng mà giáo trình nhắc tới.

```snippet
compass
```

> [!book] Đối chiếu giáo trình
> Trong (6.25), tr.185, ba cửa sổ $S_5$, $S_6$, $S_7$ được in giống hệt nhau. Theo cách xoay vòng mà chính giáo trình mô tả, $S_6$ phải là $S_2$ đổi dấu và $S_7$ là $S_3$ đổi dấu, như bảng trên. Công thức (6.24) lại đánh số $i = 1, \dots, 8$ trong khi các cửa sổ được đánh từ $S_0$ đến $S_7$. Ngoài ra, giáo trình còn cho Prewitt và Sobel chéo (6.22)-(6.23) ở tr.183; Sobel chéo chính là $S_1$ và $S_3$ ở đây.

## Laplace: đạo hàm bậc hai

Đạo hàm bậc nhất lớn ở cả một dải quanh cạnh. Đạo hàm bậc hai thì đổi dấu đúng ở giữa dải đó. Toán tử Laplace (6.26) cộng hai đạo hàm bậc hai:

$$
\nabla^2 f = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2}
$$

Với cửa sổ 3 × 3, đạo hàm bậc hai theo một chiều là $f(x+1) - 2f(x) + f(x-1)$. Cộng hai chiều rồi đổi dấu, ta được (6.27): bốn lần điểm giữa trừ bốn láng giềng trên, dưới, trái, phải. Thêm cả bốn láng giềng chéo thì được (6.29): tám lần điểm giữa trừ tám láng giềng.

$$
L_4 = \begin{bmatrix} 0 & -1 & 0 \\ -1 & 4 & -1 \\ 0 & -1 & 0 \end{bmatrix}, \qquad L_8 = \begin{bmatrix} -1 & -1 & -1 \\ -1 & 8 & -1 \\ -1 & -1 & -1 \end{bmatrix}
$$

Ý nghĩa rất trực quan: Laplace đo xem điểm giữa sáng hơn hay tối hơn **trung bình** của láng giềng. Vùng đều hoặc dốc đều cho 0. Điểm nằm ngay mép phía tối của cạnh cho số âm, điểm ở mép phía sáng cho số dương.

Giáo trình (tr.186) chỉ ra ba điểm yếu: đạo hàm bậc hai nhạy nhiễu hơn bậc nhất, nó tạo ra những cạnh đôi (một âm một dương) và nó không cho biết hướng cạnh. Điểm thứ nhất thấy rõ trên ảnh camera. Chọn ngưỡng bằng 20% giá trị lớn nhất rồi đếm số điểm vượt ngưỡng:

```output
ảnh gốc: Sobel 7.89% điểm là cạnh, Laplace 8 láng giềng 5.66%
thêm nhiễu sigma = 10: Sobel 7.87% điểm là cạnh, Laplace 8 láng giềng 10.24%
```

Thêm nhiễu, Sobel gần như không đổi, còn Laplace gần gấp đôi số điểm. Số điểm tăng thêm đó không phải cạnh mà là các hạt nhiễu.

```snippet
camera
```

> [!book] Đối chiếu giáo trình
> Cả (6.28) và (6.30) ở tr.185 đều được đặt tên $L_4$, dù cửa sổ thứ hai dùng tám láng giềng. Bài này gọi chúng là Laplace 4 láng giềng và Laplace 8 láng giềng để khỏi lẫn.

## Canny: năm bước

Sobel cho một dải điểm sáng dày vài điểm ảnh quanh mỗi cạnh, còn lẫn những chấm nhiễu. Ta muốn đường cạnh mảnh đúng một điểm, liền mạch, không chấm vụn. Phương pháp Canny (1986) làm việc đó qua năm bước (tr.186-187):

1. **Làm mượt** bằng bộ lọc Gaussian, $\sigma = 1{,}4$, để giảm nhiễu trước khi lấy đạo hàm.
2. **Tính gradient** bằng Sobel: độ lớn $M$ và hướng $\alpha$ ở mỗi điểm.
3. **Giữ cực đại theo hướng gradient** (*non-maximum suppression*). Làm tròn $\alpha$ về bội của 45 độ, rồi so $M$ của điểm đang xét với hai láng giềng nằm trước và sau nó theo hướng đó. Nếu nó không lớn nhất thì bỏ. Dải cạnh dày còn lại một đường mảnh nằm ở đỉnh của dải.
4. **Ngưỡng kép**. Điểm có $M$ trên ngưỡng cao là **cạnh mạnh**. Điểm nằm giữa hai ngưỡng là **cạnh yếu**. Điểm dưới ngưỡng thấp bị bỏ.
5. **Nối cạnh**. Cạnh mạnh được giữ. Cạnh yếu chỉ được giữ khi nó nối được với một cạnh mạnh.

Bước 3 chính là nhận xét về hàng $G_x$ = 40, 160, 120 ở phần tính tay: điểm có 160 lớn hơn cả hai láng giềng ngang nên được giữ, hai điểm bên cạnh bị bỏ. Bước 5 là chỗ hai ngưỡng phát huy tác dụng. Một ngưỡng duy nhất buộc ta chọn giữa hai cái dở: đặt cao thì đường viền đứt từng khúc, đặt thấp thì nhiễu lọt vào. Với hai ngưỡng, chỉ những điểm thật sự mạnh mới mở đầu được một đường cạnh, còn đường đó được phép đi tiếp qua những đoạn yếu hơn.

Trên ảnh camera, với ngưỡng thấp 60 và ngưỡng cao 150:

```output
ảnh gốc: sau bước 3 còn 23.52% điểm, cạnh mạnh 1767 điểm, cạnh cuối cùng 2599 điểm (3.97%)
thêm nhiễu sigma = 10: sau bước 3 còn 30.67% điểm, cạnh mạnh 1771 điểm, cạnh cuối cùng 2566 điểm (3.92%)
```

Sau bước 3 vẫn còn gần một phần tư số điểm, vì mọi gợn nhỏ trên nền cỏ cũng là một cực đại địa phương. Hai ngưỡng loại gần hết chúng. Bước nối cạnh thêm khoảng 800 điểm yếu vào 1767 điểm mạnh, lấp các chỗ đứt. Khi thêm nhiễu, số điểm qua bước 3 tăng rõ, nhưng kết quả cuối cùng gần như giữ nguyên: bộ lọc Gaussian và ngưỡng kép đã làm đúng việc của chúng.

```snippet
canny
```

> [!book] Đối chiếu giáo trình
> Bước 5 ở tr.187 viết rằng điểm cạnh yếu được giữ "khi và chỉ khi nó nằm cạnh một điểm cạnh mạnh". Đọc theo nghĩa hẹp thì chỉ xét tám láng giềng trực tiếp. Cách cài đặt thông dụng, và cũng là cách dùng trong bài này, đi tiếp theo chuỗi: điểm yếu nối được với điểm mạnh qua các điểm yếu khác cũng được giữ. Nếu đề thi yêu cầu làm tay trên ma trận nhỏ, nên hỏi giảng viên muốn cách nào.

## Thử với ảnh thật

Đổi phương pháp và mức nhiễu để tự thấy những điều vừa nói. Vài thứ nên thử:

- Sobel, rồi Laplace 8, cùng ngưỡng 20%, lần lượt không nhiễu và $\sigma = 20$. Với Laplace, hạt nhiễu phủ kín cả ảnh, còn Sobel vẫn giữ được đường viền.
- Roberts so với Sobel ở $\sigma = 10$: cửa sổ 2 × 2 không có hàng nào để lấy trung bình.
- Canny: kéo ngưỡng cao lên 300 rồi để ngưỡng thấp ở 60 và ở 200. Với ngưỡng thấp sát ngưỡng cao, đường viền đứt thành từng khúc và chân máy ảnh gần như biến mất.

```sim
edge-detect op=sobel
```

## Tự làm trên giấy

Các đáp án được kiểm tra bằng file ví dụ của bài.

**Bài 1** (bài tập 6.1, tr.199). Nêu nguyên lý của bộ lọc tách cạnh Laplace và áp dụng cửa sổ Laplace 3 × 3 cho ảnh

$$
I = \begin{bmatrix} 2 & 2 & 1 & 1 \\ 3 & 3 & 2 & 2 \\ 4 & 3 & 3 & 2 \\ 4 & 4 & 4 & 1 \end{bmatrix}
$$

> [!solution] Lời giải
> Nguyên lý: Laplace là tổng hai đạo hàm bậc hai. Cửa sổ của nó so điểm giữa với trung bình láng giềng: bằng 0 ở vùng đều hoặc dốc đều, khác 0 quanh chỗ độ sáng đổi hướng, tức quanh cạnh.
>
> Đề không nói xử lý biên thế nào, nên trước hết tính bốn điểm bên trong, nơi cả cửa sổ nằm trong ảnh. Với $L_4$, điểm hàng 2 cột 2 (giá trị 3): $4 \cdot 3 - (2 + 3 + 2 + 3) = 12 - 10 = 2$. Tương tự cho ba điểm còn lại:
>
> $$
> L_4:\ \begin{bmatrix} 2 & -1 \\ -2 & 1 \end{bmatrix}, \qquad L_8:\ \begin{bmatrix} 4 & -1 \\ -3 & 3 \end{bmatrix}
> $$
>
> Ví dụ $L_8$ ở hàng 3 cột 2: $8 \cdot 3 - (3 + 3 + 2 + 4 + 3 + 4 + 4 + 4) = 24 - 27 = -3$.
>
> Nếu muốn ảnh ra cùng cỡ 4 × 4, phải chọn cách xử lý biên. Lặp lại giá trị biên, $L_4$ cho hàng đầu là $-1, 0, -2, -1$. Coi ngoài ảnh bằng 0 thì hàng đầu là $3, 2, -1, 1$: các số ở mép phình lên vì láng giềng 0 bị coi như một cạnh giả. Hãy ghi rõ cách bạn chọn trong bài làm.

**Bài 2.** Cho vùng 3 × 3 sau. Tính $G_x$, $G_y$ bằng Sobel, độ lớn theo (6.7) và theo (6.21), hướng gradient, và Laplace 4 láng giềng tại tâm.

$$
\begin{bmatrix} 20 & 20 & 20 \\ 20 & 20 & 80 \\ 20 & 80 & 80 \end{bmatrix}
$$

> [!solution] Lời giải
> $G_x = (20 + 160 + 80) - (20 + 40 + 20) = 180$, $G_y = (20 + 160 + 80) - (20 + 40 + 20) = 180$.
>
> $M = \sqrt{180^2 + 180^2} = 180\sqrt{2} \approx 254{,}56$. Xấp xỉ (6.21) cho $360$, lớn hơn $\sqrt{2}$ lần, vì đây là cạnh chéo. Hướng gradient $45°$: chỉ xuống dưới và sang phải, về phía góc sáng.
>
> Laplace: $4 \cdot 20 - (20 + 20 + 80 + 80) = -120$. Số âm: điểm giữa tối hơn trung bình láng giềng, nó nằm ở phía tối của cạnh.

**Bài 3.** Ở bước 3 của Canny, độ lớn gradient quanh một điểm là

$$
\begin{bmatrix} 30 & 50 & 40 \\ 60 & 90 & 70 \\ 20 & 80 & 100 \end{bmatrix}
$$

Điểm giữa (90) được giữ hay bị bỏ nếu hướng gradient là 0°, 45° (chếch xuống bên phải), 90°? Với ngưỡng thấp 40 và ngưỡng cao 80, nếu được giữ thì nó là cạnh mạnh hay yếu?

> [!solution] Lời giải
> 0°: so với hai láng giềng trái phải 60 và 70, 90 lớn nhất, **giữ**. 45°: so với 100 (dưới phải) và 30 (trên trái), 90 < 100, **bỏ**. 90°: so với 80 (dưới) và 50 (trên), **giữ**.
>
> Khi được giữ, $90 \ge 80$ nên nó là cạnh mạnh và chắc chắn có mặt trong kết quả.

```snippet
check
```

## Điều cần mang theo

- Cạnh là chỗ gradient lớn. $M = \sqrt{G_x^2 + G_y^2}$ là độ mạnh, $\alpha$ là hướng, cạnh vuông góc với gradient.
- Roberts dùng hiệu chéo 2 × 2, Prewitt và Sobel dùng 3 × 3: lấy hiệu hai cột (hoặc hai hàng) và cộng ba hàng, nên chịu nhiễu tốt hơn nhiều. Tổng hệ số bằng 0, vùng đều cho 0.
- $\lvert G_x \rvert + \lvert G_y \rvert$ rẻ hơn nhưng phụ thuộc hướng. Compa thử tám hướng và lấy lớn nhất.
- Laplace là đạo hàm bậc hai: không cho hướng và rất nhạy nhiễu.
- Canny: làm mượt, gradient, giữ cực đại theo hướng, ngưỡng kép, nối cạnh yếu vào cạnh mạnh.
