---
id: xla-04
title: Cửa sổ trượt
format: lecture
---

Nhìn riêng một điểm ảnh có giá trị 6, ta chưa biết gì nhiều. Nếu xung quanh nó toàn số 6 thì đó là một vùng phẳng. Nếu bên trái là 1 còn bên phải là 6 thì đó có thể là một đường biên. Nếu xung quanh toàn số 2 thì nhiều khả năng đó là một hạt nhiễu. Muốn hiểu một điểm ảnh, phải nhìn cả những điểm sát bên nó.

Cửa sổ trượt là cách làm việc đó một cách có hệ thống. Ta đặt một bảng hệ số nhỏ, thường là 3 × 3, lên vùng lân cận của một điểm ảnh, nhân từng cặp số chồng lên nhau rồi cộng lại. Kết quả là giá trị mới của điểm ảnh đó. Sau đó dịch bảng sang điểm kế tiếp và làm lại, cho đến khi đi hết ảnh. Bảng hệ số ấy gọi là **cửa sổ**, tài liệu tiếng Anh gọi là *kernel*, *mask* hoặc *filter*.

Điều đáng nhớ nhất của bài này: cách tính luôn giống nhau, chỉ có các con số trong cửa sổ thay đổi. Đổi con số là đổi tác dụng: làm mờ, dịch ảnh hay làm hiện đường biên.

## Tính tay cho một điểm ảnh

Ta dùng ma trận ảnh 6 × 6 trong bài tập 3.2 của giáo trình (tr.85). Mỗi ô là độ sáng của một điểm ảnh, số càng lớn càng sáng.

$$
I = \begin{bmatrix}
1 & 2 & 1 & 2 & 1 & 1\\
1 & 3 & 3 & 2 & 3 & 1\\
1 & 5 & 6 & 5 & 5 & 1\\
2 & 5 & 7 & 7 & 4 & 2\\
1 & 3 & 3 & 2 & 3 & 1\\
1 & 2 & 1 & 1 & 1 & 2
\end{bmatrix}
$$

Chọn điểm ở hàng 3, cột 3 (đếm từ 1), giá trị 6. Vùng 3 × 3 quanh nó là

$$
\begin{bmatrix} 3 & 3 & 2\\ 5 & \mathbf{6} & 5\\ 5 & 7 & 7 \end{bmatrix}
$$

Cửa sổ trung bình có chín hệ số bằng nhau, mỗi hệ số là $\tfrac{1}{9}$. Nhân chín cặp số rồi cộng lại cũng chính là cộng chín giá trị rồi chia 9:

$$
\frac{3+3+2+5+6+5+5+7+7}{9} = \frac{43}{9} \approx 4{,}78
$$

Điểm sáng 6 bị kéo xuống gần mức chung của hàng xóm. Làm như vậy ở mọi điểm, các chỗ chênh lệch đột ngột sẽ dịu đi, ảnh mờ hơn một chút.

Viết thành công thức, với $f$ là ảnh vào, $g$ là ảnh ra và $w$ là cửa sổ kích thước $(2a+1) \times (2b+1)$:

$$
g(i,j) = \sum_{s=-a}^{a} \sum_{t=-b}^{b} w(s,t)\, f(i+s,\ j+t)
$$

Ở đây $i$ là hàng, $j$ là cột. $s$ và $t$ là độ lệch so với tâm: $w(0,0)$ là hệ số nằm ngay trên điểm đang tính, $w(0,1)$ là hệ số ngay bên phải nó. Với cửa sổ 3 × 3 thì $a = b = 1$, nên mỗi tổng chạy từ $-1$ đến $1$. Giáo trình viết công thức này là (3.2) ở tr.61 với hai biến $x, y$; bài này dùng hàng và cột cho khỏi nhầm hướng trục.

Bấm vào một ô bất kỳ để xem phép tính tại ô đó. Ô sáng hơn là giá trị lớn hơn.

```sim
window-grid kernel=mean border=replicate
```

## Ở mép ảnh thì sao

Thử tính cho góc trên bên trái, giá trị 1. Cửa sổ đặt vào đó sẽ có năm ô thò ra ngoài ảnh, không có giá trị nào để nhân. Giáo trình nêu ba cách xử lý (tr.62):

1. **Không tính ở biên.** Chỉ đặt cửa sổ ở những chỗ nó nằm trọn trong ảnh. Ảnh 6 × 6 cho ra kết quả 4 × 4, nhỏ hơn ảnh gốc.
2. **Chèn 0.** Coi mọi ô bên ngoài có giá trị 0. Góc trên trái khi đó là $(0+0+0+0+1+2+0+1+3)/9 = 7/9 \approx 0{,}78$, tối hơn hẳn mọi điểm quanh đó vì năm số 0 kéo trung bình xuống.
3. **Sao chép điểm gần nhất.** Ô bên ngoài lấy giá trị của điểm ảnh gần nó nhất. Góc trên trái thành $(1+1+2+1+1+2+1+1+3)/9 = 13/9 \approx 1{,}44$, gần với các giá trị xung quanh hơn.

Giáo trình khuyên dùng cách thứ ba, vì các điểm ảnh gần nhau thường có giá trị gần nhau. Một điều nên để ý khi làm bài: cả ba cách cho cùng kết quả ở phần bên trong (4 × 4 ô giữa). Chỉ hàng và cột ngoài cùng là khác nhau.

Quay lại hình phía trên, đổi giữa ba cách xử lý biên và nhìn hàng ngoài cùng thay đổi.

## Đổi con số, đổi tác dụng

Có một quy luật giúp đoán nhanh tác dụng của một cửa sổ: **nhìn tổng các hệ số**. Đặt cửa sổ lên một vùng phẳng, mọi điểm đều bằng $c$, kết quả sẽ là $c$ nhân với tổng hệ số. Tổng bằng 1 thì vùng phẳng giữ nguyên độ sáng. Tổng bằng 0 thì vùng phẳng thành 0, chỉ những chỗ có thay đổi mới còn lại giá trị.

**Cửa sổ đơn vị** (3.6, tr.62) có số 1 ở tâm, còn lại là 0. Kết quả đúng bằng ảnh gốc. Nó không có ích khi dùng riêng, nhưng là viên gạch để ghép các cửa sổ khác.

**Cửa sổ dịch chuyển** (3.7, tr.62) đặt số 1 lệch khỏi tâm, ví dụ ngay bên phải tâm:

$$
w_t = \begin{bmatrix} 0 & 0 & 0\\ 0 & 0 & 1\\ 0 & 0 & 0 \end{bmatrix}
\quad\Rightarrow\quad g(i,j) = f(i,\ j+1)
$$

Mỗi điểm của ảnh ra lấy giá trị của hàng xóm bên phải. Nội dung ảnh vì thế dịch sang **trái** một điểm ảnh. Nhiều bạn đoán ngược thành sang phải, nên hãy thử với một hàng số cụ thể nếu còn phân vân.

**Cửa sổ đạo hàm** (3.8 và 3.9, tr.63) đo mức thay đổi giữa một điểm và hàng xóm của nó:

$$
w_x = \begin{bmatrix} 0 & 0 & 0\\ 0 & -1 & 1\\ 0 & 0 & 0 \end{bmatrix}
\qquad
w_y = \begin{bmatrix} 0 & 0 & 0\\ 0 & -1 & 0\\ 0 & 1 & 0 \end{bmatrix}
$$

$w_x$ lấy điểm bên phải trừ điểm hiện tại, tức là đo thay đổi theo chiều ngang. $w_y$ lấy điểm bên dưới trừ điểm hiện tại, đo thay đổi theo chiều dọc. Tổng hệ số bằng 0, nên vùng phẳng cho ra 0. Áp $w_x$ lên hàng 3 của ma trận $I$, tức hàng $[1, 5, 6, 5, 5, 1]$, dùng cách sao chép biên:

| Cột | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Phép tính | $5-1$ | $6-5$ | $5-6$ | $5-5$ | $1-5$ | $1-1$ |
| Kết quả | 4 | 1 | $-1$ | 0 | $-4$ | 0 |

Giá trị lớn xuất hiện đúng ở hai chỗ nhảy bậc, từ 1 lên 5 và từ 5 xuống 1. Dấu cho biết hướng: dương là sáng dần sang phải, âm là tối dần. Giáo trình còn chỉ ra $w_x = w_t - w_u$ (tr.64): lấy ảnh dịch sang trái trừ đi ảnh gốc. Phép biến đổi bằng cửa sổ là tuyến tính, nên cộng trừ các cửa sổ cũng là cộng trừ các ảnh kết quả.

Ảnh đạo hàm có cả giá trị âm, không hiển thị trực tiếp được. Trong hình dưới, màu xám giữa là 0, sáng hơn là dương, tối hơn là âm.

**Cửa sổ trung bình** (3.10, tr.64) là cửa sổ đã dùng ở đầu bài. Cửa sổ càng lớn, mỗi điểm càng bị hòa vào nhiều hàng xóm, ảnh càng mờ. Biến thể có trọng số đặt hệ số lớn nhất ở tâm và giảm dần ra ngoài:

$$
w_{a16} = \frac{1}{16}\begin{bmatrix} 1 & 2 & 1\\ 2 & 4 & 2\\ 1 & 2 & 1 \end{bmatrix}
$$

> [!book] Đối chiếu giáo trình
> Ở công thức (4.1) tr.91, hàng cuối của $w_{a16}$ được in là 1 1 1. Khi đó tổng hệ số là 15, không khớp với hệ số $\tfrac{1}{16}$ phía trước, cũng không khớp với mô tả "trọng số giảm dần đối xứng theo khoảng cách tới tâm" ngay bên dưới. Bài này dùng hàng 1 2 1. Nếu đề thi chép nguyên hàng 1 1 1, hãy hỏi lại giảng viên.

Hình dưới áp từng cửa sổ lên một ảnh chụp thật. Bên trái là ảnh vào, bên phải là ảnh ra.

```sim
image-window
```

## Tương quan và tích chập

Công thức ở đầu bài đặt cửa sổ lên ảnh đúng như nó được viết. Cách này có tên là **tương quan** (*correlation*). Phụ lục A.3 của giáo trình (tr.248-253) định nghĩa **tích chập** (*convolution*) theo một cách khác một chút: trước khi đặt lên ảnh, cửa sổ được xoay 180 độ, tức là lật cả trên dưới lẫn trái phải. Giáo trình dùng chung ký hiệu $\otimes$ cho cả hai, nên rất dễ lẫn.

Với cửa sổ đối xứng như cửa sổ trung bình hay $w_{a16}$, xoay 180 độ vẫn là chính nó, hai cách cho cùng kết quả. Với cửa sổ không đối xứng như $w_x$, kết quả khác nhau. Lật $w_x$ thì số $+1$ chuyển sang bên trái tâm. Tính lại tại hàng 3, cột 2 (giá trị 5):

- Tương quan: bên phải trừ chính nó, $6 - 5 = 1$.
- Tích chập: bên trái trừ chính nó, $1 - 5 = -4$.

Tại cột 3 thì hai cách tình cờ cùng ra $-1$, vì hai hàng xóm của điểm 6 đều bằng 5. Một ví dụ trùng như vậy dễ làm ta tưởng hai phép tính là một, nên khi tự kiểm tra hãy chọn điểm có hai hàng xóm khác nhau.

Khi làm bài, cứ cửa sổ không đối xứng là phải xác định đề dùng phép nào. Ngoài thực tế, `cv2.filter2D` của OpenCV và lớp `Conv2d` của PyTorch đều tính tương quan, dù tên gọi có chữ *convolution* hoặc *filter*. Thư viện `scipy.ndimage` có riêng hai hàm `correlate` và `convolve`.

Quay lại hình tính tay ở đầu bài, chọn cửa sổ đạo hàm ngang rồi chuyển giữa tương quan và tích chập để thấy hai kết quả lệch nhau.

## Tự làm trên giấy

Các đáp án dưới đây do máy tính kiểm tra bằng `scipy.ndimage`, không phải đáp án chính thức của giáo trình.

**Bài 1.** Lọc trung bình 3 × 3 cho toàn bộ ma trận $I$ ở trên, xử lý biên bằng cách sao chép điểm gần nhất (BT 3.2, tr.85).

> [!solution] Lời giải
> Cách làm gọn nhất là tính tổng chín ô trước, chia 9 sau cùng. Với mỗi ô, chép vùng 3 × 3 quanh nó (ô thiếu ở biên lấy giá trị điểm gần nhất), cộng lại. Ma trận tổng là
>
> $$
> S = \begin{bmatrix}
> 13 & 15 & 18 & 16 & 14 & 11\\
> 16 & 23 & 29 & 28 & 21 & 15\\
> 21 & 33 & 43 & 42 & 30 & 20\\
> 21 & 33 & 43 & 42 & 30 & 20\\
> 18 & 25 & 31 & 29 & 23 & 18\\
> 13 & 15 & 16 & 14 & 14 & 15
> \end{bmatrix}
> $$
>
> Kết quả là $S/9$, làm tròn hai chữ số:
>
> | | 1 | 2 | 3 | 4 | 5 | 6 |
> |---|---|---|---|---|---|---|
> | **1** | 1,44 | 1,67 | 2,00 | 1,78 | 1,56 | 1,22 |
> | **2** | 1,78 | 2,56 | 3,22 | 3,11 | 2,33 | 1,67 |
> | **3** | 2,33 | 3,67 | 4,78 | 4,67 | 3,33 | 2,22 |
> | **4** | 2,33 | 3,67 | 4,78 | 4,67 | 3,33 | 2,22 |
> | **5** | 2,00 | 2,78 | 3,44 | 3,22 | 2,56 | 2,00 |
> | **6** | 1,44 | 1,67 | 1,78 | 1,56 | 1,56 | 1,67 |
>
> Tự kiểm tra một ô: hàng 4, cột 4 có vùng $[6, 5, 5;\ 7, 7, 4;\ 3, 2, 3]$, tổng 42.

**Bài 2.** Làm lại bài 1 nhưng chèn 0 ở biên. Những ô nào thay đổi?

> [!solution] Lời giải
> Chỉ hàng và cột ngoài cùng thay đổi, 4 × 4 ô bên trong giữ nguyên. Ma trận tổng mới:
>
> $$
> S_0 = \begin{bmatrix}
> 7 & 11 & 13 & 12 & 10 & 6\\
> 13 & 23 & 29 & 28 & 21 & 12\\
> 17 & 33 & 43 & 42 & 30 & 16\\
> 17 & 33 & 43 & 42 & 30 & 16\\
> 14 & 25 & 31 & 29 & 23 & 13\\
> 7 & 11 & 12 & 11 & 10 & 7
> \end{bmatrix}
> $$
>
> Mọi ô ở biên đều nhỏ hơn ô tương ứng ở bài 1, vì số 0 chèn vào nhỏ hơn mọi giá trị của ảnh. Ở góc, năm trong chín ô là số 0 chèn vào, ở cạnh chỉ có ba, nên góc thường bị kéo xuống mạnh hơn. Góc dưới phải giảm nhiều nhất: từ 1,67 xuống 0,78.

**Bài 3.** Một cửa sổ 3 × 3 chỉ có số 1 ở góc trên bên trái, còn lại là 0. Dùng tương quan, ảnh kết quả bị dịch theo hướng nào? Nếu dùng tích chập thì sao?

> [!solution] Lời giải
> Số 1 nằm ở vị trí $s = -1, t = -1$, nên tương quan cho $g(i,j) = f(i-1,\ j-1)$. Mỗi điểm lấy giá trị của hàng xóm phía trên bên trái, nghĩa là nội dung ảnh trôi xuống dưới và sang phải một điểm ảnh.
>
> Tích chập xoay cửa sổ 180 độ, số 1 chuyển sang góc dưới bên phải: $g(i,j) = f(i+1,\ j+1)$. Nội dung ảnh trôi lên trên và sang trái. Hai phép cho hai hướng ngược nhau.

**Bài 4.** Không cần tính, hãy cho biết cửa sổ nào giữ nguyên độ sáng của vùng phẳng, cửa sổ nào biến vùng phẳng thành 0: cửa sổ trung bình, $w_{a16}$, $w_t$, $w_x$, $w_y$.

> [!solution] Lời giải
> Cộng các hệ số. Cửa sổ trung bình, $w_{a16}$ và $w_t$ có tổng bằng 1 nên giữ nguyên vùng phẳng. $w_x$ và $w_y$ có tổng bằng 0 nên vùng phẳng thành 0, chỉ nơi có thay đổi độ sáng mới còn giá trị khác 0.

## Điều cần mang theo

- Biến đổi bằng cửa sổ: nhân từng hệ số với điểm ảnh nằm dưới nó, cộng lại, làm ở mọi vị trí.
- Biên ảnh có ba cách xử lý. Chỉ hàng và cột ngoài cùng bị ảnh hưởng.
- Tổng hệ số bằng 1 thì giữ độ sáng, bằng 0 thì chỉ giữ lại chỗ thay đổi.
- Tương quan đặt cửa sổ nguyên như viết, tích chập xoay nó 180 độ. Khác nhau khi cửa sổ không đối xứng.

Bài [Lọc nhiễu và khôi phục ảnh](#/lesson/xla-07) dùng chính cơ chế này để khử nhiễu. Phần lọc trong miền tần số (giáo trình 3.5, tr.80-85) sẽ có trong một bài riêng.
