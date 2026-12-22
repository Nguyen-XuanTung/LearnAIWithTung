---
id: xla-25
title: Bài tập chương 3
format: lecture
---

Chương 3 kết thúc bằng mười bài tập (tr.85-87): hai bài về cửa sổ trượt, một bài hình thái học, hai bài về lược đồ xám và năm bài về miền tần số. Bài này đi qua từng bài theo cùng một khuôn:

- **Đề sách hỏi gì**: tóm tắt yêu cầu, kèm số trang để mở sách ra đọc.
- **Bài tương tự**: cùng kiểu, số liệu riêng.
- **Gợi ý** rồi **lời giải**, đều gập sẵn. Tự làm trước, mở gợi ý khi bí, mở lời giải sau cùng.

Làm xong bài tương tự thì quay lại làm đề gốc theo đúng các bước đó. Sách không in đáp án. Lời giải ở đây do chúng tôi tính và kiểm chứng bằng mã chạy được; nếu cách hiểu đề của giảng viên khác, hãy theo giảng viên.

## Cửa sổ trượt

### Bài 3.1: đếm phép tính

**Đề sách hỏi gì.** Độ phức tạp của phép biến đổi dùng cửa sổ $n \times n$ trên ảnh $M \times N$ (tr.85).

**Bài tương tự.** Một ảnh xám $480 \times 640$ được lọc bằng cửa sổ $5 \times 5$.

1. Mỗi điểm ảnh ra cần bao nhiêu phép nhân, bao nhiêu phép cộng?
2. Cả ảnh cần bao nhiêu? Nếu bỏ qua các điểm ở biên (cách thứ nhất ở tr.62) thì còn bao nhiêu phép nhân?
3. Cửa sổ trung bình $5 \times 5$ tách được thành cửa sổ $1 \times 5$ rồi cửa sổ $5 \times 1$. Khi đó cần bao nhiêu phép nhân?

> [!hint] Gợi ý
> Viết công thức (3.2) cho một điểm: một tổng có $n^2$ số hạng, mỗi số hạng là một phép nhân. Cộng $n^2$ số lại cần $n^2 - 1$ phép cộng.

> [!solution] Lời giải
> Mỗi điểm cần 25 phép nhân và 24 phép cộng. Nhân lên với số điểm ảnh. Bỏ qua biên thì cửa sổ chỉ đặt được ở $(480 - 4)(640 - 4)$ vị trí. Tách cửa sổ thì mỗi điểm qua hai lần lọc, mỗi lần 5 phép nhân.
>
> ```snippet
> cost
> ```
>
> ```output
> ảnh 6 x 7, cửa sổ 3 x 3: đếm được 378 phép nhân, 336 phép cộng
> công thức M N n^2 = 378, M N (n^2 - 1) = 336
> ảnh 480 x 640, cửa sổ 5 x 5: 7,680,000 phép nhân, 7,372,800 phép cộng
> bỏ qua biên: 7,568,400 phép nhân
> tách thành 1 x 5 rồi 5 x 1: 3,072,000 phép nhân
> ```
>
> Tổng quát: $MNn^2$ phép nhân và $MN(n^2 - 1)$ phép cộng, tức độ phức tạp tăng theo bình phương cỡ cửa sổ. Hai dòng đầu là phép thử: trượt cửa sổ theo định nghĩa trên một ảnh nhỏ, đếm từng phép tính, khớp với công thức.

### Bài 3.2: cửa sổ trung bình

**Đề sách hỏi gì.** Áp dụng cửa sổ trung bình (3.10) cho một ma trận $6 \times 6$ in ở tr.85.

**Bài tương tự.** Áp dụng cửa sổ trung bình $3 \times 3$ cho ma trận $K$ dưới đây. Ở biên, lặp lại điểm gần nhất như sách khuyên ở tr.62.

```matrix
[K | shade=9]
2 3 3 1 1
2 5 6 4 1
3 6 9 7 2
1 4 7 5 2
1 1 2 2 3
caption: Ma trận 5 × 5 của bài tương tự. Ô càng sáng giá trị càng lớn.
```

> [!hint] Gợi ý
> Tính **tổng** chín ô trước, chia 9 sau cùng, đỡ phải cộng số lẻ. Ở góc trên trái, hàng 0 và cột 0 được lặp lại:
>
> ```matrix
> [Lân cận của ô (0, 0) | shade=9]
> 2 2 3
> 2 *2 3
> 2 2 5
> caption: Hàng trên và cột trái là bản sao của hàng 0 và cột 0. Tổng bằng 23.
> ```

> [!solution] Lời giải
> Ô giữa: $5 + 6 + 4 + 6 + 9 + 7 + 4 + 7 + 5 = 53$, chia 9 được $5{,}89$. Ô góc trên trái: $23/9 \approx 2{,}56$.
>
> ```snippet
> mean
> ```
>
> ```output
> tổng 3 x 3 (biên lặp lại):
>      23    29    29    21    12
>      28    39    44    34    20
>      27    43    53    43    26
>      21    34    43    39    28
>      12    20    26    28    25
> chia 9, làm tròn 2 chữ số:
>    2.56  3.22  3.22  2.33  1.33
>    3.11  4.33  4.89  3.78  2.22
>    3.00  4.78  5.89  4.78  2.89
>    2.33  3.78  4.78  4.33  3.11
>    1.33  2.22  2.89  3.11  2.78
> khớp với trượt cửa sổ theo định nghĩa: True
> ```
>
> Đỉnh 9 ở giữa bị san xuống 5,89, các ô 1 ở rìa được kéo lên: cửa sổ trung bình làm phẳng ảnh.

Mô phỏng dưới đây chạy đúng ma trận của đề gốc ở tr.85. Làm tay đề gốc trước, rồi bấm vào từng ô để đối chiếu từng tích và tổng:

```sim
window-grid kernel=mean border=replicate
```

## Hình thái học

### Bài 3.3: xói mòn và mở rộng

**Đề sách hỏi gì.** Áp dụng xói mòn và mở rộng với cửa sổ $3 \times 3$, tâm ở giữa, cho ma trận của bài 3.2 (tr.85).

**Bài tương tự.** Làm cùng việc đó cho ma trận $K$ ở trên.

> [!hint] Gợi ý
> Với ảnh xám và cấu tử là cả ô vuông $3 \times 3$, xói mòn thay mỗi điểm bằng giá trị **nhỏ nhất** trong cửa sổ, mở rộng thay bằng giá trị **lớn nhất** (xem bài [Xói mòn và mở rộng](/#/lesson/xla-23)). Ở biên chỉ xét các ô nằm trong ảnh; với nhỏ nhất và lớn nhất, việc này cho cùng kết quả với lặp lại điểm gần nhất.

> [!solution] Lời giải
> Ô giữa: chín ô quanh nó là $5, 6, 4, 6, 9, 7, 4, 7, 5$, nhỏ nhất 4, lớn nhất 9.
>
> ```snippet
> morph
> ```
>
> ```output
> xói mòn (nhỏ nhất trong cửa sổ):
>       2     2     1     1     1
>       2     2     1     1     1
>       1     1     4     1     1
>       1     1     1     2     2
>       1     1     1     2     2
> mở rộng (lớn nhất trong cửa sổ):
>       5     6     6     6     4
>       6     9     9     9     7
>       6     9     9     9     7
>       6     9     9     9     7
>       4     7     7     7     5
> ```
>
> Xói mòn làm khối sáng ở giữa co lại chỉ còn một ô (giá trị 4): mọi cửa sổ khác đều chứa ít nhất một ô 1 hoặc 2. Mở rộng làm đỉnh 9 lan ra cả khối $3 \times 3$.
>
> Nếu hiểu đề theo ảnh nhị phân thì phải chọn ngưỡng trước. Với ngưỡng $K \ge 4$:
>
> ```output
> ảnh nhị phân K >= 4:
>       0     0     0     0     0
>       0     1     1     1     0
>       0     1     1     1     0
>       0     1     1     1     0
>       0     0     0     0     0
> xói mòn nhị phân (ngoài ảnh là 0):
>       0     0     0     0     0
>       0     0     0     0     0
>       0     0     1     0     0
>       0     0     0     0     0
>       0     0     0     0     0
> mở rộng nhị phân:
>       1     1     1     1     1
>       1     1     1     1     1
>       1     1     1     1     1
>       1     1     1     1     1
>       1     1     1     1     1
> ```

> [!book] Đối chiếu giáo trình
> Mục 3.3 định nghĩa xói mòn và mở rộng cho ảnh nhị phân (tr.68-71), chỉ nhắc ở tr.68 rằng ảnh đa cấp xám có thêm chiều giá trị điểm ảnh. Ma trận của bài 3.3 có các mức 1 tới 7, nên đề không nói rõ làm trên ảnh xám hay phải chọn ngưỡng trước. Lời giải trên trình bày cả hai cách; hãy hỏi giảng viên cách được chấp nhận.

## Lược đồ xám

### Bài 3.4: lược đồ sau cân bằng không phẳng

**Đề sách hỏi gì.** Giải thích vì sao sau khi cân bằng, lược đồ xám của ảnh kết quả không phải một đồ thị phẳng tuyệt đối (tr.86).

**Bài tương tự.** Ảnh 3 bit ($L = 8$) dưới đây có 16 điểm. Cân bằng lược đồ theo (3.28) với $s_k = \operatorname{round}(7\,T(r_k))$, rồi so lược đồ sau cân bằng với lược đồ phẳng lý tưởng.

```matrix
[E | shade=7]
1 1 2 4
1 2 2 6
1 2 4 6
1 1 2 4
caption: Ảnh 4 × 4, các mức 1, 2, 4, 6.
```

> [!hint] Gợi ý
> Đếm số điểm mỗi mức, cộng dồn, chia 16, nhân 7, làm tròn. Lược đồ phẳng lý tưởng có $16/8 = 2$ điểm ở mỗi mức.

> [!solution] Lời giải
> Cộng dồn: mức 1 có 6 điểm, $T = 6/16$, $7T = 2{,}625$ thành 3. Mức 2: $T = 11/16$, $7T \approx 4{,}81$ thành 5. Mức 4: $T = 14/16$, $7T = 6{,}125$ thành 6. Mức 6: $T = 1$ thành 7.
>
> ```snippet
> flat
> ```
>
> ```output
> lược đồ trước: [0, 6, 5, 0, 3, 0, 2, 0]
> ánh xạ: {1: 3, 2: 5, 4: 6, 6: 7}
> lược đồ sau:  [0, 0, 0, 6, 0, 5, 3, 2]
> lược đồ phẳng lý tưởng: 2 điểm mỗi mức
> ```
>
> Phép cân bằng là một bảng ánh xạ: **mọi điểm cùng mức vào thì ra cùng một mức**. Sáu điểm mức 1 đi chung tới mức 3, không thể chia ra ba mức mỗi mức hai điểm. Cân bằng chỉ dời các cột của lược đồ ra xa nhau (và có khi gộp các cột), không bao giờ tách một cột. Lược đồ chỉ phẳng hẳn trong bản liên tục (3.27), nơi không có cột nào.

### Bài 3.5: cân bằng lần thứ hai

**Đề sách hỏi gì.** So kết quả cân bằng lần thứ hai với lần thứ nhất (tr.86).

**Bài tương tự.** Cân bằng tiếp ảnh kết quả của bài 3.4. Ảnh có đổi không? Chứng minh cho trường hợp tổng quát.

> [!hint] Gợi ý
> Sau lần đầu, các điểm ở mức $s_k$ chính là các điểm trước đó ở mức $r_k$ (cùng những mức bị gộp vào nó). Tỉ lệ điểm tối hơn hoặc bằng $s_k$ trong ảnh mới bằng bao nhiêu?

> [!solution] Lời giải
> ```snippet
> twice
> ```
>
> ```output
> ánh xạ lần hai: {3: 3, 5: 5, 6: 6, 7: 7}
> lần hai không đổi gì: True
> ảnh rocket, lần hai không đổi gì: True
> ```
>
> Chứng minh. Phép cân bằng giữ thứ tự: mức tối hơn không bao giờ thành sáng hơn. Gọi $r_j$ là mức lớn nhất trong các mức bị gộp vào $s_k$. Trong ảnh mới, các điểm có mức $\le s_k$ là đúng các điểm trước đó có mức $\le r_j$, nên hàm tích lũy mới tại $s_k$ bằng $T(r_j)$. Lần hai cho $\operatorname{round}(7\,T(r_j))$, mà đó chính là $s_k$. Vậy mọi mức đứng yên.

> [!book] Đối chiếu giáo trình
> Đề 3.5 yêu cầu chứng minh kết quả lần hai *không* giống hệt lần một. Phép tính và chứng minh ở trên cho thấy với cùng một quy tắc làm tròn, lần hai giữ nguyên ảnh; bài [Cân bằng lược đồ xám](/#/lesson/xla-03) kiểm tra thêm với cách nhân $L$ của Hình 3.16. Có thể đề muốn hỏi theo một quy ước khác mà sách chưa ghi. Hãy hỏi giảng viên ý của đề.

## Miền tần số

Năm bài cuối dùng các tính chất ở phụ lục A.1. Nếu chưa đọc, xem bài [Đọc thêm: biến đổi Fourier](/#/lesson/xla-50) trước. Mọi phép tính dưới đây theo quy ước (A.15)-(A.16), chỉ số tính vòng: $-x$ nghĩa là $M - x$.

### Bài 3.6: nhân phổ với một hằng số

**Đề sách hỏi gì.** Chứng minh nếu $H(u, v) = A$ là hằng số dương thì ảnh kết quả là ảnh gốc nhân $A$ (tr.86).

**Bài tương tự.** Ảnh $f = [[3, 0, 2], [1, 4, 1], [2, 0, 3]]$, $H = 3$. Tính ảnh kết quả và giải thích.

> [!hint] Gợi ý
> Viết biến đổi ngược (A.16) của $3F(u, v)$ và đưa hằng số ra ngoài tổng.

> [!solution] Lời giải
> $$
> \begin{aligned}
> \mathcal{F}^{-1}\{A F\} &= \frac{1}{MN}\sum_u \sum_v A\,F(u, v)\, e^{i2\pi(ux/M + vy/N)} \\
> &= A\, f(x, y)
> \end{aligned}
> $$
>
> vì $A$ không phụ thuộc $u, v$ nên đưa được ra ngoài tổng. Đây là tính chất (A.33) đọc theo chiều ngược.
>
> ```snippet
> constant
> ```
>
> ```output
> H = 3, ảnh kết quả: [[9, 0, 6], [3, 12, 3], [6, 0, 9]]
> bằng 3 f: True
> ```
>
> Với $A > 1$ ảnh sáng lên và độ tương phản tăng theo cùng tỉ lệ; khi hiển thị 8 bit, các giá trị vượt 255 sẽ bị cắt.

### Bài 3.7: liên hợp phức của phổ

**Đề sách hỏi gì.** Thay mỗi $F(u, v)$ bằng liên hợp phức của nó rồi biến đổi ngược, ảnh bị lộn ngược. Giải thích bằng toán (tr.86).

**Bài tương tự.** Làm việc đó với ảnh $3 \times 3$ gồm các số 1 tới 9 xếp theo hàng, và với ảnh camera.

> [!hint] Gợi ý
> Với ảnh thực, (A.22) cho $F^*(u, v) = F(-u, -v)$. Đặt $u' = -u$, $v' = -v$ trong (A.16).

> [!solution] Lời giải
> $$
> \begin{aligned}
> \mathcal{F}^{-1}\{F(-u, -v)\}(x, y) &= \frac{1}{MN}\sum_{u'}\sum_{v'} F(u', v')\, e^{-i2\pi(u'x/M + v'y/N)} \\
> &= f(-x, -y)
> \end{aligned}
> $$
>
> ```snippet
> conj
> ```
>
> ```output
> ảnh gốc: [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
> kết quả: [[1, 3, 2], [7, 9, 8], [4, 6, 5]]
> bằng f(-x, -y): True
> bằng xoay 180° rồi dời vòng một điểm: True
> ```
>
> Chỉ số tính vòng nên hàng 0 và cột 0 đứng yên, phần còn lại đảo ngược. Với ảnh lớn, dời một điểm không thấy được bằng mắt, nên trông như ảnh xoay 180°.

```figure
cols: 2
/images/xla/camera.png | Ảnh gốc
/images/xla/fig/c3-bt-conj.png | Biến đổi ngược của liên hợp phổ
caption: Cùng hiện tượng với hình ở bài 3.7, làm trên ảnh camera: ảnh lộn ngược cả hai chiều.
```

### Bài 3.8: bộ lọc thực và đối xứng

**Đề sách hỏi gì.** Chứng minh nếu $H(u, v)$ thực và đối xứng thì $h(x, y)$ tương ứng trong miền điểm ảnh cũng thực và đối xứng (tr.86).

**Bài tương tự.** Lấy $H(u, v) = 1/(1 + D^2/4)$ trên lưới $6 \times 6$, với $D$ là khoảng cách tới gốc tính vòng. Kiểm tra $h$ thực và $h(x, y) = h(-x, -y)$. Nếu sửa một ô của $H$ để mất đối xứng thì sao?

> [!hint] Gợi ý
> "Đối xứng" ở đây hiểu là $H(u, v) = H(-u, -v)$. Lấy liên hợp phức của $h(x, y)$ viết theo (A.16), dùng $H$ thực, rồi đổi biến $u \to -u$, $v \to -v$.

> [!solution] Lời giải
> $h^*(x, y) = \frac{1}{MN}\sum\sum H(u, v)\, e^{-i2\pi(ux/M + vy/N)}$ vì $H$ thực. Đổi biến và dùng $H(-u, -v) = H(u, v)$:
>
> $$
> h^*(x, y) = \frac{1}{MN}\sum_u\sum_v H(u, v)\, e^{i2\pi(ux/M + vy/N)} = h(x, y)
> $$
>
> nên $h$ thực. Cũng biểu thức đầu tiên chính là $h(-x, -y)$, nên $h(-x, -y) = h^*(x, y) = h(x, y)$: $h$ đối xứng.
>
> ```snippet
> symmetric
> ```
>
> ```output
> H thực, H(u, v) = H(-u, -v): True
> h thực (phần ảo nhỏ hơn 1e-12): True
> h(x, y) = h(-x, -y): True
> H thực nhưng không đối xứng thì h có phần ảo: True
> ```
>
> Ý nghĩa thực tế: bộ lọc thực và đối xứng trong miền tần số ứng với một cửa sổ thực, đối xứng qua tâm, nên ảnh kết quả là ảnh thực và không bị dịch đi. Các bộ lọc thông thấp, thông cao Gaussian trong bài [Biến đổi ảnh trong miền tần số](/#/lesson/xla-06) đều thuộc loại này.

### Bài 3.9: nhân phổ với một thừa số pha

**Đề sách hỏi gì.** Nhân mỗi $F(u, v)$ với $e^{-i(au + bv)}$ thì ảnh bị dịch đi. Giải thích bằng toán (tr.86-87).

**Bài tương tự.** Ảnh $5 \times 5$ gồm các số 0 tới 24 xếp theo hàng. Nhân phổ với $e^{-i2\pi(2u + 3v)/5}$. Ảnh kết quả là gì?

> [!hint] Gợi ý
> Tính chất dịch chuyển (A.27): $f(x - x_0, y - y_0) \iff F(u, v)\, e^{-i2\pi(ux_0/M + vy_0/N)}$.

> [!solution] Lời giải
> So với (A.27): $x_0 = 2$, $y_0 = 3$. Ảnh dời 2 hàng xuống và 3 cột sang phải; phần trượt ra khỏi mép quay vòng sang mép đối diện.
>
> ```snippet
> shift
> ```
>
> ```output
> (a, b) = (2, 3), hàng đầu của kết quả: [17, 18, 19, 15, 16]
> bằng dời vòng 2 hàng xuống, 3 cột sang phải: True
> thừa số e^{-i(u + v)}, không có 2π/M: phần ảo lớn nhất 8.89
> ```
>
> Hàng đầu của kết quả là hàng 3 của ảnh gốc (đếm từ 0), tức $[15, \dots, 19]$, đã dời vòng 3 cột. Dòng cuối là phép thử với thừa số viết như đề, $a = b = 1$: kết quả có phần ảo lớn, không còn là một ảnh dịch.

```figure
cols: 2
/images/xla/camera.png | Ảnh gốc
/images/xla/fig/c3-bt-shift.png | Nhân phổ với thừa số pha
caption: Thừa số pha ứng với x0 = 60 hàng, y0 = 90 cột. Ảnh dời xuống dưới và sang phải; phần bị đẩy ra ngoài hiện lại ở mép trên và mép trái, như hình ở bài 3.9.
```

> [!book] Đối chiếu giáo trình
> Đề viết thừa số $e^{-i(au + bv)}$, không có $2\pi/M$ và $2\pi/N$. So với (A.27), ảnh dời đúng $x_0$ hàng khi $a = 2\pi x_0/M$ (tương tự cho $b$). Với $a$, $b$ bất kỳ, độ dời $aM/(2\pi)$ không phải số nguyên và kết quả có phần ảo, như dòng cuối ở trên. Khi trình bày lời giải, nên nói rõ mình hiểu $a$, $b$ theo cách nào.

### Bài 3.10: trung bình các điểm lân cận

**Đề sách hỏi gì.** Phép lọc lấy trung bình của bốn điểm trên, dưới, trái, phải, không lấy điểm giữa. Tìm $H(u, v)$ tương ứng (tr.87).

**Bài tương tự.** Làm với **bốn điểm chéo**: $g(x, y) = \tfrac{1}{4}[f(x-1, y-1) + f(x-1, y+1) + f(x+1, y-1) + f(x+1, y+1)]$.

> [!hint] Gợi ý
> Mỗi số hạng là ảnh dời đi một chút. Theo (A.27), dời $(x_0, y_0)$ nhân phổ với $e^{-i2\pi(ux_0/M + vy_0/N)}$. Đặt $\alpha = 2\pi u/M$, $\beta = 2\pi v/N$ rồi nhóm bốn số hạng thành tích của hai tổng.

> [!solution] Lời giải
> $$
> H = \tfrac{1}{4}\big(e^{-i\alpha} + e^{i\alpha}\big)\big(e^{-i\beta} + e^{i\beta}\big) = \cos\alpha \cos\beta = \cos\frac{2\pi u}{M}\,\cos\frac{2\pi v}{N}
> $$
>
> Cũng các bước đó cho đề gốc, bốn điểm trên dưới trái phải: $H = \tfrac{1}{2}\big[\cos(2\pi u/M) + \cos(2\pi v/N)\big]$.
>
> ```snippet
> neighbours
> ```
>
> ```output
> bốn điểm chéo: H = cos(2πu/8) cos(2πv/8): True
> bốn điểm trên dưới trái phải: H = (cos(2πu/8) + cos(2πv/8))/2: True
> chéo: H(0,0), H(0,4), H(4,4) = [1.0, -1.0, 1.0]
> chữ thập: H(0,0), H(0,4), H(4,4) = [1.0, 0.0, -1.0]
> ô bàn cờ sau trung bình bốn điểm chéo không đổi: True
> ```
>
> Cả hai đều giữ trung bình ($H(0, 0) = 1$). Ở tần số cao nhất $(M/2, N/2)$, ứng với ô bàn cờ đen trắng xen kẽ, hai bộ lọc khác hẳn nhau: bốn điểm chéo của một ô bàn cờ cùng màu với nó, nên trung bình chéo để nguyên ô bàn cờ ($H = 1$); trung bình chữ thập đảo màu nó ($H = -1$).

```figure
cols: 2
/images/xla/fig/c3-bt-H-cross.png | H của trung bình bốn điểm trên dưới trái phải
/images/xla/fig/c3-bt-H-diag.png | H của trung bình bốn điểm chéo
caption: Lưới 64 × 64, gốc tần số ở giữa. Trắng là H = 1, xám là 0, đen là -1. Bên trái chỉ sáng ở tâm: một bộ lọc thông thấp. Bên phải sáng cả ở bốn góc: tần số cao nhất lọt qua nguyên vẹn.
```

## Câu hỏi vấn đáp

Các câu dưới đây luyện nói thành lời, kiểu giảng viên có thể hỏi khi chữa bài.

**Câu 1.** Vì sao cửa sổ trung bình làm mờ ảnh, còn cửa sổ đạo hàm làm nổi cạnh?

> [!solution] Gợi ý trả lời
> Trung bình có hệ số dương, tổng bằng 1: vùng phẳng giữ nguyên, chỗ nhảy vọt bị san đều sang hai bên. Đạo hàm có tổng hệ số bằng 0: vùng phẳng thành 0, chỉ chỗ thay đổi mới cho giá trị khác 0.

**Câu 2.** Xói mòn xám và lọc trung vị đều sắp xếp các giá trị trong cửa sổ. Khác nhau ở đâu?

> [!solution] Gợi ý trả lời
> Xói mòn lấy giá trị nhỏ nhất nên làm vùng sáng co lại và ảnh tối đi. Trung vị lấy giá trị đứng giữa nên khử được điểm nhiễu lẻ loi cả sáng lẫn tối mà không làm ảnh tối hay sáng lên một cách hệ thống.

**Câu 3.** Cân bằng lược đồ có làm tăng số mức xám được dùng trong ảnh không?

> [!solution] Gợi ý trả lời
> Không. Mỗi mức vào cho đúng một mức ra, nên số mức chỉ giữ nguyên hoặc giảm (khi các mức bị gộp). Cân bằng giãn các mức ra xa nhau để tăng tương phản, chứ không tạo thêm mức.

**Câu 4.** Dịch ảnh đi vài điểm thì phổ biên độ thay đổi thế nào?

> [!solution] Gợi ý trả lời
> Không đổi. Theo (A.27), dịch chỉ nhân phổ với một số phức có độ lớn 1, nên chỉ pha đổi. Vì vậy phổ biên độ không cho biết vật nằm ở đâu trong ảnh.

**Câu 5.** Vì sao các bộ lọc trong miền tần số thường được chọn thực và đối xứng?

> [!solution] Gợi ý trả lời
> Theo bài 3.8, khi đó cửa sổ tương ứng trong miền điểm ảnh cũng thực và đối xứng qua tâm: ảnh kết quả là ảnh thực, và các vật không bị dịch đi.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, bài tập chương 3, tr.85-87; mục 3.1-3.5 và phụ lục A.1 cho các công thức được dùng.
> - Ảnh camera và ảnh rocket từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - SciPy, tài liệu `scipy.ndimage`; NumPy, tài liệu `numpy.fft`.
