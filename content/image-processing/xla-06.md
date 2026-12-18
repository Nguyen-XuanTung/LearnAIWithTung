---
id: xla-06
title: Biến đổi Fourier rời rạc
format: lecture
---

Đi dọc một hàng điểm ảnh, ta thấy độ sáng lên xuống: chỗ bầu trời thì gần như phẳng, chỗ cỏ thì lăn tăn, chỗ mép áo thì nhảy vọt. Ý tưởng của Fourier là: mọi dãy lên xuống như vậy đều viết được thành **tổng của các sóng cos và sin** với tần số khác nhau. Sóng chậm mô tả các mảng lớn, sóng nhanh mô tả chi tiết và cạnh.

Biến đổi Fourier rời rạc (*Discrete Fourier Transform*, DFT) cho biết mỗi sóng góp bao nhiêu. Giáo trình so sánh nó với lăng kính (tr.238): lăng kính tách ánh sáng trắng thành các màu, biến đổi Fourier tách tín hiệu thành các tần số. Biết tín hiệu gồm những tần số nào, ta có thể bỏ bớt tần số cao để làm mờ, giữ lại tần số cao để lấy cạnh, hoặc lưu ít hệ số hơn để nén. Đó là nội dung của bài Lọc trong miền tần số và bài Nén JPEG.

Bài này đi từ một chiều cho dễ tính tay, rồi mới sang ảnh hai chiều.

## Công thức một chiều

Với dãy $f(x)$, $x = 0, 1, \dots, M-1$, giáo trình định nghĩa (A.10) và (A.11) ở tr.237:

$$
F(u) = \sum_{x=0}^{M-1} f(x)\, e^{-i 2\pi u x / M}, \qquad
f(x) = \frac{1}{M}\sum_{u=0}^{M-1} F(u)\, e^{i 2\pi u x / M}
$$

Dùng công thức Euler $e^{i\theta} = \cos\theta + i \sin\theta$ (A.12), số hạng thứ $x$ của $F(u)$ là

$$
f(x)\left[\cos\frac{2\pi u x}{M} - i\sin\frac{2\pi u x}{M}\right]
$$

Đọc công thức theo nghĩa của nó: $F(u)$ là **tích vô hướng** giữa tín hiệu và một sóng có $u$ chu kỳ trên toàn bộ $M$ mẫu. Nếu tín hiệu lên xuống cùng nhịp với sóng đó, các tích cùng dấu và cộng dồn lại thành số lớn. Nếu không cùng nhịp, chúng triệt tiêu nhau và $F(u)$ gần 0. Phần thực đo độ giống với sóng cos, phần ảo đo độ giống với sóng sin.

Công thức thứ hai đi ngược lại: cộng các sóng với trọng số $F(u)$ là dựng lại được đúng $f(x)$. Không có thông tin nào bị mất.

> [!book] Đối chiếu giáo trình
> Ở (A.10) không có hệ số $\tfrac{1}{M}$, hệ số này nằm ở biến đổi ngược (A.11), giống quy ước của numpy. Nhưng (A.13) ở tr.238, viết lại (A.10) bằng công thức Euler, lại có $\tfrac{1}{M}$ đứng trước tổng. Giáo trình cũng nói vị trí của hệ số này "không quan trọng" (tr.237, 239). Khi tính tay, chọn một quy ước và giữ nguyên trong cả bài; bài này theo (A.10)-(A.11).

### Tính tay với bốn mẫu

Lấy $f = [1, 3, 5, 3]$, $M = 4$. Khi $M = 4$, các thừa số $e^{-i 2\pi u x/4}$ chỉ nhận bốn giá trị $1, -i, -1, i$, nên phép tính rất gọn.

- $u = 0$: mọi thừa số bằng 1, $F(0) = 1 + 3 + 5 + 3 = 12$.
- $u = 1$: thừa số lần lượt là $1, -i, -1, i$. $F(1) = 1 - 3i - 5 + 3i = -4$.
- $u = 2$: thừa số $1, -1, 1, -1$. $F(2) = 1 - 3 + 5 - 3 = 0$.
- $u = 3$: thừa số $1, i, -1, -i$. $F(3) = 1 + 3i - 5 - 3i = -4$.

```output
F(u) = 12, -4, 0, -4
numpy.fft khớp: True
```

Ý nghĩa từng con số:

- $F(0) = 12$ là tổng các mẫu. Chia cho $M$ được giá trị trung bình 3, gọi là **thành phần một chiều** (*DC component*).
- $F(1)$ và $F(3)$ bằng nhau. Với tín hiệu thực, $F(M - u)$ luôn là liên hợp phức của $F(u)$, nên $u = 3$ thực chất là cùng một tần số với $u = 1$. Chỉ cần nhìn $u$ từ 0 tới $M/2$.
- $F(2) = 0$: tín hiệu không có thành phần nào đổi dấu sau từng mẫu.

Vậy $f$ chỉ gồm giá trị trung bình 3 và một sóng có một chu kỳ trên bốn mẫu. Biên độ của sóng là $2\lvert F(1) \rvert / M = 2 \cdot 4/4 = 2$, và dấu âm cho biết nó là $-\cos$. Kiểm tra: $f(x) = 3 - 2\cos(2\pi x/4)$ cho $x = 0, 1, 2, 3$ đúng là $1, 3, 5, 3$.

## Biên độ, pha và năng lượng

$F(u)$ là số phức $R(u) + i I(u)$. Giáo trình tách nó thành (A.17)-(A.19), tr.239-240:

$$
\lvert F \rvert = \sqrt{R^2 + I^2}, \qquad \phi = \tan^{-1}\frac{I}{R}, \qquad P = \lvert F \rvert^2
$$

**Biên độ** $\lvert F \rvert$ cho biết sóng đó mạnh cỡ nào, **pha** $\phi$ cho biết sóng bị lệch sang trái hay phải bao nhiêu, **phổ năng lượng** $P$ là bình phương biên độ. Với $f = [2, 3, 4, 4]$:

```output
F(u) = 13, -2+1j, -1, -2-1j
|F(u)| = [13.0, 2.2361, 1.0, 2.2361]
Pha (độ) = [0.0, 153.43, -180.0, -153.43]
```

Dịch tín hiệu đi một mẫu, $[4, 2, 3, 4]$, thì biên độ giữ nguyên, chỉ pha thay đổi:

```output
|F| không đổi: True
Pha mới (độ) = [0.0, 63.43, 0.0, -63.43]
```

Đây là tính chất dịch chuyển, tr.241: dời ảnh không làm thay đổi nó gồm những tần số nào, chỉ đổi vị trí của các sóng. Vì vậy khi xem phổ, người ta thường chỉ vẽ biên độ.

Kéo thử trong mô phỏng: chọn một tín hiệu, rồi giảm số tần số được giữ. Với "Bậc thang", bỏ tần số cao làm cạnh dốc bị nhòe và xuất hiện gợn sóng hai bên cạnh. Với "Xung", phổ phẳng: một điểm sắc nhọn cần mọi tần số với cùng biên độ.

```sim
dft-1d
```

## Sang hai chiều

Ảnh $M \times N$ có biến đổi (A.15)-(A.16), tr.239:

$$
F(u, v) = \sum_{x=0}^{M-1}\sum_{y=0}^{N-1} f(x, y)\, e^{-i 2\pi (ux/M + vy/N)}
$$

$$
f(x, y) = \frac{1}{MN}\sum_{u=0}^{M-1}\sum_{v=0}^{N-1} F(u, v)\, e^{i 2\pi (ux/M + vy/N)}
$$

Mỗi $(u, v)$ ứng với một **sóng phẳng**: các sọc sáng tối song song, $u$ chu kỳ theo chiều dọc và $v$ chu kỳ theo chiều ngang. Điểm càng xa gốc thì sọc càng sít. Hướng từ gốc tới điểm $(u, v)$ vuông góc với hướng của sọc.

Biến đổi hai chiều tính được bằng cách biến đổi một chiều từng hàng, rồi biến đổi một chiều từng cột của kết quả. Các tính chất một chiều vẫn đúng:

```output
F(0,0) = 8457206, tổng điểm ảnh = 8457206, trung bình = 129.05
F(u, v) = F*(-u, -v): True
```

$F(0, 0)$ là tổng mọi điểm ảnh (A.21), và phổ đối xứng liên hợp qua gốc (A.22)-(A.23).

**Dời gốc phổ về giữa.** Theo (A.15), $F(0,0)$ nằm ở góc trên bên trái, các tần số thấp bị chia ra bốn góc. Nhân ảnh với $(-1)^{x+y}$ trước khi biến đổi sẽ dời gốc về điểm $(M/2, N/2)$ (A.20, tr.240), nên tần số thấp tụ ở giữa, tần số cao ra rìa. Các hình phổ trong bài này đều vẽ theo cách đó. Lý do: $(-1)^{x+y} = e^{i\pi(x+y)}$, nhân với nó chính là dịch phổ đi nửa chu kỳ theo cả hai chiều.

```output
Khớp với fftshift: True
```

### Đọc phổ của một ảnh

Chọn từng ảnh trong mô phỏng và đoán trước phổ sẽ trông thế nào:

```sim
spectrum-2d
```

Với ảnh thật, phổ sáng rực ở tâm và tối dần ra ngoài. Ảnh tự nhiên phần lớn là vùng phẳng, nên năng lượng dồn ở tần số thấp:

```output
  Riêng F(0,0) chiếm 75.66% năng lượng
  Năng lượng trong bán kính  5 quanh gốc: 95.51%
  Năng lượng trong bán kính 20 quanh gốc: 98.25%
  Năng lượng trong bán kính 50 quanh gốc: 99.33%
```

Chưa tới 1% năng lượng nằm ngoài bán kính 50, nhưng đó lại là phần chứa cạnh và chi tiết nhỏ. Bỏ phần đó đi, ảnh vẫn nhận ra được nhưng mờ. Nhận xét này là nền móng của cả lọc thông thấp lẫn nén ảnh.

## Liên hệ với cửa sổ trượt

Tính chất quan trọng nhất của biến đổi Fourier với môn học là **định lý tích chập** (3.32)-(3.36), tr.84-85: tích chập trong miền không gian tương ứng với phép nhân từng điểm trong miền tần số,

$$
f(x, y) \otimes h(x, y) \iff F(u, v)\, H(u, v)
$$

Mọi phép lọc bằng cửa sổ trong bài Cửa sổ trượt đều làm được bằng cách: biến đổi Fourier ảnh, nhân với $H(u, v)$ là biến đổi Fourier của cửa sổ, rồi biến đổi ngược. Giáo trình tóm thành sáu bước ở tr.81, trong đó có bước nhân $(-1)^{x+y}$ ở đầu và cuối để dời gốc phổ. Bài tập 3.10 dưới đây là một ví dụ cụ thể.

Biến đổi tính thẳng theo định nghĩa cần khoảng $M^2$ phép nhân cộng cho mỗi hàng $M$ điểm. Thuật toán biến đổi Fourier nhanh (*FFT*, tr.243) chỉ cần khoảng $M \log_2 M$:

```output
  M = 256: 65536 so với 2048
  M = 1024: 1048576 so với 10240
```

Với cửa sổ lớn, lọc qua FFT nhanh hơn trượt cửa sổ trực tiếp.

## Tự làm trên giấy

Các đáp án được kiểm tra bằng numpy.fft trong file ví dụ của bài.

**Bài 1.** Tính DFT của $f = [2, 3, 4, 4]$ theo (A.10). Kiểm tra lại $F(0)$ bằng giá trị trung bình.

> [!solution] Lời giải
> Với $M = 4$ các thừa số là lũy thừa của $-i$.
>
> - $F(0) = 2 + 3 + 4 + 4 = 13$, đúng bằng $4 \times 3{,}25$.
> - $F(1) = 2 + 3(-i) + 4(-1) + 4(i) = -2 + i$.
> - $F(2) = 2 - 3 + 4 - 4 = -1$.
> - $F(3) = 2 + 3i - 4 - 4i = -2 - i$, là liên hợp của $F(1)$.

**Bài 2** (bài tập 3.6, tr.86). Nhân $F(u, v)$ với hằng số $H(u, v) = A$ rồi biến đổi ngược. Ảnh thay đổi thế nào?

> [!solution] Lời giải
> Biến đổi ngược (A.16) là một tổng tuyến tính, nên hằng số $A$ đưa được ra ngoài tổng: $\mathcal{F}^{-1}\{A F\} = A\, \mathcal{F}^{-1}\{F\} = A f(x, y)$. Mọi điểm ảnh nhân với $A$. File ví dụ kiểm tra với $A = 3$ trên ma trận 4 × 4.

**Bài 3** (bài tập 3.7, tr.86). Thay mỗi $F(u, v)$ bằng liên hợp phức của nó rồi biến đổi ngược. Vì sao ảnh bị lộn ngược?

> [!solution] Lời giải
> Với ảnh thực, $F^*(u, v) = F(-u, -v)$ theo (A.22). Đặt vào (A.16) và đổi biến $u \to -u$, $v \to -v$ ta được $f(-x, -y)$: ảnh bị lật qua gốc, tức xoay 180 độ (chỉ số tính theo modulo $M$, $N$). Thử với ma trận $1, 2, \dots, 16$ xếp theo hàng:
>
> $\begin{bmatrix} 1&4&3&2\\ 13&16&15&14\\ 9&12&11&10\\ 5&8&7&6 \end{bmatrix}$
>
> Điểm $(0, 0)$ đứng yên, điểm $(x, y)$ chuyển tới $(-x, -y)$.

**Bài 4** (bài tập 3.9, tr.86). Nhân $F(u, v)$ với $e^{-i 2\pi (u x_0/M + v y_0/N)}$ rồi biến đổi ngược. Chứng tỏ ảnh bị dịch đi $(x_0, y_0)$.

> [!solution] Lời giải
> Thay vào (A.16): $\frac{1}{MN}\sum F(u,v)\, e^{i 2\pi (u(x - x_0)/M + v(y - y_0)/N)} = f(x - x_0, y - y_0)$. Đây là tính chất dịch chuyển ở tr.241. Đề bài viết thừa số dạng $e^{-i(au + bv)}$, tức $a = 2\pi x_0/M$ và $b = 2\pi y_0/N$. Với ma trận 4 × 4 ở bài 3, $x_0 = 1$, $y_0 = 2$ cho hàng đầu kết quả là $15, 16, 13, 14$: hàng cuối của ảnh gốc, dịch vòng sang phải hai cột.

**Bài 5** (bài tập 3.10, tr.87). Phép lọc lấy trung bình bốn hàng xóm trên, dưới, trái, phải của $(x, y)$, không tính chính nó. Tìm $H(u, v)$ tương ứng.

> [!solution] Lời giải
> $g(x, y) = \tfrac{1}{4}[f(x+1, y) + f(x-1, y) + f(x, y+1) + f(x, y-1)]$. Theo tính chất dịch chuyển, $f(x \pm 1, y)$ có biến đổi $F(u, v)\, e^{\pm i 2\pi u/M}$. Cộng hai số hạng theo chiều dọc được $2\cos(2\pi u/M) F$, tương tự theo chiều ngang. Vậy
>
> $$H(u, v) = \frac{1}{2}\left[\cos\frac{2\pi u}{M} + \cos\frac{2\pi v}{N}\right]$$
>
> $H(0, 0) = 1$: vùng phẳng giữ nguyên. Tại $(M/2, N/2)$, $H = -1$: sóng đổi dấu sau từng điểm bị lật dấu chứ không bị xóa, vì bốn hàng xóm của một điểm đều mang dấu ngược với nó. File ví dụ kiểm tra rằng lọc trong miền tần số với $H$ này cho đúng kết quả lọc trực tiếp, khi biên ảnh được coi là lặp tuần hoàn.
